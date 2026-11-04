"""Load curated NDD truth and build global approval labels.

Neither table is ever a model feature. Open Targets approval records are not used as they stand: oxytocin for
ASD is marked APPROVAL, and real approvals such as fenfluramine for Lennox-Gastaut are missing. A global
approval therefore needs a regulator or label report, and NDD truth comes from the curated table.
"""

from __future__ import annotations

import csv
from datetime import date

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, sql_list, write_rows
from repositioner.resolve.dictionary import load_dictionary
from repositioner.resolve.normalize import norm_basic

TRUTH_SCHEMA = pa.schema(
    [
        ("group", pa.string()),
        ("symptom_domain", pa.string()),
        ("drug_name", pa.string()),
        ("parent_id", pa.string()),
        ("pharm_entity", pa.string()),
        ("tier", pa.string()),
        ("citation", pa.string()),
        ("date_first_known", pa.date32()),
        ("adjudicator", pa.string()),
        ("status", pa.string()),
    ]
)
VALID_TIERS = {"T1", "T2", "T3", "N1"}
ADJUDICATED = "adjudicated"


class TruthTableError(ValueError):
    pass


def build_truth(settings: Settings) -> dict[str, int]:
    """Validate curation/ndd_truth.csv and resolve its drug names."""
    path = settings.curation_dir / "ndd_truth.csv"
    dictionary = load_dictionary(settings)
    rows, unresolved, problems = [], [], []
    if path.exists():
        with path.open(encoding="utf8", newline="") as handle:
            for line, row in enumerate(csv.DictReader(handle), start=2):
                group, tier = row.get("group") or "", row.get("tier") or ""
                if group not in settings.scope.groups:
                    problems.append(f"line {line}: unknown group {group!r}")
                if tier not in VALID_TIERS:
                    problems.append(f"line {line}: unknown tier {tier!r}")
                status = row.get("status") or ""
                if status == ADJUDICATED and not (
                    row.get("citation") and row.get("adjudicator") and row.get("date_first_known")
                ):
                    problems.append(f"line {line}: adjudicated rows need a citation, adjudicator and date")
                hit = dictionary.lookup(norm_basic(row.get("drug_name") or ""))
                if not hit:
                    unresolved.append(row.get("drug_name") or "")
                    continue
                known = row.get("date_first_known") or None
                rows.append(
                    {
                        "group": group,
                        "symptom_domain": row.get("symptom_domain"),
                        "drug_name": row.get("drug_name"),
                        "parent_id": hit[0],
                        "pharm_entity": hit[1],
                        "tier": tier,
                        "citation": row.get("citation"),
                        "date_first_known": date.fromisoformat(known) if known else None,
                        "adjudicator": row.get("adjudicator"),
                        "status": status,
                    }
                )
    if problems:
        raise TruthTableError("; ".join(problems))
    write_rows(settings.paths.labels / "ndd_truth.parquet", rows, TRUTH_SCHEMA)
    return {
        "rows": len(rows),
        "adjudicated": sum(1 for r in rows if r["status"] == ADJUDICATED),
        "unresolved_names": len(unresolved),
    }


def build_global_labels(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    """Label tested pairs: approved needs a regulator or label report, unapproved reached late stage without one."""
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    out = settings.paths.labels
    out.mkdir(parents=True, exist_ok=True)
    regulators = sql_list(settings.eval.regulator_sources)
    late = sql_list(settings.eval.late_stages)
    target = (out / "global_labels.parquet").as_posix()
    con = connect()
    con.execute(
        f"""
        COPY (
            WITH ind AS (
                SELECT d.pharm_entity, i.disease_id, i.max_stage, i.report_ids
                FROM {read_parquet(staged / "indications.parquet")} i
                JOIN {read_parquet(staged / "drugs.parquet")} d ON i.drug_id = d.drug_id
            ),
            sources AS (
                SELECT pharm_entity, disease_id, max_stage, r.source
                FROM (SELECT pharm_entity, disease_id, max_stage, unnest(report_ids) AS report_id FROM ind)
                LEFT JOIN {read_parquet(staged / "reports.parquet")} r USING (report_id)
            ),
            approved AS (
                SELECT DISTINCT pharm_entity, disease_id FROM sources
                WHERE max_stage = 'APPROVAL' AND source IN {regulators}
            ),
            stages AS (
                SELECT pharm_entity, disease_id,
                       bool_or(max_stage IN {late}) AS late_stage,
                       bool_or(max_stage = 'APPROVAL') AS any_approval_record
                FROM ind GROUP BY 1, 2
            )
            SELECT s.pharm_entity, s.disease_id,
                   a.pharm_entity IS NOT NULL AS approved,
                   s.late_stage,
                   s.any_approval_record
            FROM stages s LEFT JOIN approved a USING (pharm_entity, disease_id)
        ) TO '{target}' (FORMAT parquet)
        """
    )
    approved, unapproved, excluded = con.execute(
        f"""SELECT count(*) FILTER (WHERE approved),
                   count(*) FILTER (WHERE NOT approved AND late_stage AND NOT any_approval_record),
                   count(*) FILTER (WHERE NOT approved AND (any_approval_record OR NOT late_stage))
            FROM read_parquet('{target}')"""
    ).fetchone()
    return {"approved": approved, "unapproved": unapproved, "excluded": excluded}
