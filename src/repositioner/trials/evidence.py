"""Build the trial evidence table: one row per trial, drug and disease, with every attribute kept apart.

A trial edge does not mean a drug works, or even that it was the drug under test, so role, stage, outcome and
population stay as separate columns and each graph decides how to use them.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, read_parquet
from repositioner.resolve.roles import STAGE_RANK, stage_label
from repositioner.resolve.scope import load_scope
from repositioner.trials.outcome import NEGATIVE, POSITIVE, trial_outcome
from repositioner.trials.text import classify_why_stopped
from repositioner.trials.truth import ADJUDICATED

EVIDENCE_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("pharm_entity", pa.string()),
        ("parent_id", pa.string()),
        ("disease_id", pa.string()),
        ("role", pa.string()),
        ("tier", pa.string()),
        ("intervention_type", pa.string()),
        ("first_posted", pa.date32()),
        ("date_basis", pa.string()),
        ("start_date", pa.date32()),
        ("last_update_posted", pa.date32()),
        ("stage", pa.string()),
        ("stage_rank", pa.int32()),
        ("purpose", pa.string()),
        ("overall_status", pa.string()),
        ("why_stopped", pa.string()),
        ("outcome", pa.string()),
        ("outcome_source", pa.string()),
        ("outcome_date", pa.date32()),
        ("includes_children", pa.bool_()),
        ("condition_role", pa.string()),
        ("symptom_domains", pa.list_(pa.string())),
    ]
)
OUTCOME_OF_TIER = {"N1": NEGATIVE, "T1": POSITIVE, "T2": POSITIVE}


def _curated_outcomes(settings: Settings, scope) -> dict[tuple[str, str], tuple[str, date]]:
    """Expand adjudicated truth with a date to (drug, disease) outcomes across the whole group."""
    path = settings.paths.labels / "ndd_truth.parquet"
    curated: dict[tuple[str, str], tuple[str, date]] = {}
    if not path.exists():
        return curated
    query = f'SELECT "group", pharm_entity, tier, date_first_known, status FROM {read_parquet(path)}'
    for group, entity, tier, known, status in connect().execute(query).fetchall():
        outcome = OUTCOME_OF_TIER.get(tier)
        if status == ADJUDICATED and outcome and known:
            for disease in scope.closure(group):
                curated[(entity, disease)] = (outcome, known)
    return curated


def build_trial_evidence(
    settings: Settings,
    ctgov_version: str | None = None,
    ot_version: str | None = None,
    include_open_targets_only: bool = True,
) -> dict[str, int]:
    """Join resolved mentions, conditions and trial records, then add Open Targets trials missing from the registry
    ingest. Those carry an unknown role and use their start date, and date_basis records this."""
    version = ctgov_version or settings.current_version("ctgov")
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("ctgov", version)
    resolved = settings.paths.resolved
    reports_dir = settings.paths.staged("opentargets", ot)
    scope = load_scope(settings, ot)
    curated = _curated_outcomes(settings, scope)
    con = connect()

    p_values: dict[str, list[float | None]] = defaultdict(list)
    analyses = staged / "primary_analyses.parquet"
    if analyses.exists():
        for nct, value, non_inferiority in con.execute(
            f"SELECT nct_id, p_value, non_inferiority_type FROM {read_parquet(analyses)}"
        ).fetchall():
            # A significant non-inferiority result does not mean superiority, so only superiority counts.
            if non_inferiority in (None, "SUPERIORITY", "OTHER"):
                p_values[nct].append(value)

    stops: dict[str, list[str]] = {}
    reports = reports_dir / "reports.parquet"
    if reports.exists():
        for report, categories in con.execute(
            f"SELECT report_id, stop_categories FROM {read_parquet(reports)} WHERE origin = 'CLINICAL_TRIAL'"
        ).fetchall():
            stops[report] = list(categories or [])

    weak: dict[str, int] = {}
    cto = settings.paths.staged("cto", "manual") / "labels.parquet"
    if cto.exists():
        weak = dict(con.execute(f"SELECT nct_id, label FROM {read_parquet(cto)}").fetchall())

    roles: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for nct, disease, role, domains in con.execute(
        f"SELECT nct_id, disease_id, condition_role, symptom_domains FROM {read_parquet(resolved / 'condition_roles.parquet')}"
    ).fetchall():
        roles[(nct, disease)] = (role, list(domains or []))

    query = f"""
        SELECT m.nct_id, m.pharm_entity, m.parent_id, l.disease_id, m.role, m.tier, m.intervention_type,
               t.first_posted, t.start_date, t.last_update_posted, t.results_first_posted, t.completion_date,
               t.phases, t.primary_purpose, t.overall_status, t.why_stopped, t.std_ages
        FROM {read_parquet(resolved / "drug_mentions.parquet")} m
        JOIN {read_parquet(resolved / "condition_links.parquet")} l USING (nct_id)
        JOIN {read_parquet(staged / "trials.parquet")} t USING (nct_id)
        WHERE m.pharm_entity IS NOT NULL AND t.first_posted IS NOT NULL
    """
    path = settings.paths.trials / "trial_evidence.parquet"
    seen: set[tuple[str, str, str]] = set()
    registry_trials: set[str] = {
        row[0] for row in con.execute(f"SELECT nct_id FROM {read_parquet(staged / 'trials.parquet')}").fetchall()
    }
    counts = {"registry_rows": 0, "open_targets_rows": 0}
    cursor = con.execute(query)
    with BatchWriter(path, EVIDENCE_SCHEMA) as writer:
        while batch := cursor.fetchmany(50000):
            for row in batch:
                nct, entity, parent, disease, role, tier, kind, posted, start, updated = row[:10]
                results_posted, completion, phases, purpose, status, why, ages = row[10:]
                key = (nct, entity, disease)
                if key in seen:
                    continue
                seen.add(key)
                outcome, source, known = trial_outcome(
                    p_values.get(nct, []),
                    weak.get(nct),
                    stops.get(nct, []),
                    status,
                    results_posted,
                    updated,
                    completion,
                    classify_why_stopped(why),
                )
                override = curated.get((entity, disease))
                if override:
                    outcome, source, known = override[0], "curated", override[1]
                stage = stage_label(phases or [])
                condition_role, domains = roles.get((nct, disease), ("target", []))
                writer.write(
                    {
                        "nct_id": nct,
                        "pharm_entity": entity,
                        "parent_id": parent,
                        "disease_id": disease,
                        "role": role,
                        "tier": tier,
                        "intervention_type": kind,
                        "first_posted": posted,
                        "date_basis": "first_posted",
                        "start_date": start,
                        "last_update_posted": updated,
                        "stage": stage,
                        "stage_rank": STAGE_RANK.get(stage, 0),
                        "purpose": purpose,
                        "overall_status": status,
                        "why_stopped": why,
                        "outcome": outcome,
                        "outcome_source": source,
                        "outcome_date": known,
                        "includes_children": "CHILD" in (ages or []),
                        "condition_role": condition_role,
                        "symptom_domains": domains,
                    }
                )
                counts["registry_rows"] += 1

        if include_open_targets_only and reports.exists():
            drugs = reports_dir / "drugs.parquet"
            fallback = con.execute(
                f"""
                SELECT DISTINCT r.report_id, d.pharm_entity, d.parent_id, x.disease_id, r.start_date, r.stage,
                       r.purpose, r.trial_status, r.why_stopped
                FROM {read_parquet(reports)} r
                JOIN {read_parquet(reports_dir / "report_drugs.parquet")} rd USING (report_id)
                JOIN {read_parquet(drugs)} d ON rd.drug_id = d.drug_id
                JOIN {read_parquet(reports_dir / "report_diseases.parquet")} x USING (report_id)
                WHERE r.origin = 'CLINICAL_TRIAL' AND r.study_type = 'INTERVENTIONAL'
                  AND r.report_type = 'INDICATION' AND r.start_date IS NOT NULL AND x.disease_id IS NOT NULL
                """
            )
            while batch := fallback.fetchmany(50000):
                for nct, entity, parent, disease, start, stage, purpose, status, why in batch:
                    if nct in registry_trials or (nct, entity, disease) in seen:
                        continue
                    seen.add((nct, entity, disease))
                    # These rows have no update date, so a stop reason cannot be dated and stays out of the graph.
                    writer.write(
                        {
                            "nct_id": nct,
                            "pharm_entity": entity,
                            "parent_id": parent,
                            "disease_id": disease,
                            "role": "unknown",
                            "tier": "open_targets",
                            "intervention_type": "DRUG",
                            "first_posted": start,
                            "date_basis": "start_date",
                            "start_date": start,
                            "last_update_posted": None,
                            "stage": stage or "UNKNOWN",
                            "stage_rank": STAGE_RANK.get(stage or "UNKNOWN", 0),
                            "purpose": purpose,
                            "overall_status": status,
                            "why_stopped": why,
                            "outcome": "unknown",
                            "outcome_source": "none",
                            "outcome_date": None,
                            "includes_children": None,
                            "condition_role": "target",
                            "symptom_domains": [],
                        }
                    )
                    counts["open_targets_rows"] += 1
    return counts
