"""Parse ClinicalTrials.gov JSON v2 records into typed tables.

Accepts the bulk zip of per-study JSON files, or JSONL (optionally gzipped) from the study API.
"""

from __future__ import annotations

import calendar
import gzip
import json
import re
import zipfile
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter

TRIAL_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("brief_title", pa.string()),
        ("official_title", pa.string()),
        ("study_type", pa.string()),
        ("overall_status", pa.string()),
        ("why_stopped", pa.string()),
        ("primary_purpose", pa.string()),
        ("phases", pa.list_(pa.string())),
        ("start_date", pa.date32()),
        ("first_posted", pa.date32()),
        ("results_first_posted", pa.date32()),
        ("last_update_posted", pa.date32()),
        ("completion_date", pa.date32()),
        ("std_ages", pa.list_(pa.string())),
        ("minimum_age", pa.string()),
        ("maximum_age", pa.string()),
        ("enrollment", pa.int64()),
        ("has_results", pa.bool_()),
        ("keywords", pa.list_(pa.string())),
    ]
)
ARM_SCHEMA = pa.schema([("nct_id", pa.string()), ("label", pa.string()), ("arm_type", pa.string())])
INTERVENTION_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("idx", pa.int32()),
        ("intervention_type", pa.string()),
        ("name", pa.string()),
        ("other_names", pa.list_(pa.string())),
        ("arm_labels", pa.list_(pa.string())),
    ]
)
CONDITION_SCHEMA = pa.schema([("nct_id", pa.string()), ("idx", pa.int32()), ("condition", pa.string())])
MESH_SCHEMA = pa.schema(
    [("nct_id", pa.string()), ("kind", pa.string()), ("mesh_id", pa.string()), ("term", pa.string())]
)
ANALYSIS_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("outcome_title", pa.string()),
        ("p_value_raw", pa.string()),
        ("p_value", pa.float64()),
        ("non_inferiority_type", pa.string()),
        ("statistical_method", pa.string()),
    ]
)
TEXT_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("brief_summary", pa.string()),
        ("eligibility_criteria", pa.string()),
        ("primary_outcomes", pa.list_(pa.string())),
    ]
)
# Counts are summed over every arm, including placebo and comparators, so they never attribute an event to one drug.
SERIOUS_EVENT_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("term", pa.string()),
        ("organ_system", pa.string()),
        ("num_affected", pa.int64()),
        ("num_at_risk", pa.int64()),
    ]
)
TABLES = {
    "trials": TRIAL_SCHEMA,
    "arms": ARM_SCHEMA,
    "interventions": INTERVENTION_SCHEMA,
    "conditions": CONDITION_SCHEMA,
    "mesh": MESH_SCHEMA,
    "primary_analyses": ANALYSIS_SCHEMA,
    "trial_text": TEXT_SCHEMA,
    "serious_events": SERIOUS_EVENT_SCHEMA,
}

_P_VALUE = re.compile(r"([<>=≤≥]*)\s*(\d*\.?\d+)")


def parse_partial_date(value: str | None) -> date | None:
    """Parse YYYY, YYYY-MM or YYYY-MM-DD. Partial dates take the end of the period, the conservative choice
    when asking whether something was knowable by a cutoff."""
    if not value:
        return None
    parts = value.split("-")
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 12
        day = int(parts[2]) if len(parts) > 2 else calendar.monthrange(year, month)[1]
        return date(year, month, day)
    except (ValueError, IndexError):
        return None


def parse_p_value(raw: str | None) -> float | None:
    """Parse a registry p-value such as '0.03', '<0.001' or '> .05'."""
    if not raw:
        return None
    match = _P_VALUE.search(raw)
    if not match:
        return None
    value = float(match.group(2))
    if not 0 <= value <= 1:
        return None
    # "<0.05" means strictly below the threshold, so nudge it under.
    return value * 0.999 if ("<" in match.group(1) or "≤" in match.group(1)) else value


def _date_of(status: dict, key: str) -> date | None:
    return parse_partial_date((status.get(key) or {}).get("date"))


def parse_study(study: dict) -> dict[str, list[dict]]:
    """Turn one API record into rows for each output table."""
    protocol = study["protocolSection"]
    derived = study.get("derivedSection") or {}
    results = study.get("resultsSection") or {}
    ident = protocol["identificationModule"]
    nct = ident["nctId"]
    status = protocol.get("statusModule") or {}
    design = protocol.get("designModule") or {}
    conditions = protocol.get("conditionsModule") or {}
    arms_module = protocol.get("armsInterventionsModule") or {}
    eligibility = protocol.get("eligibilityModule") or {}
    description = protocol.get("descriptionModule") or {}
    outcomes = protocol.get("outcomesModule") or {}

    trial = {
        "nct_id": nct,
        "brief_title": ident.get("briefTitle"),
        "official_title": ident.get("officialTitle"),
        "study_type": design.get("studyType"),
        "overall_status": status.get("overallStatus"),
        "why_stopped": status.get("whyStopped"),
        "primary_purpose": (design.get("designInfo") or {}).get("primaryPurpose"),
        "phases": design.get("phases") or [],
        "start_date": _date_of(status, "startDateStruct"),
        "first_posted": _date_of(status, "studyFirstPostDateStruct"),
        "results_first_posted": _date_of(status, "resultsFirstPostDateStruct"),
        "last_update_posted": _date_of(status, "lastUpdatePostDateStruct"),
        "completion_date": _date_of(status, "completionDateStruct"),
        "std_ages": eligibility.get("stdAges") or [],
        "minimum_age": eligibility.get("minimumAge"),
        "maximum_age": eligibility.get("maximumAge"),
        "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
        "has_results": bool(study.get("hasResults", False)),
        "keywords": conditions.get("keywords") or [],
    }
    arms = [
        {"nct_id": nct, "label": arm.get("label"), "arm_type": arm.get("type")}
        for arm in arms_module.get("armGroups") or []
    ]
    interventions = [
        {
            "nct_id": nct,
            "idx": idx,
            "intervention_type": item.get("type"),
            "name": item.get("name") or "",
            "other_names": item.get("otherNames") or [],
            "arm_labels": item.get("armGroupLabels") or [],
        }
        for idx, item in enumerate(arms_module.get("interventions") or [])
    ]
    condition_rows = [
        {"nct_id": nct, "idx": idx, "condition": text} for idx, text in enumerate(conditions.get("conditions") or [])
    ]
    mesh = []
    for kind, module in (("condition", "conditionBrowseModule"), ("intervention", "interventionBrowseModule")):
        for entry in (derived.get(module) or {}).get("meshes") or []:
            mesh.append({"nct_id": nct, "kind": kind, "mesh_id": entry.get("id"), "term": entry.get("term")})

    analyses = []
    measures = (results.get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []
    for measure in measures:
        if measure.get("type") != "PRIMARY":
            continue
        for analysis in measure.get("analyses") or []:
            raw = analysis.get("pValue")
            analyses.append(
                {
                    "nct_id": nct,
                    "outcome_title": measure.get("title"),
                    "p_value_raw": raw,
                    "p_value": parse_p_value(raw),
                    "non_inferiority_type": analysis.get("nonInferiorityType"),
                    "statistical_method": analysis.get("statisticalMethod"),
                }
            )
    serious = []
    for event in (results.get("adverseEventsModule") or {}).get("seriousEvents") or []:
        stats = event.get("stats") or []
        serious.append(
            {
                "nct_id": nct,
                "term": event.get("term"),
                "organ_system": event.get("organSystem"),
                "num_affected": sum(item.get("numAffected") or 0 for item in stats),
                "num_at_risk": sum(item.get("numAtRisk") or 0 for item in stats),
            }
        )
    text = {
        "nct_id": nct,
        "brief_summary": description.get("briefSummary"),
        "eligibility_criteria": eligibility.get("eligibilityCriteria"),
        "primary_outcomes": [o.get("measure") or "" for o in outcomes.get("primaryOutcomes") or []],
    }
    return {
        "trials": [trial],
        "arms": arms,
        "interventions": interventions,
        "conditions": condition_rows,
        "mesh": mesh,
        "primary_analyses": analyses,
        "trial_text": [text],
        "serious_events": serious,
    }


def iter_studies(path: Path) -> Iterator[dict]:
    """Yield raw study records from a bulk zip, a JSONL file or a directory of JSON files."""
    if path.is_dir():
        for child in sorted(path.rglob("*.jsonl*")):
            yield from iter_studies(child)
        for child in sorted(path.rglob("NCT*.json")):
            yield json.loads(child.read_text(encoding="utf8"))
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".json"):
                    yield json.loads(archive.read(name))
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def ingest_ctgov(
    settings: Settings,
    input_path: Path | None = None,
    version: str | None = None,
    interventional_only: bool = True,
) -> dict[str, int]:
    """Parse the registry into staged Parquet tables. Each study is written at most once."""
    chosen = version or settings.current_version("ctgov")
    source = input_path or settings.paths.raw("ctgov", chosen) / "ctg-studies.json.zip"
    if not Path(source).exists():
        raise FileNotFoundError(f"registry file not found: {source}. Run: gr snapshot ctgov")
    out_dir = settings.paths.staged("ctgov", chosen)
    writers = {name: BatchWriter(out_dir / f"{name}.parquet", schema) for name, schema in TABLES.items()}
    seen: set[str] = set()
    try:
        for study in iter_studies(Path(source)):
            rows = parse_study(study)
            nct = rows["trials"][0]["nct_id"]
            if nct in seen:
                continue
            seen.add(nct)
            if interventional_only and rows["trials"][0]["study_type"] != "INTERVENTIONAL":
                continue
            for name, table_rows in rows.items():
                for row in table_rows:
                    writers[name].write(row)
    finally:
        for writer in writers.values():
            writer.close()
    return {name: writer.count for name, writer in writers.items()}
