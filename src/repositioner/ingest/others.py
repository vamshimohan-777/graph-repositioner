"""Stage the remaining sources: DrugCentral, STRING, GenCC, SysNDD, ChEMBL activity and openFDA labels."""

from __future__ import annotations

import csv
import gzip
import json
import re
import sqlite3
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, posix, write_rows
from repositioner.ingest.snapshot import USER_AGENT, SnapshotError, _record, _save_manifest, load_manifest, sha256_file

DRUGCENTRAL_SCHEMA = pa.schema(
    [
        ("drug_name", pa.string()),
        ("gene_symbol", pa.string()),
        ("accession", pa.string()),
        ("action_type", pa.string()),
        ("is_moa", pa.bool_()),
        ("act_value", pa.float64()),
        ("act_type", pa.string()),
    ]
)
GENCC_SCHEMA = pa.schema(
    [
        ("gene_symbol", pa.string()),
        ("disease_id", pa.string()),
        ("disease_title", pa.string()),
        ("classification", pa.string()),
        ("mode_of_inheritance", pa.string()),
        ("submitter", pa.string()),
        ("submitted_date", pa.date32()),
    ]
)
SYSNDD_SCHEMA = pa.schema(
    [
        ("gene_symbol", pa.string()),
        ("disease_id", pa.string()),
        ("disease_name", pa.string()),
        ("category", pa.string()),
        ("ndd_phenotype", pa.bool_()),
        ("entry_date", pa.date32()),
    ]
)
LABEL_SCHEMA = pa.schema(
    [
        ("drug_name", pa.string()),
        ("found", pa.bool_()),
        ("has_pediatric_section", pa.bool_()),
        ("pediatric_use", pa.string()),
        ("has_boxed_warning", pa.bool_()),
        ("boxed_warning", pa.string()),
    ]
)
POTENT_SCHEMA = pa.schema(
    [
        ("parent_chembl_id", pa.string()),
        ("accession", pa.string()),
        ("max_pchembl", pa.float64()),
        ("n_activities", pa.int64()),
    ]
)


def stage_drugcentral(settings: Settings, version: str | None = None) -> int:
    chosen = version or settings.current_version("drugcentral")
    source = settings.paths.raw("drugcentral", chosen) / "drug.target.interaction.tsv.gz"
    if not source.exists():
        raise FileNotFoundError(f"missing DrugCentral file: {source}")
    target = settings.paths.staged("drugcentral", chosen) / "targets.parquet"
    with (
        gzip.open(source, "rt", encoding="utf8", newline="") as handle,
        BatchWriter(target, DRUGCENTRAL_SCHEMA) as writer,
    ):
        for row in csv.DictReader(handle, delimiter="\t"):
            if (row.get("ORGANISM") or "") != "Homo sapiens":
                continue
            value = row.get("ACT_VALUE") or ""
            for symbol in (row.get("GENE") or "").split("|"):
                if symbol:
                    writer.write(
                        {
                            "drug_name": row.get("DRUG_NAME") or "",
                            "gene_symbol": symbol,
                            "accession": row.get("ACCESSION"),
                            "action_type": (row.get("ACTION_TYPE") or None),
                            "is_moa": (row.get("MOA") or "") == "1",
                            "act_value": float(value) if re.fullmatch(r"-?\d+(\.\d+)?", value) else None,
                            "act_type": row.get("ACT_TYPE") or None,
                        }
                    )
    return writer.count


def stage_string(settings: Settings, version: str | None = None) -> int:
    """Keep only the permitted channels. Text mining never leaves this function."""
    chosen = version or settings.current_version("string")
    spec = settings.sources.sources["string"].versions[chosen]
    if not spec.files:
        raise SnapshotError(f"STRING {chosen} has no pinned file")
    source = settings.paths.raw("string", chosen) / spec.files[0].name
    if not source.exists():
        raise FileNotFoundError(f"missing STRING file: {source}")
    cfg = settings.graph.networks
    disallowed = set(cfg.disallowed_channels) & set(cfg.string_channels)
    if disallowed:
        raise ValueError(f"disallowed STRING channels configured: {sorted(disallowed)}")
    product = " * ".join(f"(1 - {channel} / 1000.0)" for channel in cfg.string_channels)
    out = settings.paths.staged("string", chosen)
    out.mkdir(parents=True, exist_ok=True)
    target = posix(out / "links.parquet")
    con = connect()
    con.execute(
        f"""
        COPY (
            SELECT DISTINCT least(protein1, protein2) AS ensp_a, greatest(protein1, protein2) AS ensp_b,
                   1 - {product} AS score
            FROM read_csv('{posix(source)}', delim=' ', header=true)
            WHERE 1 - {product} >= {cfg.string_min_score}
        ) TO '{target}' (FORMAT parquet)
        """
    )
    return con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]


def _parse_day(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("/", "-")).date()
    except ValueError:
        return None


def stage_gencc(settings: Settings, version: str | None = None) -> int:
    chosen = version or settings.current_version("gencc")
    source = settings.paths.raw("gencc", chosen) / "gencc-submissions.tsv"
    if not source.exists():
        raise FileNotFoundError(f"missing GenCC file: {source}")
    target = settings.paths.staged("gencc", chosen) / "submissions.parquet"
    csv.field_size_limit(10_000_000)
    with (
        source.open(encoding="utf8", errors="replace", newline="") as handle,
        BatchWriter(target, GENCC_SCHEMA) as writer,
    ):
        for row in csv.DictReader(handle, delimiter="\t"):
            disease = (row.get("disease_curie") or "").replace(":", "_")
            if not disease or not row.get("gene_symbol"):
                continue
            writer.write(
                {
                    "gene_symbol": row["gene_symbol"],
                    "disease_id": disease,
                    "disease_title": row.get("disease_title"),
                    "classification": row.get("classification_title"),
                    "mode_of_inheritance": row.get("moi_title"),
                    "submitter": row.get("submitter_title"),
                    "submitted_date": _parse_day(row.get("submitted_as_date")),
                }
            )
    return writer.count


def fetch_sysndd(settings: Settings, version: str | None = None, page_size: int = 500) -> int:
    """Page through the public SysNDD entity API and keep the raw JSON for the manifest."""
    chosen = version or settings.current_version("sysndd")
    api = settings.sources.sources["sysndd"].versions[chosen].api
    if api is None:
        raise SnapshotError("SysNDD has no API configured")
    rows: list[dict] = []
    after = 0
    while True:
        url = f"{api}?{urllib.parse.urlencode({'page_size': page_size, 'page_after': after})}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - URL from sources.yaml
            payload = json.load(response)
        batch = payload.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        following = payload["meta"][0].get("nextItemID")
        if following in (None, "null", "NA") or int(following) <= after:
            break
        after = rows[-1]["entity_id"]
    raw = settings.paths.raw("sysndd", chosen)
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "entities.json"
    path.write_text(json.dumps(rows), encoding="utf8")
    manifest = load_manifest(settings, "sysndd", chosen)
    _record(manifest, path.name, api, sha256_file(path), path.stat().st_size)
    _save_manifest(settings, manifest)
    return len(rows)


def stage_sysndd(settings: Settings, version: str | None = None) -> int:
    chosen = version or settings.current_version("sysndd")
    source = settings.paths.raw("sysndd", chosen) / "entities.json"
    if not source.exists():
        raise FileNotFoundError(f"missing SysNDD file: {source}. Run: gr snapshot sysndd")
    rows = []
    for entity in json.loads(source.read_text(encoding="utf8")):
        disease = (entity.get("disease_ontology_id_version") or "").split("_")[0].replace(":", "_")
        rows.append(
            {
                "gene_symbol": entity.get("symbol"),
                "disease_id": disease or None,
                "disease_name": entity.get("disease_ontology_name"),
                "category": entity.get("category"),
                "ndd_phenotype": entity.get("ndd_phenotype_word") in ("Yes", "yes", True),
                "entry_date": _parse_day(entity.get("entry_date")),
            }
        )
    target = settings.paths.staged("sysndd", chosen) / "entities.parquet"
    write_rows(target, rows, SYSNDD_SCHEMA)
    return len(rows)


_POTENT_SQL = """
    SELECT parent.chembl_id AS parent_chembl_id, cs.accession AS accession,
           MAX(a.pchembl_value) AS max_pchembl, COUNT(*) AS n_activities
    FROM activities a
    JOIN molecule_hierarchy mh ON a.molregno = mh.molregno
    JOIN molecule_dictionary parent ON mh.parent_molregno = parent.molregno
    JOIN assays ass ON a.assay_id = ass.assay_id
    JOIN target_dictionary td ON ass.tid = td.tid
    JOIN target_components tc ON td.tid = tc.tid
    JOIN component_sequences cs ON tc.component_id = cs.component_id
    WHERE a.pchembl_value >= ?
      AND td.target_type = 'SINGLE PROTEIN'
      AND td.organism = 'Homo sapiens'
      AND ass.confidence_score >= 8
      AND (a.potential_duplicate IS NULL OR a.potential_duplicate = 0)
      AND a.data_validity_comment IS NULL
    GROUP BY parent.chembl_id, cs.accession
"""


_ATC_SQL = """
    SELECT DISTINCT parent.chembl_id, ac.level2, ac.level5
    FROM molecule_atc_classification mac
    JOIN atc_classification ac ON mac.level5 = ac.level5
    JOIN molecule_hierarchy mh ON mac.molregno = mh.molregno
    JOIN molecule_dictionary parent ON mh.parent_molregno = parent.molregno
"""
ATC_SCHEMA = pa.schema([("parent_chembl_id", pa.string()), ("level2", pa.string()), ("level5", pa.string())])


def stage_chembl(settings: Settings, version: str | None = None, keep_database: bool = False) -> int:
    """Extract potent human activity. The large SQLite file is deleted afterwards unless kept."""
    chosen = version or settings.current_version("chembl")
    raw = settings.paths.raw("chembl", chosen)
    archive = raw / f"chembl_{chosen}_sqlite.tar.gz"
    databases = list(raw.rglob("*.db"))
    extracted = False
    if not databases:
        if not archive.exists():
            raise FileNotFoundError(f"missing ChEMBL archive: {archive}")
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.name.endswith(".db")]
            if not members:
                raise SnapshotError("no SQLite database in the ChEMBL archive")
            tar.extractall(raw, members=members, filter="data")
        extracted = True
        databases = list(raw.rglob("*.db"))
    database = databases[0]
    rows: list[dict] = []
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        cursor = connection.execute(_POTENT_SQL, (settings.graph.targets.potent_pchembl,))
        rows = [
            {"parent_chembl_id": r[0], "accession": r[1], "max_pchembl": float(r[2]), "n_activities": int(r[3])}
            for r in cursor
        ]
        atc = [{"parent_chembl_id": r[0], "level2": r[1], "level5": r[2]} for r in connection.execute(_ATC_SQL)]
    finally:
        connection.close()
    write_rows(settings.paths.staged("chembl", chosen) / "potent_activity.parquet", rows, POTENT_SCHEMA)
    write_rows(settings.paths.staged("chembl", chosen) / "atc_classes.parquet", atc, ATC_SCHEMA)
    if extracted and not keep_database:
        database.unlink()
    return len(rows)


def fetch_openfda_labels(settings: Settings, drug_names: list[str], sleep: float = 0.3) -> int:
    """Fetch label sections for named drugs, caching each answer. Used by the overlay for candidates only."""
    api = settings.sources.sources["openfda"].versions["live"].api
    cache = settings.paths.cache / "openfda"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = []
    for name in sorted({n for n in drug_names if n}):
        key = re.sub(r"[^a-z0-9]+", "_", name.lower())[:120]
        cached = cache / f"{key}.json"
        if cached.exists():
            record = json.loads(cached.read_text(encoding="utf8"))
        else:
            # A server error says nothing about the drug, so it is never cached as "no label". One bad lookup should not
            # lose the rest of the run either: the drug is recorded as unknown, and the next run asks again.
            query = urllib.parse.urlencode({"search": f'openfda.generic_name:"{name}"', "limit": 1})
            request = urllib.request.Request(f"{api}?{query}", headers={"User-Agent": USER_AGENT})
            record = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - URL from sources.yaml
                        results = json.load(response).get("results") or []
                    record = results[0] if results else {}
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        record = {}
                        break
                    if exc.code < 500:
                        raise
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(sleep * (attempt + 2))
            if record is None:
                failed.append(name)
                rows.append(
                    {
                        "drug_name": name,
                        "found": None,
                        "has_pediatric_section": None,
                        "pediatric_use": None,
                        "has_boxed_warning": None,
                        "boxed_warning": None,
                    }
                )
                continue
            cached.write_text(json.dumps(record), encoding="utf8")
            time.sleep(sleep)
        pediatric = " ".join(record.get("pediatric_use") or [])
        boxed = " ".join(record.get("boxed_warning") or [])
        rows.append(
            {
                "drug_name": name,
                "found": bool(record),
                "has_pediatric_section": bool(pediatric),
                "pediatric_use": pediatric[:2000] or None,
                "has_boxed_warning": bool(boxed),
                "boxed_warning": boxed[:2000] or None,
            }
        )
    out = settings.paths.staged("openfda", "live")
    write_rows(out / "labels.parquet", rows, LABEL_SCHEMA)
    (out / "failed_lookups.json").write_text(json.dumps(failed, indent=1), encoding="utf8")
    return len(rows)


def stage_cto(settings: Settings, input_path: Path) -> int:
    """Register weak outcome labels from a CSV with nct_id and label columns. Licence must be checked first."""
    rows = []
    with input_path.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            nct = (row.get("nct_id") or row.get("nctid") or "").upper()
            label = str(row.get("label") or row.get("labels") or "").strip()
            if nct and label in {"0", "1"}:
                rows.append({"nct_id": nct, "label": int(label)})
    schema = pa.schema([("nct_id", pa.string()), ("label", pa.int32())])
    write_rows(settings.paths.staged("cto", "manual") / "labels.parquet", rows, schema)
    return len(rows)
