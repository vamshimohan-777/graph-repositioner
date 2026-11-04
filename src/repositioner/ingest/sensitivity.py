"""Sources used only for sensitivity runs: SFARI, DISGENET and published gene lists frozen at publication.

SFARI and DISGENET are obtained by hand, because SFARI's terms are unconfirmed and DISGENET needs an account. Each
carries its own licence tag, so the commercial_safe profile refuses them when a graph is built. Frozen lists come from
paper supplements and live in curation/frozen_gene_lists, with configs/gene_sets.yaml giving each one's citation and
publication date. They never act as seeds in a primary run: a run has to name them.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pyarrow as pa
import yaml

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, write_rows

SENSITIVITY_SCHEMA = pa.schema(
    [
        ("gene_id", pa.string()),
        ("disease_id", pa.string()),
        ("source", pa.string()),
        ("year", pa.int32()),
        ("score", pa.float64()),
        ("licence_tag", pa.string()),
        ("source_version", pa.string()),
    ]
)
# SFARI gene scores: 1 high confidence, 2 strong candidate, 3 suggestive. Syndromic genes count as high confidence.
SFARI_SCORES = {"1": 1.0, "2": 0.7, "3": 0.5}


def _gene_maps(settings: Settings, ot_version: str | None = None) -> dict[str, str]:
    ot = ot_version or settings.current_version("opentargets")
    genes = settings.paths.staged("opentargets", ot) / "genes.parquet"
    return dict(
        connect()
        .execute(f"SELECT symbol, gene_id FROM {read_parquet(genes)} WHERE symbol IS NOT NULL AND gene_id IS NOT NULL")
        .fetchall()
    )


def _clean(header: str) -> str:
    return "".join(character for character in header.lower() if character.isalnum())


def _rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV or TSV, with header names reduced to lower-case letters and digits, as exports vary."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
        reader = csv.DictReader(handle, delimiter=delimiter)
        return [{_clean(key or ""): (value or "").strip() for key, value in row.items()} for row in reader]


def load_sfari(settings: Settings, path: Path, disease_ids: list[str], version: str = "manual") -> list[dict]:
    """Read a SFARI Gene export with gene-symbol, gene-score and syndromic columns. It has no dates, so a row has no
    year: it reaches releases but never a backtest fold."""
    genes = _gene_maps(settings)
    rows = []
    for row in _rows(path):
        symbol = row.get("genesymbol") or row.get("symbol")
        gene = genes.get(symbol or "")
        score = SFARI_SCORES.get(row.get("genescore", ""))
        if score is None and row.get("syndromic") == "1":
            score = 1.0
        if gene and score is not None:
            for disease in disease_ids:
                rows.append(
                    {
                        "gene_id": gene,
                        "disease_id": disease,
                        "source": "sfari",
                        "year": None,
                        "score": score,
                        "licence_tag": "sfari",
                        "source_version": version,
                    }
                )
    return rows


def _umls_map(settings: Settings, ot_version: str | None = None) -> dict[str, str]:
    """UMLS concept to Open Targets disease, from the raw disease table's cross references."""
    ot = ot_version or settings.current_version("opentargets")
    raw = settings.paths.raw("opentargets", ot) / "disease"
    if not raw.exists():
        return {}
    mapping: dict[str, str] = {}
    from repositioner.dbutil import glob_parquet

    for disease, reference in (
        connect().execute(f"SELECT id, unnest(dbXRefs) FROM {glob_parquet(raw)} ORDER BY id").fetchall()
    ):
        if isinstance(reference, str) and reference.upper().startswith("UMLS:"):
            mapping.setdefault(reference.split(":", 1)[1], disease)
    return mapping


def load_disgenet(settings: Settings, path: Path, version: str = "manual", min_score: float = 0.3) -> list[dict]:
    """Read a DISGENET export. Column names vary across versions, so several spellings are accepted.

    Text-mined associations are dropped when the export shows a source: literature mining could carry trial reports.
    """
    genes = _gene_maps(settings)
    umls = _umls_map(settings)
    rows = []
    for row in _rows(path):
        symbol = row.get("genesymbol") or row.get("symbolofgene") or row.get("symbol") or row.get("genename")
        concept = row.get("diseaseid") or row.get("diseaseumlscui") or row.get("cui") or row.get("umlscui")
        score_text = row.get("score") or row.get("scoregda") or row.get("gdascore")
        source = (row.get("source") or row.get("sources") or "").upper()
        if "LITERATURE" in source or "BEFREE" in source or "LHGDN" in source:
            continue
        gene = genes.get(symbol or "")
        disease = umls.get((concept or "").replace("UMLS_", "").replace("UMLS:", ""))
        try:
            score = float(score_text or "")
        except ValueError:
            continue
        if not gene or not disease or score < min_score:
            continue
        year_text = row.get("yearinitial") or row.get("firstref") or row.get("year")
        rows.append(
            {
                "gene_id": gene,
                "disease_id": disease,
                "source": "disgenet",
                "year": int(float(year_text)) if year_text and year_text.replace(".", "").isdigit() else None,
                "score": score,
                "licence_tag": "disgenet",
                "source_version": version,
            }
        )
    return rows


def load_gene_sets(settings: Settings) -> list[dict]:
    """The configured frozen lists that have a gene file present."""
    config = settings.config_dir / "gene_sets.yaml"
    if not config.exists():
        return []
    sets = []
    for name, spec in (yaml.safe_load(config.read_text(encoding="utf8")) or {}).get("gene_sets", {}).items():
        path = settings.curation_dir / "frozen_gene_lists" / spec["file"]
        if not path.exists():
            continue
        with path.open(encoding="utf8", newline="") as handle:
            members = {
                (row.get("gene_symbol") or "").strip(): (row.get("gene_id") or "").strip()
                for row in csv.DictReader(handle)
            }
        members.pop("", None)
        symbols = sorted(members)
        published = spec["published"]
        sets.append(
            {
                "name": name,
                "source": f"frozen_{name}",
                "group": spec["group"],
                "published": published if isinstance(published, date) else date.fromisoformat(published),
                "citation": spec.get("citation"),
                "symbols": symbols,
                "ids": members,
                "n_genes": len(symbols),
            }
        )
    return sets


def build_sensitivity_associations(settings: Settings, ot_version: str | None = None) -> dict:
    """Write every sensitivity gene-disease edge to one table, which the ledger keeps apart by source and licence."""
    from repositioner.resolve.scope import load_scope

    ot = ot_version or settings.current_version("opentargets")
    scope = load_scope(settings, ot)
    genes = _gene_maps(settings, ot)
    rows: list[dict] = []
    counts: dict[str, int] = {}
    unknown: dict[str, list[str]] = {}

    def add(source: str, new_rows: list[dict]) -> None:
        rows.extend(new_rows)
        counts[source] = len(new_rows)

    for item in load_gene_sets(settings):
        roots = settings.scope.groups[item["group"]].root_ids or sorted(scope.closure(item["group"]))
        known_ids = set(genes.values())
        # A symbol can be renamed after a paper appears. The Ensembl ID is the stable name, so it is tried first.
        resolved = {
            symbol: item["ids"][symbol] if item["ids"].get(symbol) in known_ids else genes.get(symbol)
            for symbol in item["symbols"]
        }
        unknown[item["source"]] = [symbol for symbol, gene in resolved.items() if not gene]
        add(
            item["source"],
            [
                {
                    "gene_id": gene,
                    "disease_id": disease,
                    "source": item["source"],
                    "year": item["published"].year,
                    # A published list gives no graded score, so each member counts as a full seed.
                    "score": 1.0,
                    "licence_tag": "curation",
                    "source_version": item["published"].isoformat(),
                }
                for gene in sorted({gene for gene in resolved.values() if gene})
                for disease in roots
            ],
        )
    sfari = settings.paths.raw("sfari", "manual") / "sfari_genes.csv"
    if sfari.exists():
        add("sfari", load_sfari(settings, sfari, settings.scope.groups["ASD"].root_ids))
    disgenet = settings.paths.raw("disgenet", "manual") / "disgenet_gda.tsv"
    if disgenet.exists():
        add("disgenet", load_disgenet(settings, disgenet))
    write_rows(settings.paths.biology / "gene_disease_sensitivity.parquet", rows, SENSITIVITY_SCHEMA)
    return {"rows": counts, "symbols_not_found": {key: value for key, value in unknown.items() if value}}
