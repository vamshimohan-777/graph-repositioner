"""Disease mechanism per gene and scope, and whether a drug's action matches it.

The feasibility probe found that where direction can be determined, most direct-target candidates push the wrong
way, so direction is a gate. It is recorded per gene and disease group because one gene can differ by disease:
SCN2A loss of function is seen in ASD and gain of function in early infantile epilepsy.
"""

from __future__ import annotations

import csv
from collections import defaultdict

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, write_rows
from repositioner.resolve.scope import load_scope

GENERIC_SCOPE = "NDD_generic"
LOF = "LoF"
GOF = "GoF"
MIXED = "mixed"
CONCORDANT = "concordant"
DISCORDANT = "discordant"
UNKNOWN = "unknown"
DIRECTION_SCHEMA = pa.schema(
    [
        ("gene_id", pa.string()),
        ("scope", pa.string()),
        ("mechanism", pa.string()),
        ("source", pa.string()),
        ("citation", pa.string()),
        ("status", pa.string()),
    ]
)


def concordance(action_sign: int, mechanism: str | None) -> str:
    """Loss of function needs function restored; gain of function needs it reduced."""
    if not action_sign or mechanism not in (LOF, GOF):
        return UNKNOWN
    needed = 1 if mechanism == LOF else -1
    return CONCORDANT if action_sign == needed else DISCORDANT


def _summarise(values: set[str]) -> str:
    known = values & {LOF, GOF}
    if len(known) == 2:
        return MIXED
    return next(iter(known)) if known else UNKNOWN


def build_direction(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    """Curated rows outrank computed ones, which come from Open Targets genetic evidence. Lookups prefer the same
    group, then the generic NDD branch. If loss and gain of function are both reported the result is mixed, and the
    direction gate treats that as unknown."""
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    scope = load_scope(settings, ot)
    con = connect()
    symbol_to_gene = dict(
        con.execute(
            f"SELECT symbol, gene_id FROM {read_parquet(staged / 'genes.parquet')} WHERE symbol IS NOT NULL"
        ).fetchall()
    )
    rows: list[dict] = []
    curated_keys: set[tuple[str, str]] = set()
    unknown_symbols: list[str] = []
    path = settings.curation_dir / "gene_direction.csv"
    if path.exists():
        with path.open(encoding="utf8", newline="") as handle:
            for row in csv.DictReader(handle):
                gene = symbol_to_gene.get(row.get("gene_symbol") or "")
                if not gene:
                    unknown_symbols.append(row.get("gene_symbol") or "")
                    continue
                rows.append(
                    {
                        "gene_id": gene,
                        "scope": row.get("scope"),
                        "mechanism": row.get("mechanism"),
                        "source": "curated",
                        "citation": row.get("citation"),
                        "status": row.get("status"),
                    }
                )
                curated_keys.add((gene, row.get("scope") or ""))

    # Older snapshots staged only Gene2Phenotype, so that table remains a fallback.
    evidence = staged / "direction_evidence.parquet"
    query = f"SELECT gene_id, disease_id, direction_on_target, source FROM {read_parquet(evidence)}"
    if not evidence.exists():
        evidence = staged / "gene2phenotype.parquet"
        query = f"""SELECT gene_id, disease_id, direction_on_target, 'gene2phenotype' AS source
                     FROM {read_parquet(evidence)} WHERE direction_on_target IS NOT NULL"""
    source_counts: dict[str, int] = defaultdict(int)
    if evidence.exists():
        by_scope: dict[tuple[str, str], set[str]] = defaultdict(set)
        sources_of: dict[tuple[str, str], set[str]] = defaultdict(set)
        generic = scope.generic_branch()
        for gene, disease, direction, source in con.execute(query).fetchall():
            for group in scope.groups_of(disease):
                by_scope[(gene, group)].add(direction)
                sources_of[(gene, group)].add(source)
            if disease in generic:
                by_scope[(gene, GENERIC_SCOPE)].add(direction)
                sources_of[(gene, GENERIC_SCOPE)].add(source)
        for (gene, group), values in sorted(by_scope.items()):
            if (gene, group) not in curated_keys:
                rows.append(
                    {
                        "gene_id": gene,
                        "scope": group,
                        "mechanism": _summarise(values),
                        "source": "+".join(sorted(sources_of[(gene, group)])),
                        "citation": None,
                        "status": "computed",
                    }
                )
                for source in sources_of[(gene, group)]:
                    source_counts[source] += 1
    write_rows(settings.paths.biology / "gene_direction.parquet", rows, DIRECTION_SCHEMA)
    return {
        "rows": len(rows),
        "curated": sum(1 for r in rows if r["source"] == "curated"),
        "unknown_symbols": len(unknown_symbols),
        "computed_rows_by_source": dict(source_counts),
        "computed_loss_of_function": sum(1 for r in rows if r["status"] == "computed" and r["mechanism"] == LOF),
        "computed_gain_of_function": sum(1 for r in rows if r["status"] == "computed" and r["mechanism"] == GOF),
        "computed_mixed": sum(1 for r in rows if r["status"] == "computed" and r["mechanism"] == MIXED),
    }
