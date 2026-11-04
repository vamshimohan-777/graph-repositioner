"""Gene-disease evidence with as-of history.

Open Targets association tables include a cumulative score per year, so one release can answer "what was known by
year T" without migrating old release schemas. Trial evidence appears in those tables as clinical_precedence. It
is stored with a trial_derived tag so it can never reach the support graph, and is kept only for the leakage
positive control. Literature co-mention (europepmc) is not stored at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import connect, glob_parquet, read_parquet, sql_list, write_rows

HARMONIC_NORMALISER = sum(1 / i**2 for i in range(1, 2000))
GENE_DISEASE_SCHEMA = pa.schema(
    [
        ("gene_id", pa.string()),
        ("disease_id", pa.string()),
        ("source", pa.string()),
        ("year", pa.int32()),
        ("score", pa.float64()),
    ]
)


def harmonic_score(scores: Iterable[float]) -> float:
    """Open Targets harmonic sum: sorted scores divided by position squared, then normalised."""
    ordered = sorted(scores, reverse=True)
    return sum(value / (position + 1) ** 2 for position, value in enumerate(ordered)) / HARMONIC_NORMALISER


def overall_score(
    source_scores: Mapping[str, float], weights: Mapping[str, float], exclude: Iterable[str] = ()
) -> float:
    """Recompute an overall association, optionally without some sources."""
    excluded = set(exclude)
    return harmonic_score(
        score * weights.get(source, 1.0) for source, score in source_scores.items() if source not in excluded
    )


def _gene_symbol_map(con, staged) -> dict[str, str]:
    return dict(
        con.execute(
            f"SELECT symbol, gene_id FROM {read_parquet(staged / 'genes.parquet')} WHERE symbol IS NOT NULL"
        ).fetchall()
    )


def build_associations(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    """Write the dated gene-disease table: one row per score change, plus undated rows with a null year."""
    ot = ot_version or settings.current_version("opentargets")
    raw = settings.paths.raw("opentargets", ot) / "association_by_datasource_direct"
    if not raw.exists() or not any(raw.glob("*.parquet")):
        raise FileNotFoundError(f"missing association tables under {raw}")
    cfg = settings.graph.association
    kept = sql_list([*cfg.seed_sources, *cfg.trial_derived_sources])
    out = settings.paths.biology
    out.mkdir(parents=True, exist_ok=True)
    target = (out / "gene_disease_open_targets.parquet").as_posix()
    con = connect()
    con.execute(
        f"""
        CREATE TEMP TABLE a AS
        SELECT targetId AS gene_id, diseaseId AS disease_id, aggregationValue AS source,
               associationScore AS score, timeseries
        FROM {glob_parquet(raw)}
        WHERE aggregationValue IN {kept}
        """
    )
    con.execute(
        f"""
        COPY (
            WITH dated AS (
                SELECT gene_id, disease_id, source, u.year AS year, u.associationScore AS score
                FROM (SELECT gene_id, disease_id, source, unnest(timeseries) AS u FROM a)
                WHERE u.year IS NOT NULL AND u.associationScore > 0
            ),
            changes AS (
                SELECT gene_id, disease_id, source, min(year)::INTEGER AS year, score
                FROM dated GROUP BY gene_id, disease_id, source, score
            ),
            undated AS (
                SELECT a.gene_id, a.disease_id, a.source, NULL::INTEGER AS year, a.score
                FROM a ANTI JOIN (SELECT DISTINCT gene_id, disease_id, source FROM dated) d
                     USING (gene_id, disease_id, source)
                WHERE a.score > 0
            )
            SELECT * FROM changes UNION ALL SELECT * FROM undated
        ) TO '{target}' (FORMAT parquet)
        """
    )
    return dict(
        con.execute(
            f"""SELECT coalesce(source || CASE WHEN year IS NULL THEN ':undated' ELSE '' END, ''), count(*)
                FROM read_parquet('{target}') GROUP BY 1 ORDER BY 1"""
        ).fetchall()
    )


def build_curated_associations(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    """Add GenCC and SysNDD as seed sources, dated by their submission and entry dates."""
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    cfg = settings.graph.association
    con = connect()
    genes = _gene_symbol_map(con, staged)
    omim_to_disease: dict[str, str] = {}
    for disease, omim_ids in con.execute(
        f"SELECT disease_id, omim_ids FROM {read_parquet(staged / 'diseases.parquet')}"
    ).fetchall():
        for omim in omim_ids or []:
            omim_to_disease.setdefault(omim, disease)
    rows: list[dict] = []
    gencc = settings.paths.staged("gencc", settings.current_version("gencc")) / "submissions.parquet"
    if gencc.exists():
        for symbol, disease, classification, submitted in con.execute(
            f"SELECT gene_symbol, disease_id, classification, submitted_date FROM {read_parquet(gencc)}"
        ).fetchall():
            score = cfg.gencc_scores.get(classification or "")
            gene = genes.get(symbol)
            if score is not None and gene:
                rows.append(
                    {
                        "gene_id": gene,
                        "disease_id": disease,
                        "source": "gencc",
                        "year": submitted.year if submitted else None,
                        "score": score,
                    }
                )
    generic = settings.scope.generic_branch
    sysndd = settings.paths.staged("sysndd", settings.current_version("sysndd")) / "entities.parquet"
    if sysndd.exists():
        for symbol, disease, category, is_ndd, entered in con.execute(
            f"SELECT gene_symbol, disease_id, category, ndd_phenotype, entry_date FROM {read_parquet(sysndd)}"
        ).fetchall():
            score = cfg.sysndd_scores.get(category or "")
            gene = genes.get(symbol)
            if score is None or not gene or not is_ndd:
                continue
            mapped = omim_to_disease.get(disease) if (disease or "").startswith("OMIM_") else disease
            rows.append(
                {
                    "gene_id": gene,
                    "disease_id": mapped or generic,
                    "source": "sysndd",
                    "year": entered.year if entered else None,
                    "score": score,
                }
            )
    # Keep one row per gene, disease, source and score, at the earliest date.
    best: dict[tuple, dict] = {}
    for row in rows:
        key = (row["gene_id"], row["disease_id"], row["source"], row["score"])
        current = best.get(key)
        if current is None or (row["year"] or 9999) < (current["year"] or 9999):
            best[key] = row
    write_rows(settings.paths.biology / "gene_disease_curated.parquet", list(best.values()), GENE_DISEASE_SCHEMA)
    counts: dict[str, int] = {}
    for row in best.values():
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    return counts
