"""Build a release: two-axis candidates and evidence cards in a read-only DuckDB file.

There is no weighted sum of the axes. Blending them lowered average precision in the probe. Candidates are sorted by
support tier, then by lowest attention, so that high support with low attention comes first.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from repositioner.biology.direction import DISCORDANT
from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.evaluate.metrics import percentile_ranks
from repositioner.graph.ledger import ledger_file
from repositioner.graph.materialize import build_graph
from repositioner.models.registry import (
    TIER_CAUTION,
    TIER_LOW,
    TIER_NOT_ASSESSABLE,
    TIER_S_A,
    TIER_S_B,
    TIER_S_C,
    fit_scorer,
    support_tier,
)
from repositioner.models.support import DirectionGated, PathwayOverlap
from repositioner.overlay.flags import Overlay
from repositioner.resolve.scope import load_scope
from repositioner.serve import DISCLAIMER

TIER_ORDER = {TIER_S_A: 0, TIER_S_B: 1, TIER_S_C: 2, TIER_LOW: 3, TIER_CAUTION: 4, TIER_NOT_ASSESSABLE: 5}
CARDED_TIERS = {TIER_S_A, TIER_S_B, TIER_S_C, TIER_CAUTION}
FAILED = {"negative", "safety_stop"}
ONGOING = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"}


def _load_trials(settings: Settings, names: dict[str, str]) -> dict[str, list[dict]]:
    """Every evidence row per drug, with the reasons a trial stopped, because failures are useful to a reader."""
    evidence = settings.paths.trials / "trial_evidence.parquet"
    by_drug: dict[str, list[dict]] = defaultdict(list)
    query = f"""SELECT pharm_entity, nct_id, disease_id, stage, stage_rank, role, outcome, outcome_source, includes_children,
                       why_stopped, overall_status, first_posted, condition_role, symptom_domains, date_basis
                FROM {read_parquet(evidence)}
                ORDER BY pharm_entity, stage_rank DESC, first_posted DESC, nct_id, disease_id"""
    for row in connect().execute(query).fetchall():
        by_drug[row[0]].append(
            {
                "nct": row[1],
                "disease_id": row[2],
                "condition": names.get(row[2], row[2]),
                "stage": row[3],
                "stage_rank": row[4],
                "role": row[5],
                "outcome": row[6],
                "outcome_source": row[7],
                "children": row[8],
                "why_stopped": row[9],
                "status": row[10],
                "first_posted": row[11].isoformat() if row[11] else None,
                "condition_role": row[12],
                "symptom_domains": list(row[13] or []),
                "date_basis": row[14],
            }
        )
    return by_drug


def _gene_sources(settings: Settings, members: frozenset[str]) -> dict[str, list[str]]:
    path = ledger_file(settings, "gene_associated_with_disease")
    sources: dict[str, set[str]] = defaultdict(set)
    if not path.exists() or not members:
        return {}
    con = connect()
    con.execute("CREATE TEMP TABLE m(id VARCHAR)")
    con.executemany("INSERT INTO m VALUES (?)", [(member,) for member in sorted(members)])
    seeds = settings.graph.association.seed_sources
    for gene, source in con.execute(
        f"""SELECT DISTINCT subject_id, source FROM {read_parquet(path)} e JOIN m ON e.object_id = m.id
            WHERE leakage_class = 'independent'"""
    ).fetchall():
        if source in seeds:
            sources[gene].add(source)
    return {gene: sorted(values) for gene, values in sources.items()}


def _direction_disclosure(settings: Settings) -> list[str]:
    """S-A and the caution list rest on direction, so readers are told how little of it a person has confirmed."""
    path = settings.paths.biology / "gene_direction.parquet"
    if not path.exists():
        return []
    rows = connect().execute(f"SELECT status, mechanism, count(*) FROM {read_parquet(path)} GROUP BY 1, 2").fetchall()
    adjudicated = sum(n for status, _, n in rows if status == "adjudicated")
    computed = {mechanism: n for status, mechanism, n in rows if status == "computed"}
    total = sum(n for _, _, n in rows)
    return [
        f"Disease mechanism: {adjudicated} of {total} gene and group rows are adjudicated by a person. The rest are "
        f"computed from Open Targets genetic evidence: {computed.get('LoF', 0)} loss of function, "
        f"{computed.get('GoF', 0)} gain of function and {computed.get('mixed', 0)} mixed. That evidence rarely reports "
        "gain of function, so a computed loss of function can be wrong, and both S-A and the caution list inherit that "
        "risk. Each support path on a card names its mechanism source."
    ]


def _evidence_status(in_group: list[dict], approved_elsewhere: bool) -> str:
    if any(row["outcome"] in FAILED for row in in_group):
        return "tested_and_failed"
    if any(row["status"] in ONGOING for row in in_group):
        return "tested_ongoing"
    if in_group:
        return "tested"
    return "approved_elsewhere" if approved_elsewhere else "untested"


def build_release(
    settings: Settings,
    version: str,
    as_of: date | None = None,
    profile: str = "commercial_safe",
    groups: list[str] | None = None,
) -> Path:
    """Score every in-scope group on current knowledge and write the release."""
    scope = load_scope(settings)
    config = settings.models.get("release", {})
    evidence = settings.paths.trials / "trial_evidence.parquet"
    if as_of is None:
        # The newest evidence in the release, so that the same inputs always give the same cutoff.
        as_of = connect().execute(f"SELECT max(first_posted) FROM {read_parquet(evidence)}").fetchone()[0]
    attention = build_graph(settings, as_of, "attention", profile=profile, mode="release", scope=scope)
    support = build_graph(settings, as_of, "support", profile=profile, mode="release", scope=scope)
    attention_scorer = fit_scorer(config.get("attention_scorer", "A1"), attention, settings)
    gated = fit_scorer(config.get("support_scorer", "S1"), support, settings)
    network = fit_scorer(config.get("network_scorer", "S3"), support, settings)
    pathway = PathwayOverlap({"direct_tiers": settings.graph.targets.direct_support_tiers})
    pathway.fit(support)
    assert isinstance(gated, DirectionGated)
    ship_network = bool(config.get("ship_network_tier", False))
    top_fraction = float(config.get("network_top_fraction", 0.1))
    cards_per_group = int(config.get("cards_per_group", 200))
    related_limit = int(config.get("related_trials_per_card", 20))

    overlay = Overlay(settings, scope)
    disease_names = {disease: info.name for disease, info in scope.diseases.items()}
    trials = _load_trials(settings, disease_names)
    genes_path = settings.paths.staged("opentargets", settings.current_version("opentargets")) / "genes.parquet"
    symbols = dict(connect().execute(f"SELECT gene_id, symbol FROM {read_parquet(genes_path)}").fetchall())
    drugs = sorted(set(attention.nodes["drug"]) | set(support.nodes["drug"]))
    support_index = support.index("drug")
    tier_matrix = support.relations["drug_gene_tier"].tocsr()
    gene_names = support.nodes["gene"]
    target_symbols: dict[str, list[str]] = {}
    for drug in drugs:
        position = support_index.get(drug)
        if position is None:
            target_symbols[drug] = []
            continue
        row = tier_matrix[position]
        ordered = sorted(zip(row.data.tolist(), row.indices.tolist(), strict=True))
        target_symbols[drug] = [symbols.get(gene_names[gene], gene_names[gene]) for _, gene in ordered]

    candidates: list[dict] = []
    cards: list[dict] = []
    related_rows: list[dict] = []
    ctgov_processed = settings.current_version("ctgov")
    selected_groups = groups or list(scope.groups)
    for group in selected_groups:
        members = scope.closure(group)
        attention_scores, _, _ = attention_scorer.score_arrays(group, drugs)
        attention_percentile = percentile_ranks(attention_scores)
        direction, gated_scores, paths = gated.classify(group)
        direct_scores, direct_assessable, _ = gated.score_arrays(group, drugs)
        direction_of = dict(zip(support.nodes["drug"], direction, strict=True))
        paths_of = dict(zip(support.nodes["drug"], paths, strict=True))
        network_scores, network_assessable, _ = network.score_arrays(group, drugs)
        network_percentile = percentile_ranks(network_scores)
        sources = _gene_sources(settings, members)
        group_rows = []
        for i, drug in enumerate(drugs):
            has_target = bool(direct_assessable[i])
            status = direction_of.get(drug, "unknown")
            direct = float(np.nan_to_num(direct_scores[i]))
            network_top = bool(network_assessable[i]) and network_percentile[i] >= 1 - top_fraction
            tier = support_tier(has_target, direct, status, network_top, ship_network)
            all_trials = trials.get(drug, [])
            in_group = [row for row in all_trials if row["disease_id"] in members]
            domains = sorted({domain for row in in_group for domain in row["symptom_domains"]})
            flags = overlay.flags(drug)
            info = overlay.entities.get(drug, {})
            group_rows.append(
                {
                    "group": group,
                    "drug_id": drug,
                    "drug_name": info.get("name") or drug,
                    "drug_type": info.get("drug_type"),
                    "max_stage": info.get("max_stage"),
                    "attention_score": float(np.nan_to_num(attention_scores[i])),
                    "attention_percentile": float(attention_percentile[i]),
                    "support_tier": tier,
                    "tier_rank": TIER_ORDER[tier],
                    "direct_score": direct,
                    "direction": status,
                    "network_percentile": float(network_percentile[i]) if network_assessable[i] else None,
                    "tested_in_group": bool(in_group),
                    "n_trials_in_group": len({row["nct"] for row in in_group}),
                    "evidence_status": _evidence_status(in_group, overlay.approved_elsewhere(drug, members)),
                    "target_symbols": ", ".join(target_symbols.get(drug, [])[:8]),
                    "symptom_domains": domains,
                    "paediatric_trials": flags["paediatric_trials"],
                    "serious_warning": flags["serious_warning"],
                    "cytotoxic_class": flags["cytotoxic_class"],
                    "oncology_dominant": flags["oncology_dominant"],
                }
            )
        candidates.extend(group_rows)

        ranked = sorted(group_rows, key=lambda r: (r["tier_rank"], r["attention_percentile"], r["drug_id"]))
        to_card = [r for r in ranked if r["support_tier"] in CARDED_TIERS or r["tested_in_group"]]
        for row in to_card[:cards_per_group]:
            drug = row["drug_id"]
            all_trials = trials.get(drug, [])
            in_group = [t for t in all_trials if t["disease_id"] in members]
            other = [t for t in all_trials if t["disease_id"] not in members][:related_limit]
            support_paths = []
            for path in paths_of.get(drug, []):
                support_paths.append(
                    {
                        **path,
                        "symbol": symbols.get(path["gene"], path["gene"]),
                        "sources": sources.get(path["gene"], []),
                    }
                )
            card = {
                "release": version,
                "disease": {
                    "id": group,
                    "name": scope.label(group),
                    "members": sorted(members),
                    "symptom_domains": row["symptom_domains"],
                },
                "drug": {
                    "id": drug,
                    "name": row["drug_name"],
                    "type": row["drug_type"],
                    "max_stage": row["max_stage"],
                },
                "attention": {
                    "percentile": round(row["attention_percentile"], 4),
                    "routes": [
                        {**route, "name": disease_names.get(route["via"], route["via"])}
                        for route in attention_scorer.routes(group, drug)
                    ],
                },
                "support": {
                    "tier": row["support_tier"],
                    "direction": row["direction"],
                    "paths": support_paths,
                    "shared_pathways": pathway.shared(group, drug),
                    "network_percentile": row["network_percentile"],
                },
                "trials": {"this_disease": in_group[:related_limit], "related": other},
                "flags": {**overlay.flags(drug), "evidence_status": row["evidence_status"]},
                "provenance": {
                    "ctgov_processed": ctgov_processed,
                    "as_of": as_of.isoformat(),
                    "sources": sorted(settings.allowed_sources(profile)),
                },
                "disclaimer": DISCLAIMER,
            }
            cards.append({"group": group, "drug_id": drug, "card": json.dumps(card, default=str)})
        for row in to_card[:cards_per_group]:
            for trial in trials.get(row["drug_id"], [])[: related_limit * 2]:
                related_rows.append(
                    {
                        "group": group,
                        "drug_id": row["drug_id"],
                        "in_group": trial["disease_id"] in members,
                        **{k: v for k, v in trial.items() if k != "symptom_domains"},
                    }
                )

    directory = settings.paths.releases / version
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "release.duckdb"
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    candidates_frame = pl.DataFrame(candidates, infer_schema_length=None)  # noqa: F841 - read by DuckDB below
    cards_frame = pl.DataFrame(cards, schema={"group": pl.String, "drug_id": pl.String, "card": pl.String})  # noqa: F841
    con.execute("CREATE TABLE candidates AS SELECT * FROM candidates_frame")
    con.execute("CREATE TABLE cards AS SELECT * FROM cards_frame")
    if related_rows:
        related_frame = pl.DataFrame(related_rows, infer_schema_length=None)  # noqa: F841
        con.execute("CREATE TABLE related_trials AS SELECT * FROM related_frame")
    else:
        con.execute(
            'CREATE TABLE related_trials ("group" VARCHAR, drug_id VARCHAR, in_group BOOLEAN, nct VARCHAR, disease_id VARCHAR, '
            "condition VARCHAR, stage VARCHAR, stage_rank INTEGER, role VARCHAR, outcome VARCHAR, outcome_source VARCHAR, "
            "children BOOLEAN, why_stopped VARCHAR, status VARCHAR, first_posted VARCHAR, condition_role VARCHAR, date_basis VARCHAR)"
        )
    groups_frame = pl.DataFrame(  # noqa: F841
        [
            {"group": group, "label": scope.label(group), "tier": scope.groups[group].tier, "disease_id": member}
            for group in selected_groups
            for member in sorted(scope.closure(group))
        ],
        schema={"group": pl.String, "label": pl.String, "tier": pl.String, "disease_id": pl.String},
    )
    con.execute("CREATE TABLE groups AS SELECT * FROM groups_frame")
    entities_frame = pl.DataFrame(  # noqa: F841
        [{"chembl_id": chembl_id, "drug_id": entity} for chembl_id, entity in sorted(overlay.entity_of.items())],
        schema={"chembl_id": pl.String, "drug_id": pl.String},
    )
    con.execute("CREATE TABLE drug_ids AS SELECT * FROM entities_frame")
    meta = {
        "release": version,
        "as_of": as_of.isoformat(),
        "profile": profile,
        "ctgov_processed": ctgov_processed,
        "network_tier_shipped": ship_network,
        "graph_hashes": {"attention": attention.content_hash, "support": support.content_hash},
        "disclosures": [*sorted({w for w in support.meta.get("warnings", [])}), *_direction_disclosure(settings)],
        "modifications": (
            "Registry records were parsed, drugs and conditions were mapped to identifiers, arm roles and condition roles "
            "were derived, and outcomes were inferred from posted analyses and stop reasons. See docs/ARCHITECTURE.md."
        ),
        "disclaimer": DISCLAIMER,
        "attributions": {
            name: {
                "licence": settings.sources.sources[name].licence,
                "share_alike": settings.sources.sources[name].share_alike,
                "attribution": settings.sources.sources[name].attribution,
            }
            for name in sorted(settings.allowed_sources(profile))
            if name in settings.sources.sources
        },
    }
    con.execute("CREATE TABLE meta(value VARCHAR)")
    con.execute("INSERT INTO meta VALUES (?)", [json.dumps(meta)])
    con.close()
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return path


__all__ = ["DISCORDANT", "build_release"]
