"""Worksheets for human curators: what to adjudicate next, with the evidence already gathered.

Only a person can turn a seed into truth. These files reduce the reading, but nothing here changes a status or writes
into curation/, so a worksheet can be regenerated at any time without touching a decision.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from repositioner.biology.direction import GENERIC_SCOPE
from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.graph.materialize import build_graph
from repositioner.models.registry import make_scorer
from repositioner.resolve.scope import Scope, load_scope
from repositioner.trials.truth import ADJUDICATED

_DIRECTION_FIELDS = [
    "group",
    "gene_symbol",
    "gene_id",
    "direct_drugs",
    "activators",
    "inhibitors",
    "example_drugs",
    "computed_mechanism",
    "computed_sources",
    "curated_mechanism",
    "curated_status",
    "mechanism",
    "citation",
    "adjudicator",
    "status",
]
_TRUTH_FIELDS = [
    "group",
    "drug_name",
    "symptom_domain",
    "in_truth_file",
    "tier",
    "citation",
    "date_first_known",
    "status",
    "trials_in_group",
    "best_stage",
    "outcomes_from_registry",
    "example_trials",
    "tier_confirmed",
    "citation_confirmed",
    "date_confirmed",
    "adjudicator",
]


def _latest(settings: Settings):
    evidence = read_parquet(settings.paths.trials / "trial_evidence.parquet")
    return connect().execute(f"SELECT max(first_posted) FROM {evidence}").fetchone()[0]


def _write(path: Path, fields: list[str], rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def direction_worksheet(settings: Settings, path: Path | None = None) -> dict:
    """Seed genes that are direct, signed drug targets. Only these can change a direction gate, so they come first."""
    scope = load_scope(settings)
    graph = build_graph(settings, _latest(settings), "support", mode="release", scope=scope)
    scorer = make_scorer("S0", settings)
    scorer.fit(graph)
    genes_table = settings.paths.staged("opentargets", settings.current_version("opentargets")) / "genes.parquet"
    symbols = dict(connect().execute(f"SELECT gene_id, symbol FROM {read_parquet(genes_table)}").fetchall())
    entities = read_parquet(settings.paths.biology / "drug_entities.parquet")
    drug_names = dict(connect().execute(f"SELECT pharm_entity, name FROM {entities}").fetchall())
    computed: dict[tuple[str, str], tuple[str, str]] = {}
    curated: dict[tuple[str, str], tuple[str, str]] = {}
    for row in graph.tables.get("direction", []):
        key = (row["scope"], row["gene_id"])
        if row["source"] == "curated":
            curated[key] = (row["mechanism"], row["status"])
        else:
            computed[key] = (row["mechanism"], row["source"])
    gene_names = graph.nodes["gene"]
    names = graph.nodes["drug"]
    direct = scorer.direct.tocsc()
    sign = scorer.sign.tocsc()
    rows = []
    for group in sorted(scope.groups):
        seeds = scorer.seed_scores(group)
        for gene in np.flatnonzero(seeds):
            drugs = direct[:, gene].indices
            if len(drugs) == 0:
                continue
            column = sign[:, gene]
            activators = int((column.data > 0).sum())
            inhibitors = int((column.data < 0).sum())
            gene_id = gene_names[gene]
            own = computed.get((group, gene_id)) or computed.get((GENERIC_SCOPE, gene_id)) or ("", "")
            mine = curated.get((group, gene_id)) or curated.get((GENERIC_SCOPE, gene_id)) or ("", "")
            rows.append(
                {
                    "group": group,
                    "gene_symbol": symbols.get(gene_id, gene_id),
                    "gene_id": gene_id,
                    "direct_drugs": len(drugs),
                    "activators": activators,
                    "inhibitors": inhibitors,
                    "example_drugs": "; ".join(sorted(drug_names.get(names[d]) or names[d] for d in drugs[:6])),
                    "computed_mechanism": own[0],
                    "computed_sources": own[1],
                    "curated_mechanism": mine[0],
                    "curated_status": mine[1],
                    "mechanism": "",
                    "citation": "",
                    "adjudicator": "",
                    "status": "",
                }
            )
    rows.sort(key=lambda row: (bool(row["curated_status"] == ADJUDICATED), -row["direct_drugs"], row["group"]))
    target = path or settings.paths.review / "gene_direction_todo.csv"
    return {
        "file": str(target),
        "rows": _write(target, _DIRECTION_FIELDS, rows),
        "genes": len({r["gene_id"] for r in rows}),
    }


def _registry_summary(settings: Settings, scope: Scope) -> dict[tuple[str, str], dict]:
    """Per group and drug: trials, best stage and what the registry says happened."""
    evidence = read_parquet(settings.paths.trials / "trial_evidence.parquet")
    summary: dict[tuple[str, str], dict] = {}
    members = {disease: group for group in scope.groups for disease in scope.closure(group)}
    by_pair: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    for entity, disease, nct, stage, rank, outcome, source in (
        connect()
        .execute(
            f"""SELECT pharm_entity, disease_id, nct_id, stage, stage_rank, outcome, outcome_source FROM {evidence}
                WHERE role IN ('experimental', 'other', 'unknown') AND condition_role <> 'population'"""
        )
        .fetchall()
    ):
        group = members.get(disease)
        if group:
            by_pair[(group, entity)].append((nct, stage, rank or 0, outcome, source))
    for key, rows in by_pair.items():
        trials = {row[0] for row in rows}
        best = max(rows, key=lambda row: row[2])
        counted: dict[str, int] = defaultdict(int)
        for _nct, outcome in {(row[0], row[3]) for row in rows}:
            counted[outcome] += 1
        summary[key] = {
            "trials": len(trials),
            "best_stage": best[1],
            "outcomes": "; ".join(f"{name}: {count}" for name, count in sorted(counted.items())),
            "examples": "; ".join(sorted(trials)[:6]),
            "informative": any(row[3] in ("positive", "negative", "safety_stop") and row[2] >= 2 for row in rows),
        }
    return summary


def truth_worksheet(settings: Settings, path: Path | None = None) -> dict:
    """Rows waiting for adjudication, then trial results that nobody has reviewed yet, as suggestions."""
    scope = load_scope(settings)
    summary = _registry_summary(settings, scope)
    truth = settings.paths.labels / "ndd_truth.parquet"
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    if truth.exists():
        for group, entity, name, tier, domain, status, known, citation in (
            connect()
            .execute(
                f"""SELECT "group", pharm_entity, drug_name, tier, symptom_domain, status, date_first_known, citation
                    FROM {read_parquet(truth)} ORDER BY "group", tier, drug_name"""
            )
            .fetchall()
        ):
            seen.add((group, entity))
            if status == ADJUDICATED:
                continue
            info = summary.get((group, entity), {})
            rows.append(
                {
                    "group": group,
                    "drug_name": name,
                    "symptom_domain": domain,
                    "in_truth_file": True,
                    "tier": tier,
                    "citation": citation,
                    "date_first_known": known,
                    "status": status,
                    "trials_in_group": info.get("trials", 0),
                    "best_stage": info.get("best_stage"),
                    "outcomes_from_registry": info.get("outcomes"),
                    "example_trials": info.get("examples"),
                }
            )
    entities = read_parquet(settings.paths.biology / "drug_entities.parquet")
    names = dict(connect().execute(f"SELECT pharm_entity, name FROM {entities}").fetchall())
    suggested = [
        (key, info)
        for key, info in summary.items()
        if info["informative"] and key not in seen and key[0] in scope.groups
    ]
    suggested.sort(key=lambda item: (item[0][0], -item[1]["trials"], item[0][1]))
    for (group, entity), info in suggested:
        rows.append(
            {
                "group": group,
                "drug_name": names.get(entity) or entity,
                "in_truth_file": False,
                "trials_in_group": info["trials"],
                "best_stage": info["best_stage"],
                "outcomes_from_registry": info["outcomes"],
                "example_trials": info["examples"],
            }
        )
    target = path or settings.paths.review / "truth_todo.csv"
    return {"file": str(target), "rows": _write(target, _TRUTH_FIELDS, rows), "suggested": len(suggested)}


def draw_role_sample(settings: Settings, path: Path, n_ndd: int = 200, n_global: int = 100, seed: int = 17) -> int:
    """A blank sample of arm role decisions for Gate 1. Annotators read the trial and record the role they find."""
    import random

    from repositioner.resolve.drugs import strict_ndd_trials

    mentions = read_parquet(settings.paths.resolved / "drug_mentions.parquet")
    ndd_trials = strict_ndd_trials(settings, settings.current_version("ctgov"))
    ndd, other = [], []
    for nct, idx, mention in (
        connect()
        .execute(f"SELECT nct_id, idx, mention FROM {mentions} WHERE pharm_entity IS NOT NULL ORDER BY nct_id, idx")
        .fetchall()
    ):
        (ndd if nct in ndd_trials else other).append((nct, idx, mention))
    rng = random.Random(seed)
    chosen = [("ndd", row) for row in rng.sample(ndd, min(n_ndd, len(ndd)))]
    chosen += [("global", row) for row in rng.sample(other, min(n_global, len(other)))]
    rng.shuffle(chosen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "sample", "mention", "intervention", "annotator_a", "annotator_b", "gold"])
        for sample, (nct, idx, mention) in chosen:
            writer.writerow(["role", sample, f"{nct}:{idx}", mention, "", "", ""])
    return len(chosen)
