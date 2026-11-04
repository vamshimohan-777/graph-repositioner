"""Build a leak-safe graph for a given date, holdout, licence profile and axis.

A graph is a pure function of its inputs, and a fold is always rebuilt, never made by masking a shared graph.
The support axis refuses any trial-derived or label evidence. Attention and support graphs share this function
but contain different relations.

as_of censoring by layer:
- trials: first posted on or before the cutoff, because a trial is knowable when posted, not when it starts.
- trial outcome: used only if its date is on or before the cutoff; the registry overwrites history otherwise.
- gene-disease: yearly history from one release; evidence with no date is excluded from folds.
- mechanisms and networks: the latest staged version released by the cutoff. Using an earlier-than-any fallback
  is recorded and reported as an L5 warning, and only sources named in configuration may do it.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np
import scipy.sparse as sp

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, sql_list
from repositioner.graph.bundle import GraphBundle, Holdout, ProvenanceEntry, sparse_from_rows
from repositioner.graph.ledger import INDEPENDENT, LABEL, STRUCTURE, TRIAL_DERIVED, ledger_file
from repositioner.resolve.scope import Scope, load_scope
from repositioner.trials.outcome import ADMINISTRATIVE_STOP, NEGATIVE, POSITIVE, SAFETY_STOP

TRIAL_EDGE_MODES = ("raw", "role_filtered", "outcome_aware")
OUTCOME_WEIGHT = {POSITIVE: 1.0, "unknown": 0.75, ADMINISTRATIVE_STOP: 0.5, NEGATIVE: 0.25, SAFETY_STOP: 0.25}


class GraphBuildError(RuntimeError):
    pass


def _check_axis_classes(axis: str, classes: set[str]) -> None:
    allowed = {"support": {INDEPENDENT, STRUCTURE}, "attention": {TRIAL_DERIVED, STRUCTURE}}[axis]
    bad = classes - allowed
    if LABEL in classes or bad:
        raise GraphBuildError(f"{axis} graph refuses leakage classes {sorted(bad | ({LABEL} & classes))}")


def resolve_holdout(
    holdout: Holdout, scope: Scope, settings: Settings
) -> tuple[set[str], set[str], set[tuple[str, str]]]:
    """Close a holdout over disease relationships and drug identity."""
    diseases: set[str] = set(holdout.diseases)
    for group in holdout.groups:
        diseases |= set(scope.closure(group))
    for disease in holdout.diseases:
        info = scope.diseases.get(disease)
        if info:
            diseases |= set(info.descendants)
    identity = _drug_identity(settings)
    drugs = {identity.get(drug, drug) for drug in holdout.drugs}
    pairs: set[tuple[str, str]] = set()
    for drug, disease_or_group in holdout.pairs:
        for disease in scope.closure(disease_or_group):
            pairs.add((identity.get(drug, drug), disease))
    return diseases, drugs, pairs


def _drug_identity(settings: Settings) -> dict[str, str]:
    """Map any ChEMBL ID to its pharm_entity, so that hiding a drug also hides its salts and stereoisomers."""
    path = settings.paths.biology / "drug_entities.parquet"
    if not path.exists():
        return {}
    identity: dict[str, str] = {}
    for entity, parents, drugs in (
        connect().execute(f"SELECT pharm_entity, parent_ids, drug_ids FROM {read_parquet(path)}").fetchall()
    ):
        for chembl_id in [*(parents or []), *(drugs or [])]:
            identity[chembl_id] = entity
    return identity


def _select_versions(
    con,
    settings: Settings,
    table: str,
    as_of: date,
    allowed_licences: set[str],
    relation: str,
    mode: str = "fold",
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], bool]]:
    """For each source choose the latest version released by the cutoff. Falls back only where allowed.

    A release describes current knowledge, so it always takes the newest version.
    """
    rows = con.execute(
        f"SELECT DISTINCT source, source_version, valid_from, licence_tag FROM {table} ORDER BY source, valid_from"
    ).fetchall()
    by_source: dict[str, list[tuple[str, date, str]]] = defaultdict(list)
    for source, version, valid_from, licence in rows:
        if licence in allowed_licences:
            by_source[source].append((version, valid_from, licence))
    chosen: list[tuple[str, str]] = []
    fallback: dict[tuple[str, str], bool] = {}
    permitted = set(settings.graph.as_of.version_fallback_allowed)
    for source, versions in by_source.items():
        visible = versions if mode == "release" else [v for v in versions if v[1] is not None and v[1] <= as_of]
        if visible:
            chosen.append((source, visible[-1][0]))
            fallback[(source, visible[-1][0])] = False
        elif versions[0][2] in permitted:
            chosen.append((source, versions[0][0]))
            fallback[(source, versions[0][0])] = True
        else:
            raise GraphBuildError(f"{relation}: {source} has no version released by {as_of} and may not fall back")
    return chosen, fallback


def _pairs_clause(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return "FALSE"
    return " OR ".join(
        "(source = '" + source + "' AND source_version = '" + version + "')" for source, version in sorted(pairs)
    )


def build_graph(
    settings: Settings,
    as_of: date,
    axis: str,
    holdout: Holdout | None = None,
    profile: str = "commercial_safe",
    mode: str = "fold",
    trial_edge_mode: str = "role_filtered",
    scope: Scope | None = None,
    check_leaks: bool = True,
    seed_sources: list[str] | None = None,
) -> GraphBundle:
    """Materialise one graph. mode is 'fold' for backtests or 'release' for current knowledge.

    seed_sources replaces the configured disease gene sources, for sensitivity runs. The academic profile adds its
    own sources to the defaults, and the licence filter still applies either way.
    """
    if axis not in ("attention", "support"):
        raise ValueError(f"unknown axis: {axis}")
    if mode not in ("fold", "release"):
        raise ValueError(f"unknown mode: {mode}")
    scope = scope or load_scope(settings)
    holdout = holdout or Holdout()
    allowed = settings.allowed_sources(profile) | {"curation"}
    if axis == "attention":
        bundle = _build_attention(settings, as_of, holdout, profile, mode, trial_edge_mode, scope, allowed)
    else:
        bundle = _build_support(settings, as_of, holdout, profile, mode, scope, allowed, seed_sources)
    bundle.compute_hash()
    if check_leaks:
        from repositioner.evaluate.leakage import assert_graph_clean

        assert_graph_clean(bundle, settings, scope)
    return bundle


def trial_filters(settings: Settings, trial_edge_mode: str) -> list[str]:
    """SQL conditions for trial evidence that may feed a graph. Evaluation uses the same ones to define events."""
    cfg = settings.graph.trials
    types = list(cfg.intervention_types) + (["DIETARY_SUPPLEMENT"] if cfg.include_supplements else [])
    filters = [f"intervention_type IN {sql_list(types)}"]
    if trial_edge_mode != "raw":
        filters.append(f"role IN {sql_list(cfg.hypothesis_roles)}")
        filters.append(f"(purpose IS NULL OR purpose IN {sql_list(cfg.graph_purposes)})")
        filters.append("condition_role <> 'population'")
    return filters


def _build_attention(settings, as_of, holdout, profile, mode, trial_edge_mode, scope, allowed) -> GraphBundle:
    if trial_edge_mode not in TRIAL_EDGE_MODES:
        raise ValueError(f"unknown trial edge mode: {trial_edge_mode}")
    if "ctgov" not in allowed:
        raise GraphBuildError(f"profile {profile} excludes the trial registry")
    path = settings.paths.trials / "trial_evidence.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing trial evidence: {path}. Run: gr evidence build")
    filters = [f"first_posted <= DATE '{as_of.isoformat()}'", *trial_filters(settings, trial_edge_mode)]
    con = connect()
    rows = con.execute(
        f"""
        SELECT pharm_entity, disease_id,
               min(year(first_posted))::INTEGER AS first_year,
               count(DISTINCT nct_id) AS n_trials,
               max(stage_rank) AS best_stage,
               list(CASE WHEN outcome_date IS NOT NULL AND outcome_date <= DATE '{as_of.isoformat()}'
                         THEN outcome ELSE 'unknown' END) AS outcomes,
               max(CASE WHEN outcome_date <= DATE '{as_of.isoformat()}' THEN outcome_date END) AS last_outcome_date,
               max(first_posted) AS last_posted
        FROM {read_parquet(path)}
        WHERE {" AND ".join(filters)}
        GROUP BY pharm_entity, disease_id
        ORDER BY pharm_entity, disease_id
        """
    ).fetchall()
    hidden_diseases, hidden_drugs, hidden_pairs = resolve_holdout(holdout, scope, settings)
    kept = [
        row
        for row in rows
        if row[1] not in hidden_diseases and row[0] not in hidden_drugs and (row[0], row[1]) not in hidden_pairs
    ]
    drugs = sorted({row[0] for row in kept})
    diseases = sorted({row[1] for row in kept})
    drug_index = {name: i for i, name in enumerate(drugs)}
    disease_index = {name: i for i, name in enumerate(diseases)}
    shape = (len(drugs), len(diseases))
    edge, year, trials, stage = [], [], [], []
    last_outcome: date | None = None
    last_posted: date | None = None
    for entity, disease, first_year, n_trials, best_stage, outcomes, outcome_date, posted in kept:
        i, j = drug_index[entity], disease_index[disease]
        if trial_edge_mode == "outcome_aware":
            weight = max(OUTCOME_WEIGHT.get(outcome, 0.75) for outcome in outcomes)
        else:
            weight = 1.0
        edge.append((i, j, weight))
        year.append((i, j, float(first_year)))
        trials.append((i, j, float(n_trials)))
        stage.append((i, j, float(best_stage)))
        if outcome_date and (last_outcome is None or outcome_date > last_outcome):
            last_outcome = outcome_date
        if posted and (last_posted is None or posted > last_posted):
            last_posted = posted
    relations = {
        "drug_disease": sparse_from_rows(edge, shape),
        "drug_disease_first_year": sparse_from_rows(year, shape, "min"),
        "drug_disease_trials": sparse_from_rows(trials, shape),
        "drug_disease_stage": sparse_from_rows(stage, shape),
    }
    provenance = [
        ProvenanceEntry(
            relation="drug_disease",
            source="ctgov",
            source_version=settings.current_version("ctgov"),
            leakage_class=TRIAL_DERIVED,
            licence_tag="ctgov",
            n_edges=len(edge),
            max_valid_from=last_posted.isoformat() if last_posted else None,
        )
    ]
    groups = {group: scope.closure(group) for group in scope.groups}
    return GraphBundle(
        as_of=as_of,
        axis="attention",
        profile=profile,
        mode=mode,
        holdout=holdout,
        nodes={"drug": drugs, "disease": diseases},
        relations=relations,
        groups=groups,
        provenance=provenance,
        meta={
            "trial_edge_mode": trial_edge_mode,
            "hidden_diseases": sorted(hidden_diseases),
            "hidden_drugs": sorted(hidden_drugs),
            "max_outcome_date": last_outcome.isoformat() if last_outcome else None,
        },
    )


def _build_support(settings, as_of, holdout, profile, mode, scope, allowed, seed_sources=None) -> GraphBundle:
    con = connect()
    provenance: list[ProvenanceEntry] = []
    warnings: list[str] = []
    cfg = settings.graph

    def table(predicate: str) -> str | None:
        path = ledger_file(settings, predicate)
        return read_parquet(path) if path.exists() else None

    target_table = table("drug_acts_on_gene")
    drug_edges: list[tuple] = []
    if target_table:
        classes = {row[0] for row in con.execute(f"SELECT DISTINCT leakage_class FROM {target_table}").fetchall()}
        _check_axis_classes("support", classes)
        chosen, fallback = _select_versions(con, settings, target_table, as_of, allowed, "drug_acts_on_gene", mode)
        drug_edges = con.execute(
            f"""SELECT subject_id, object_id, sign, json_extract(attrs, '$.tier')::INTEGER AS tier,
                       source, source_version
                FROM {target_table} WHERE {_pairs_clause(chosen)}"""
        ).fetchall()
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for row in drug_edges:
            counts[(row[4], row[5])] += 1
        for key in chosen:
            if fallback[key]:
                warnings.append(f"drug_acts_on_gene: {key[0]} {key[1]} is newer than {as_of}")
            provenance.append(
                ProvenanceEntry(
                    relation="drug_gene",
                    source=key[0],
                    source_version=key[1],
                    leakage_class=INDEPENDENT,
                    licence_tag=key[0],
                    n_edges=counts.get(key, 0),
                    max_valid_from=None,
                    version_fallback=fallback[key],
                )
            )

    assoc_table = table("gene_associated_with_disease")
    gene_disease: list[tuple[str, str, float]] = []
    if assoc_table:
        chosen_seeds = seed_sources or [
            *cfg.association.seed_sources,
            *(cfg.association.academic_seed_sources if profile == "academic" else []),
        ]
        seeds = sql_list(chosen_seeds)
        allowed_sql = sql_list(allowed)
        # A fold sees only dated evidence up to its cutoff. A release sees everything known, dated or not.
        visible = "TRUE" if mode == "release" else f"valid_from <= DATE '{as_of.isoformat()}'"
        where = f"""leakage_class = '{INDEPENDENT}' AND source IN {seeds} AND licence_tag IN {allowed_sql}
                    AND {visible}"""
        gene_disease = con.execute(
            f"SELECT subject_id, object_id, max(weight) FROM {assoc_table} WHERE {where} GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
        for source, version, licence, n, max_valid, n_undated in con.execute(
            f"""SELECT source, source_version, any_value(licence_tag), count(*), max(valid_from),
                       count(*) FILTER (WHERE valid_from IS NULL)
                FROM {assoc_table} WHERE {where} GROUP BY 1, 2 ORDER BY 1, 2"""
        ).fetchall():
            provenance.append(
                ProvenanceEntry(
                    relation="gene_disease",
                    source=source,
                    source_version=version,
                    leakage_class=INDEPENDENT,
                    licence_tag=licence,
                    n_edges=n,
                    max_valid_from=max_valid.isoformat() if max_valid else None,
                    n_undated=n_undated,
                )
            )

    link_table = table("gene_interacts_with_gene")
    network_edges: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if link_table:
        chosen, fallback = _select_versions(con, settings, link_table, as_of, allowed, "gene_interacts_with_gene", mode)
        for gene_a, gene_b, network, _source, _version in con.execute(
            f"""SELECT subject_id, object_id, json_extract_string(attrs, '$.network'), source, source_version
                FROM {link_table} WHERE {_pairs_clause(chosen)}"""
        ).fetchall():
            network_edges[network].append((gene_a, gene_b))
        for key in chosen:
            if fallback[key]:
                warnings.append(f"gene_interacts_with_gene: {key[0]} {key[1]} is newer than {as_of}")
            provenance.append(
                ProvenanceEntry(
                    relation="gene_gene",
                    source=key[0],
                    source_version=key[1],
                    leakage_class=INDEPENDENT,
                    licence_tag=key[0],
                    n_edges=0,
                    max_valid_from=None,
                    version_fallback=fallback[key],
                )
            )

    pathway_table = table("gene_member_of_pathway")
    pathways = con.execute(f"SELECT subject_id, object_id FROM {pathway_table}").fetchall() if pathway_table else []
    phenotype_table = table("disease_has_phenotype")
    phenotypes = (
        con.execute(f"SELECT subject_id, object_id FROM {phenotype_table}").fetchall() if phenotype_table else []
    )
    parent_table = table("disease_is_a_disease")
    parents = con.execute(f"SELECT subject_id, object_id FROM {parent_table}").fetchall() if parent_table else []

    genes = sorted(
        {row[1] for row in drug_edges}
        | {row[0] for row in gene_disease}
        | {gene for edges in network_edges.values() for pair in edges for gene in pair}
    )
    gene_index = {name: i for i, name in enumerate(genes)}
    drugs = sorted({row[0] for row in drug_edges})
    drug_index = {name: i for i, name in enumerate(drugs)}
    closure_ids = {member for group in scope.groups for member in scope.closure(group)}
    diseases = sorted({row[1] for row in gene_disease} | closure_ids | {row[0] for row in phenotypes})
    disease_index = {name: i for i, name in enumerate(diseases)}

    tier_rows, sign_rows = [], []
    for entity, gene, sign, tier, _source, _version in drug_edges:
        i, j = drug_index[entity], gene_index[gene]
        tier_rows.append((i, j, float(tier)))
        if sign:
            sign_rows.append((i, j, float(sign)))
    relations: dict[str, sp.csr_matrix] = {
        "drug_gene_tier": sparse_from_rows(tier_rows, (len(drugs), len(genes)), "min"),
        "gene_disease": sparse_from_rows(
            [(gene_index[g], disease_index[d], float(s)) for g, d, s in gene_disease],
            (len(genes), len(diseases)),
        ),
    }
    # Conflicting signs on one drug-gene edge cancel to unknown rather than picking a side.
    sign_totals: dict[tuple[int, int], set[float]] = defaultdict(set)
    for i, j, value in sign_rows:
        sign_totals[(i, j)].add(value)
    relations["drug_gene_sign"] = sparse_from_rows(
        [(i, j, next(iter(values))) for (i, j), values in sign_totals.items() if len(values) == 1],
        (len(drugs), len(genes)),
    )
    for network, edges in network_edges.items():
        pairs = [(gene_index[a], gene_index[b], 1.0) for a, b in edges] + [
            (gene_index[b], gene_index[a], 1.0) for a, b in edges
        ]
        relations[f"gene_gene:{network}"] = sparse_from_rows(pairs, (len(genes), len(genes)))
    pathway_names = sorted({row[1] for row in pathways if row[0] in gene_index})
    pathway_index = {name: i for i, name in enumerate(pathway_names)}
    relations["gene_pathway"] = sparse_from_rows(
        [(gene_index[g], pathway_index[p], 1.0) for g, p in pathways if g in gene_index],
        (len(genes), len(pathway_names)),
    )
    phenotype_names = sorted({row[1] for row in phenotypes})
    phenotype_index = {name: i for i, name in enumerate(phenotype_names)}
    relations["disease_phenotype"] = sparse_from_rows(
        [(disease_index[d], phenotype_index[p], 1.0) for d, p in phenotypes if d in disease_index],
        (len(diseases), len(phenotype_names)),
    )
    relations["disease_parent"] = sparse_from_rows(
        [(disease_index[d], disease_index[p], 1.0) for d, p in parents if d in disease_index and p in disease_index],
        (len(diseases), len(diseases)),
    )

    direction = settings.paths.biology / "gene_direction.parquet"
    direction_rows: list[dict] = []
    if direction.exists():
        for gene, direction_scope, mechanism, source, status in con.execute(
            f"SELECT gene_id, scope, mechanism, source, status FROM {read_parquet(direction)}"
        ).fetchall():
            direction_rows.append(
                {"gene_id": gene, "scope": direction_scope, "mechanism": mechanism, "source": source, "status": status}
            )

    groups = {group: scope.closure(group) for group in scope.groups}
    groups["NDD_generic"] = scope.generic_branch()
    return GraphBundle(
        as_of=as_of,
        axis="support",
        profile=profile,
        mode=mode,
        holdout=holdout,
        nodes={
            "drug": drugs,
            "gene": genes,
            "disease": diseases,
            "pathway": pathway_names,
            "phenotype": phenotype_names,
        },
        relations=relations,
        groups=groups,
        provenance=provenance,
        tables={"direction": direction_rows},
        meta={
            "warnings": warnings,
            "networks": sorted(network_edges),
            "seed_threshold": cfg.association.seed_threshold,
        },
    )


def csr_row_lists(matrix: sp.csr_matrix) -> list[np.ndarray]:
    """Column indices per row, for small analyses that need Python-level access."""
    return [matrix.indices[matrix.indptr[i] : matrix.indptr[i + 1]] for i in range(matrix.shape[0])]
