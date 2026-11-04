"""Evaluation tasks.

E1: does attention predict new trials?
E2: does support predict success, among tested pairs?
E3: does support extend beyond direct evidence?
E4: are known NDD outcomes ranked sensibly? Descriptive.
E5: are known failures distinguished from successes? Descriptive.
H2: do role-filtered and outcome-aware trial edges beat raw co-occurrence?
TXT: does trial text add anything to attention? WP3.6 keeps it only if it does.
robustness: frozen gene lists, network swap, the academic profile, drug-class holdouts, novel mechanisms and strata.

E0 and E6 live in evaluate.entity and evaluate.review.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from repositioner.config import EntryFold, Settings, SuccessCohort
from repositioner.dbutil import connect, read_parquet, sql_list
from repositioner.evaluate import metrics as m
from repositioner.evaluate.leakage import check_graph, check_labels, check_scorer, check_universe
from repositioner.evaluate.sealed import Seal
from repositioner.graph.bundle import GraphBundle, Holdout
from repositioner.graph.materialize import build_graph, trial_filters
from repositioner.models.registry import fit_scorer
from repositioner.resolve.scope import Scope, load_scope
from repositioner.trials.truth import ADJUDICATED

AXIS_OF = {
    "A0": "attention",
    "A1": "attention",
    "A2": "attention",
    "A3": "attention",
    "A4": "attention",
    "A4E": "attention",
    "A4S": "attention",
    "A5": "attention",
    "A5E": "attention",
    "S0": "support",
    "S1": "support",
    "S2": "support",
    "S3": "support",
    "S4": "support",
    "S5": "support",
    "S6": "support",
    "control_overall_with_clinical": "support",
}
NETWORK_SCORERS = {"S2", "S3", "S4", "S5", "S6"}
# Too slow to refit for every year of a cohort, so these fit once on the cohort's start. They see older biology than
# the yearly scorers do, which can only understate them.
COHORT_SCORERS = {"S4", "S5", "S6"}
# These learn from labelled pairs, which the harness has to supply.
PAIR_TRAINED = {"S5", "S6"}
TEXT_DISCLOSURE = (
    "Trial text is the wording in the registry snapshot, not the wording on the day each trial was posted. A record "
    "edited after a cutoff could carry later words into an earlier fold. A4S reads only records with no update after "
    "the cutoff; compare it with A4 to judge the effect."
)


@dataclass
class EvalContext:
    settings: Settings
    scope: Scope
    profile: str = "commercial_safe"
    _graphs: dict = field(default_factory=dict)
    _labelled: list | None = None

    @classmethod
    def create(cls, settings: Settings, profile: str = "commercial_safe") -> EvalContext:
        return cls(settings, load_scope(settings), profile)

    def graph(
        self,
        as_of: date,
        axis: str,
        holdout: Holdout | None = None,
        trial_edge_mode: str = "role_filtered",
        mode: str = "fold",
        seed_sources: tuple[str, ...] | None = None,
    ) -> GraphBundle:
        key = (as_of, axis, holdout, trial_edge_mode, mode, seed_sources)
        if key not in self._graphs:
            self._graphs[key] = build_graph(
                self.settings,
                as_of,
                axis,
                holdout=holdout,
                profile=self.profile,
                mode=mode,
                trial_edge_mode=trial_edge_mode,
                scope=self.scope,
                seed_sources=list(seed_sources) if seed_sources else None,
            )
        return self._graphs[key]

    def clear(self) -> None:
        self._graphs.clear()


def _evidence(settings: Settings) -> str:
    return read_parquet(settings.paths.trials / "trial_evidence.parquet")


def load_first_dates(settings: Settings, trial_edge_mode: str = "role_filtered") -> dict[str, dict[str, date]]:
    """First qualifying trial date per disease and drug, using the same filters as the attention graph."""
    filters = " AND ".join(trial_filters(settings, trial_edge_mode))
    query = f"""SELECT disease_id, pharm_entity, min(first_posted) FROM {_evidence(settings)}
                WHERE {filters} GROUP BY 1, 2"""
    by_disease: dict[str, dict[str, date]] = defaultdict(dict)
    for disease, entity, first in connect().execute(query).fetchall():
        by_disease[disease][entity] = first
    return by_disease


def _first_in_group(first_dates: dict[str, dict[str, date]], members: frozenset[str]) -> dict[str, date]:
    first: dict[str, date] = {}
    for disease in members:
        for entity, day in first_dates.get(disease, {}).items():
            if entity not in first or day < first[entity]:
                first[entity] = day
    return first


def _first_seen(first_dates: dict[str, dict[str, date]]) -> dict[str, date]:
    seen: dict[str, date] = {}
    for rows in first_dates.values():
        for entity, day in rows.items():
            if entity not in seen or day < seen[entity]:
                seen[entity] = day
    return seen


def _ranking_metrics(settings: Settings, labels: np.ndarray, scores: np.ndarray, assessable: np.ndarray) -> dict:
    cfg = settings.eval.metrics
    result = {
        "ap": m.average_precision(labels, scores, cfg.seed),
        "auroc": m.auroc(labels, scores),
        "enrichment": m.enrichment_factor(labels, scores, cfg.enrichment_fraction, cfg.seed),
        "n_assessable": int(assessable.sum()),
        "positives_assessable": int((labels & assessable).sum()),
    }
    for k in cfg.hits_at:
        result[f"hits_at_{k}"] = m.hits_at(labels, scores, k, cfg.seed)
    if (labels & assessable).sum() >= 3 and (~labels & assessable).sum() >= 3:
        result["auroc_assessable"] = m.auroc(labels[assessable], scores[assessable])
    return result


def _macro(rows: list[dict], scorer: str, fold: str) -> dict:
    chosen = [row for row in rows if row["scorer"] == scorer and row["fold"] == fold]
    if not chosen:
        return {}

    def mean(key: str) -> float | None:
        values = [row[key] for row in chosen if row.get(key) is not None and np.isfinite(row[key])]
        return float(np.mean(values)) if values else None

    summary = {
        "fold": fold,
        "scorer": scorer,
        "groups": len(chosen),
        "positives": sum(row["positives"] for row in chosen),
        "macro_ap": mean("ap"),
        "macro_auroc": mean("auroc"),
        "macro_auroc_assessable": mean("auroc_assessable"),
        "macro_enrichment": mean("enrichment"),
    }
    for key in chosen[0]:
        if key.startswith("hits_at_"):
            summary[key] = sum(row[key] for row in chosen)
    return summary


def run_entry(
    ctx: EvalContext,
    scorers: list[str],
    folds: list[EntryFold] | None = None,
    groups: list[str] | None = None,
    unseal: bool = False,
    force_rerun: bool = False,
    trial_edge_mode: str = "role_filtered",
    overrides: dict[str, dict] | None = None,
    baselines: tuple[str, ...] = ("A0",),
    keep_arrays: bool = False,
    event_mode: str = "role_filtered",
) -> dict:
    """E1. Candidates have an earlier trial outside the group and none inside it by the cutoff. A positive is a
    first trial in the group during the test window.

    Events and candidates use the role-filtered definition, whatever edges the attention graph holds. Otherwise raw
    edges would be judged on an easier question, since a comparator mention would count as a new trial. Only the pilot
    replication changes event_mode, because the pilot itself counted any mention as an event.

    Each scorer is compared with each named baseline, per fold and pooled across folds, on within-group percentiles.
    The interval comes from resampling candidates, so it ignores correlation within a group and is if anything narrow.
    """
    settings = ctx.settings
    folds = folds if folds is not None else [fold for fold in settings.eval.entry_folds if not fold.sealed]
    groups = groups or ctx.scope.tier("A")
    first_dates = load_first_dates(settings, event_mode)
    first_seen = _first_seen(first_dates)
    seal = Seal(settings)
    minimum = settings.eval.metrics.min_positives_per_group
    rows: list[dict] = []
    skipped: list[dict] = []
    summaries: list[dict] = []
    comparisons: list[dict] = []
    checks: dict[str, list[dict]] = {}
    arrays: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {}
    overrides = overrides or {}

    for fold in folds:
        seal.open_window(fold.name, fold.sealed, unseal, f"E1:{trial_edge_mode}", force_rerun)
        as_of = fold.train_through
        attention = ctx.graph(as_of, "attention", trial_edge_mode=trial_edge_mode)
        candidates = ctx.graph(as_of, "attention", trial_edge_mode=event_mode).nodes["drug"]
        fitted = {}
        for name in scorers:
            axis = AXIS_OF[name]
            graph = attention if axis == "attention" else ctx.graph(as_of, "support")
            config = overrides.get(name)
            if name in PAIR_TRAINED:
                config = {**(config or {}), "training_pairs": training_pairs(ctx, as_of.year + 1)}
            fitted[name] = fit_scorer(name, graph, settings, config)
            checks.setdefault(fold.name, []).extend(graph.meta.get("leak_checks", []))
        arrays[fold.name] = defaultdict(list)
        for group in groups:
            first = _first_in_group(first_dates, ctx.scope.closure(group))
            before = {drug for drug, day in first.items() if day <= as_of}
            end = fold.test_end or date.max
            future = {drug for drug, day in first.items() if fold.test_start <= day <= end}
            universe = [drug for drug in candidates if drug not in before]
            positive_set = future & set(universe)
            if len(positive_set) < minimum or len(before) < 3:
                skipped.append(
                    {"fold": fold.name, "group": group, "positives": len(positive_set), "train_drugs": len(before)}
                )
                continue
            universe_check = check_universe(universe, first_seen, as_of)
            if not universe_check.passed:
                raise AssertionError(universe_check.detail)
            labels = np.array([drug in positive_set for drug in universe], dtype=bool)
            for name, scorer in fitted.items():
                scores, assessable, _ = scorer.score_arrays(group, universe)
                result = _ranking_metrics(settings, labels, scores, assessable)
                rows.append(
                    {
                        "fold": fold.name,
                        "group": group,
                        "kind": ctx.scope.kind(group),
                        "scorer": name,
                        "candidates": len(universe),
                        "positives": int(labels.sum()),
                        "base_rate": float(labels.mean()),
                        "train_drugs": len(before),
                        **result,
                    }
                )
                arrays[fold.name][name].append((labels, scores))
        for name in scorers:
            summary = _macro(rows, name, fold.name)
            if summary:
                summaries.append(summary)
        for baseline in baselines:
            if baseline in scorers:
                comparisons.extend(
                    _compare(settings, fold.name, scorers, baseline, {key: arrays[fold.name][key] for key in scorers})
                )
        ctx.clear()
    pooled_comparisons: list[dict] = []
    poolable = [fold for fold in folds if fold.pooled]
    if len(poolable) > 1:
        merged = {name: [item for fold in poolable for item in arrays[fold.name].get(name, [])] for name in scorers}
        for baseline in baselines:
            if baseline in scorers:
                pooled_comparisons.extend(_compare(settings, "all_folds", scorers, baseline, merged))
    result = {
        "task": "E1",
        "trial_edge_mode": trial_edge_mode,
        "rows": rows,
        "summaries": summaries,
        "comparisons": comparisons,
        "pooled_comparisons": pooled_comparisons,
        "skipped": skipped,
        "leak_checks": checks,
    }
    if keep_arrays:
        result["_arrays"] = {name: dict(values) for name, values in arrays.items()}
    return result


def _compare(
    settings: Settings,
    fold: str,
    scorers: list[str],
    baseline: str,
    arrays: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> list[dict]:
    """The pooled AP difference of each scorer over one baseline."""
    base_rows = arrays.get(baseline) or []
    if not base_rows:
        return []
    labels = np.concatenate([item for item, _ in base_rows])
    base = np.concatenate([m.percentile_ranks(values) for _, values in base_rows])
    comparisons = []
    for name in scorers:
        rows = arrays.get(name) or []
        if name == baseline or not rows:
            continue
        other = np.concatenate([m.percentile_ranks(values) for _, values in rows])
        comparisons.append(
            {
                "fold": fold,
                "scorer": name,
                "against": baseline,
                "metric": "pooled_ap",
                **m.paired_bootstrap_difference(
                    lambda y, s: m.average_precision(y, s),
                    labels,
                    other,
                    base,
                    settings.eval.metrics.bootstrap_samples,
                    settings.eval.metrics.seed,
                ),
            }
        )
    return comparisons


def run_edge_ablation(ctx: EvalContext, scorers: list[str] | None = None, folds: list[EntryFold] | None = None) -> dict:
    """H2: the same attention scorers across raw, role-filtered and outcome-aware trial edges.

    Every mode ranks the same candidates against the same events, so a difference can only come from the edges.
    """
    scorers = scorers or ["A1"]
    settings = ctx.settings
    chosen = folds if folds is not None else [fold for fold in settings.eval.entry_folds if not fold.sealed]
    results = {}
    arrays = {}
    for mode in ("raw", "role_filtered", "outcome_aware"):
        overrides = {"A1": {"use_weights": mode == "outcome_aware"}}
        results[mode] = run_entry(
            ctx, scorers, folds=chosen, trial_edge_mode=mode, overrides=overrides, keep_arrays=True
        )
        arrays[mode] = results[mode].pop("_arrays")
    table = []
    for mode, result in results.items():
        for summary in result["summaries"]:
            table.append({"trial_edge_mode": mode, **summary})
    comparisons = []
    poolable = [fold.name for fold in chosen if fold.pooled]

    def versus(fold_names: list[str], label: str, scorer: str, better: str, worse: str) -> None:
        first = [item for name in fold_names for item in arrays[better][name].get(scorer, [])]
        second = [item for name in fold_names for item in arrays[worse][name].get(scorer, [])]
        if not first or not second:
            return
        labels = np.concatenate([item for item, _ in first])
        comparisons.append(
            {
                "fold": label,
                "scorer": scorer,
                "mode": better,
                "against": worse,
                **m.paired_bootstrap_difference(
                    lambda y, s: m.average_precision(y, s),
                    labels,
                    np.concatenate([m.percentile_ranks(values) for _, values in first]),
                    np.concatenate([m.percentile_ranks(values) for _, values in second]),
                    settings.eval.metrics.bootstrap_samples,
                    settings.eval.metrics.seed,
                ),
            }
        )

    for scorer in scorers:
        for better, worse in (("role_filtered", "raw"), ("outcome_aware", "raw"), ("outcome_aware", "role_filtered")):
            for fold in chosen:
                versus([fold.name], fold.name, scorer, better, worse)
            if len(poolable) > 1:
                versus(poolable, "all_folds", scorer, better, worse)
    return {"task": "H2", "table": table, "comparisons": comparisons, "details": results}


def run_pilot_replication(ctx: EvalContext) -> dict:
    """Does the harness repeat the pilot when it uses the pilot's definitions?

    The pilot counted any trial mention as an edge and as an event, with no role or purpose filter, and its windows ran
    open-ended into what is now sealed. So this uses raw edges and raw events on the long development window, against
    the pilot's earliest cutoff. It cannot be an exact repeat without opening the sealed window. A gap on role-filtered
    runs reflects the harder question those ask, and this separates that from a fault in the harness.
    """
    settings = ctx.settings
    fold = next(item for item in settings.eval.entry_folds if item.name == "dev_long_2015_2020")
    result = run_entry(ctx, ["A0", "A1"], folds=[fold], trial_edge_mode="raw", event_mode="raw")
    return {
        "task": "PILOT",
        "fold": fold.name,
        "definitions": "raw edges and raw events, as in docs/feasibility/scripts/pilot_backtest.py",
        "summaries": result["summaries"],
        "rows": result["rows"],
        "skipped": result["skipped"],
        "pilot_t2016": {
            "A0": settings.eval.floors.get("entry_popularity_auroc_t2016"),
            "A1": settings.eval.floors.get("entry_cf_auroc_t2016"),
        },
    }


def run_positive_control(ctx: EvalContext, cohort: SuccessCohort | None = None) -> dict:
    """The harness must see through a leak. This scorer keeps clinical evidence, so it should look too good and be flagged."""
    chosen = cohort or next(item for item in ctx.settings.eval.success_cohorts if not item.sealed)
    return run_success(ctx, ["S0", "control_overall_with_clinical"], chosen)


def _labelled_pairs(ctx: EvalContext) -> list[dict]:
    """Every tested pair that has a usable label, with the year of its first qualifying trial.

    Approval needs a regulator or label report. A pair that reached a late stage with no approval record is negative.
    """
    if ctx._labelled is not None:
        return ctx._labelled
    settings = ctx.settings
    labels_path = settings.paths.labels / "global_labels.parquet"
    if not labels_path.exists():
        raise FileNotFoundError(f"missing labels: {labels_path}. Run: gr evidence build")
    label_check = check_labels(settings.eval.regulator_sources, settings)
    if not label_check.passed:
        raise AssertionError(label_check.detail)
    first_dates = load_first_dates(settings)
    earliest: dict[str, int] = {}
    for rows in first_dates.values():
        for entity, day in rows.items():
            earliest[entity] = min(earliest.get(entity, 9999), day.year)
    pairs = []
    query = f"""SELECT pharm_entity, disease_id, approved, late_stage, any_approval_record
                FROM {read_parquet(labels_path)}"""
    for entity, disease, approved, late_stage, any_record in connect().execute(query).fetchall():
        first = first_dates.get(disease, {}).get(entity)
        if first is None:
            continue
        if approved:
            label = 1
        elif late_stage and not any_record:
            label = 0
        else:
            continue
        pairs.append(
            {
                "drug": entity,
                "disease": disease,
                "first_year": first.year,
                "label": label,
                "repurposing": earliest.get(entity, first.year) < first.year,
            }
        )
    ctx._labelled = pairs
    return pairs


def load_success_pairs(ctx: EvalContext, cohort: SuccessCohort) -> list[dict]:
    """Tested pairs whose first trial falls in the cohort. Each caller gets its own copies, which it may annotate."""
    return [
        dict(pair)
        for pair in _labelled_pairs(ctx)
        if cohort.first_trial_from <= pair["first_year"] <= cohort.first_trial_to
    ]


def training_pairs(ctx: EvalContext, before_year: int, exclude_ndd: bool = True) -> list[tuple[str, str, int]]:
    """Pairs for S5 and S6, first tried before a given year, with NDD groups left out so evaluation stays honest.

    The labels themselves come from the current release: whether a pair was ever approved is known only today, and
    FDA and DailyMed reports carry no approval year, so a label cannot be censored at the cutoff. Features and the
    pairs chosen are as-of, and evaluated pairs are never trained on. This must be disclosed with any S5 or S6 result.
    """
    excluded: set[str] = set()
    if exclude_ndd:
        for group in ctx.scope.groups:
            excluded |= set(ctx.scope.closure(group))
    return [
        (pair["drug"], pair["disease"], pair["label"])
        for pair in _labelled_pairs(ctx)
        if pair["first_year"] < before_year and pair["disease"] not in excluded
    ]


def _in_stratum(ctx: EvalContext, disease: str, rule: list[str]) -> bool:
    """Empty means all. '!name' excludes a therapeutic area; any other names are alternatives."""
    if not rule:
        return True
    areas = ctx.scope.therapeutic_area_names(disease)
    excluded = {item[1:] for item in rule if item.startswith("!")}
    included = {item for item in rule if not item.startswith("!")}
    if areas & excluded:
        return False
    return not included or bool(areas & included)


def run_success(
    ctx: EvalContext,
    scorers: list[str],
    cohort: SuccessCohort,
    unseal: bool = False,
    force_rerun: bool = False,
    network_stratum: str = "neuro_psychiatric",
    overrides: dict[str, dict] | None = None,
    repurposing_only: bool = True,
) -> dict:
    """E2 and E3. Each pair is scored as of the year before its first trial, so the score could have been known then.

    Network scorers are slow across thousands of diseases, so they run only on one stratum.
    """
    settings = ctx.settings
    Seal(settings).open_window(cohort.name, cohort.sealed, unseal, "E2", force_rerun)
    pairs = load_success_pairs(ctx, cohort)
    if repurposing_only:
        pairs = [pair for pair in pairs if pair["repurposing"]]
    strata = settings.eval.metrics.success_strata
    network_rule = strata.get(network_stratum, [])
    # A proximity null of 100 draws per disease and year would take days. 30 is enough to rank within a disease.
    overrides = {"S2": {"null_samples": 30}, **(overrides or {})}
    not_run: dict[str, str] = {}
    audit: dict[str, str] = {}
    cohort_fitted = {}
    start = date(cohort.first_trial_from - 1, 12, 31)
    for name in scorers:
        if name not in COHORT_SCORERS:
            continue
        config = dict(overrides.get(name) or {})
        if name in PAIR_TRAINED:
            config["training_pairs"] = training_pairs(ctx, cohort.first_trial_from)
            if not config["training_pairs"]:
                not_run[name] = f"no labelled pairs were first tried before {cohort.first_trial_from}"
                continue
        try:
            cohort_fitted[name] = fit_scorer(name, ctx.graph(start, AXIS_OF[name]), settings, config)
        except ValueError as error:
            # Before the first cohort there may be too few labelled pairs. The report says so; nothing is imputed.
            not_run[name] = str(error)
    yearly = [name for name in scorers if name not in COHORT_SCORERS]
    by_year: dict[int, list[int]] = defaultdict(list)
    for position, pair in enumerate(pairs):
        by_year[pair["first_year"]].append(position)
    checks = []
    warnings = set()
    for pair in pairs:
        pair["scores"] = {}
        pair["assessable"] = {}
    for year in sorted(by_year):
        as_of = date(year - 1, 12, 31)
        fitted = dict(cohort_fitted)
        for name in yearly:
            axis = AXIS_OF[name]
            graph = ctx.graph(as_of, axis)
            fitted[name] = fit_scorer(name, graph, settings, overrides.get(name))
            checks.extend(graph.meta.get("leak_checks", []))
            flagged = check_scorer(fitted[name], settings)
            if not flagged.passed:
                audit[name] = flagged.detail
        by_disease: dict[str, list[int]] = defaultdict(list)
        for position in by_year[year]:
            by_disease[pairs[position]["disease"]].append(position)
        for disease, positions in by_disease.items():
            drugs = [pairs[position]["drug"] for position in positions]
            for name, scorer in fitted.items():
                if name in NETWORK_SCORERS and not _in_stratum(ctx, disease, network_rule):
                    continue
                scores, assessable, extras = scorer.score_arrays(disease, drugs)
                for position, value, is_assessable in zip(positions, scores, assessable, strict=True):
                    pairs[position]["scores"][name] = float(value) if np.isfinite(value) else None
                    pairs[position]["assessable"][name] = bool(is_assessable)
                if name == "S1":
                    for position, status in zip(positions, extras.get("direction", []), strict=True):
                        pairs[position]["direction"] = status
        ctx.clear()
    for entry in checks:
        if entry["severity"] == "warn":
            warnings.add(entry["detail"])

    def collect(rows: list[dict], name: str) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
        kept = [row for row in rows if name in row["scores"]]
        labels = np.array([row["label"] == 1 for row in kept], dtype=bool)
        scores = np.array([np.nan if row["scores"][name] is None else row["scores"][name] for row in kept])
        return labels, scores, [row["disease"] for row in kept], [row["first_year"] for row in kept]

    results: dict[str, dict] = {}
    for stratum, rule in strata.items():
        chosen = [pair for pair in pairs if _in_stratum(ctx, pair["disease"], rule)]
        # Support metrics count only drugs with a known target; others are not assessable, not low support.
        assessed = [pair for pair in chosen if pair["assessable"].get("S0", True)]
        stratum_result: dict[str, dict] = {"pairs": len(chosen), "pairs_with_target": len(assessed)}
        for name in scorers:
            labels, scores, diseases, years = collect(assessed if AXIS_OF[name] == "support" else chosen, name)
            if len(labels) == 0 or labels.sum() == 0:
                continue
            entry: dict = {
                "n": len(labels),
                "approved": int(labels.sum()),
                "auroc": m.auroc(labels, scores),
                "within_disease": m.within_group_auroc(labels, scores, diseases)["mean"],
                "within_disease_n": m.within_group_auroc(labels, scores, diseases)["n_groups"],
                # Raw attention scores rise with calendar time, so compare within start year.
                "auroc_within_year": m.auroc(labels, m.within_group_percentile(scores, years)),
            }
            if name in ("S0", "S1", "control_overall_with_clinical"):
                entry["rr_direct"] = m.risk_ratio(np.nan_to_num(scores) > 0, labels)
            stratum_result[name] = entry
        if "S0" in scorers and "S1" in scorers:
            stratum_result["direction_test"] = _direction_test(assessed)
        if "S0" in scorers:
            without_direct = [pair for pair in assessed if not (pair["scores"].get("S0") or 0) > 0]
            coverage: dict[str, dict] = {"pairs": len(without_direct)}
            for name in scorers:
                if name not in NETWORK_SCORERS:
                    continue
                labels, scores, diseases, _ = collect(without_direct, name)
                if len(labels) == 0 or labels.sum() == 0:
                    continue
                coverage[name] = {
                    "n": len(labels),
                    "approved": int(labels.sum()),
                    "top_decile": m.top_fraction_rr(labels, scores, 0.1),
                    "auroc": m.auroc(labels, scores),
                    "within_disease": m.within_group_auroc(labels, scores, diseases)["mean"],
                }
            stratum_result["coverage_without_direct"] = coverage
            for name in scorers:
                if name not in NETWORK_SCORERS:
                    continue
                both = [pair for pair in assessed if name in pair["scores"] and "S0" in pair["scores"]]
                if not both:
                    continue
                labels = np.array([pair["label"] == 1 for pair in both], dtype=bool)
                network = np.array([np.nan if pair["scores"][name] is None else pair["scores"][name] for pair in both])
                direct = np.array([pair["scores"]["S0"] or 0.0 for pair in both])
                diseases = [pair["disease"] for pair in both]
                stratum_result.setdefault("gain_over_direct", {})[name] = _within_disease_gain(
                    labels, network, direct, diseases, settings
                )
        results[stratum] = stratum_result
    return {
        "task": "E2_E3",
        "cohort": cohort.name,
        "sealed": cohort.sealed,
        "repurposing_only": repurposing_only,
        "n_pairs": len(pairs),
        "strata": results,
        "warnings": sorted(warnings),
        "audit_flags": audit,
        "scorers_not_run": not_run,
        "training_label_disclosure": (
            training_pairs.__doc__.split("\n\n", 1)[1].strip() if set(scorers) & PAIR_TRAINED else None
        ),
        "pairs": [
            {key: pair[key] for key in ("drug", "disease", "first_year", "label", "repurposing", "scores")}
            for pair in pairs
        ],
    }


def _direction_test(pairs: list[dict]) -> dict:
    """H5: among pairs with direct support, how often is a concordant pair approved, compared with a discordant one?

    The direction table is current, not as-of, so this describes the association and does not test prediction.
    """
    direct = [pair for pair in pairs if (pair["scores"].get("S0") or 0) > 0]
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"pairs": 0, "approved": 0})
    for pair in direct:
        status = pair.get("direction") or "unknown"
        counts[status]["pairs"] += 1
        counts[status]["approved"] += int(pair["label"] == 1)
    chosen = [pair for pair in direct if pair.get("direction") in ("concordant", "discordant")]
    result: dict = {
        "direct_pairs": len(direct),
        "by_direction": {key: dict(value) for key, value in sorted(counts.items())},
    }
    if chosen:
        result["concordant_vs_discordant"] = m.risk_ratio(
            np.array([pair["direction"] == "concordant" for pair in chosen]),
            np.array([pair["label"] == 1 for pair in chosen]),
        )
    return result


def _within_disease_gain(labels, network, direct, diseases, settings: Settings) -> dict:
    """The within-disease AUROC gain of a network score over direct support, with a CI from resampling diseases."""
    unique = sorted(set(diseases))
    positions = {disease: [i for i, d in enumerate(diseases) if d == disease] for disease in unique}
    per_disease = []
    for disease in unique:
        chosen = np.array(positions[disease])
        if 0 < labels[chosen].sum() < len(chosen):
            per_disease.append(m.auroc(labels[chosen], network[chosen]) - m.auroc(labels[chosen], direct[chosen]))
    if not per_disease:
        return {"gain": None, "low": None, "high": None, "n_diseases": 0}
    values = np.array(per_disease)
    low, high = m.bootstrap_ci(
        lambda pick: float(values[pick].mean()),
        len(values),
        settings.eval.metrics.bootstrap_samples,
        settings.eval.metrics.seed,
    )
    return {"gain": float(values.mean()), "low": low, "high": high, "n_diseases": len(values)}


def load_truth(ctx: EvalContext, include_seed: bool = False) -> list[dict]:
    path = ctx.settings.paths.labels / "ndd_truth.parquet"
    if not path.exists():
        return []
    query = f"""SELECT "group", pharm_entity, drug_name, tier, symptom_domain, status, date_first_known
                FROM {read_parquet(path)}"""
    rows = []
    for group, entity, name, tier, domain, status, known in connect().execute(query).fetchall():
        if status == ADJUDICATED or include_seed:
            rows.append(
                {
                    "group": group,
                    "drug": entity,
                    "name": name,
                    "tier": tier,
                    "domain": domain,
                    "status": status,
                    "known": known,
                }
            )
    return rows


def run_truth(ctx: EvalContext, scorers: list[str], include_seed: bool = False) -> dict:
    """E4 and E5. Each group's truth pairs are hidden from the trial graph, then ranked among all visible drugs.

    Counts are small, so these results are descriptive. Biology here is current, so they say nothing about prediction
    in time; the temporal folds test that.
    """
    settings = ctx.settings
    truth = load_truth(ctx, include_seed)
    if not truth:
        return {
            "task": "E4_E5",
            "seed_truth_included": include_seed,
            "rows": [],
            "groups": [],
            "note": "no truth rows selected",
        }
    latest = connect().execute(f"SELECT max(first_posted) FROM {_evidence(settings)}").fetchone()[0]
    first_dates = load_first_dates(settings)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in truth:
        by_group[row["group"]].append(row)
    rows: list[dict] = []
    summaries: list[dict] = []
    for group, entries in sorted(by_group.items()):
        pairs = frozenset((entry["drug"], group) for entry in entries)
        attention = ctx.graph(latest, "attention", Holdout(pairs=pairs))
        support = ctx.graph(latest, "support")
        hidden = {entry["drug"] for entry in entries}
        tested = set(_first_in_group(first_dates, ctx.scope.closure(group))) - hidden
        universe = sorted((set(attention.nodes["drug"]) | hidden) - tested)
        for name in scorers:
            graph = attention if AXIS_OF[name] == "attention" else support
            config = {"training_pairs": training_pairs(ctx, latest.year + 1)} if name in PAIR_TRAINED else None
            scorer = fit_scorer(name, graph, settings, config)
            scores, assessable, _ = scorer.score_arrays(group, universe)
            percentile = m.percentile_ranks(scores)
            position = {drug: i for i, drug in enumerate(universe)}
            group_rows = []
            for entry in entries:
                i = position[entry["drug"]]
                group_rows.append(
                    {
                        "group": group,
                        "scorer": name,
                        "drug": entry["drug"],
                        "name": entry["name"],
                        "tier": entry["tier"],
                        "domain": entry["domain"],
                        "status": entry["status"],
                        "percentile": float(percentile[i]),
                        "assessable": bool(assessable[i]),
                        "candidates": len(universe),
                    }
                )
            rows.extend(group_rows)
            good = np.array([r["percentile"] for r in group_rows if r["tier"] in ("T1", "T2")])
            bad = np.array([r["percentile"] for r in group_rows if r["tier"] == "N1"])
            summaries.append(
                {
                    "group": group,
                    "scorer": name,
                    "successes": len(good),
                    "failures": len(bad),
                    "mean_percentile_successes": float(good.mean()) if len(good) else None,
                    "mean_percentile_failures": float(bad.mean()) if len(bad) else None,
                    "permutation_p": m.permutation_p_mean_percentile(good, len(universe)) if len(good) else None,
                    "mann_whitney_p": m.mann_whitney_p(good, bad),
                }
            )
        ctx.clear()
    adjusted = m.benjamini_hochberg([s["permutation_p"] for s in summaries if s["permutation_p"] is not None])
    iterator = iter(adjusted)
    for summary in summaries:
        if summary["permutation_p"] is not None:
            summary["permutation_p_bh"] = next(iterator)
    return {"task": "E4_E5", "seed_truth_included": include_seed, "rows": rows, "groups": summaries}


def run_text_ablation(ctx: EvalContext, scorers: list[str] | None = None, folds: list[EntryFold] | None = None) -> dict:
    """WP3.6: does trial text add to attention? Text stays only if a combined scorer beats A1 on development windows.

    The rule is fixed here so it cannot drift: the pooled AP difference over A1, across all folds, must have a lower
    confidence bound above zero. Sealed windows are not part of this decision.
    """
    from repositioner.trials.text import text_paths

    chosen = scorers or ["A0", "A1", "A4", "A4S", "A5"]
    if scorers is None and text_paths(ctx.settings)["embeddings"].exists():
        chosen = [*chosen, "A4E", "A5E"]
    development = folds or [fold for fold in ctx.settings.eval.entry_folds if not fold.sealed]
    if any(fold.sealed for fold in development):
        raise ValueError("text ablation decides a model choice, so it must not touch a sealed window")
    result = run_entry(ctx, chosen, folds=development, baselines=("A0", "A1"))
    combined = [
        row
        for row in result["pooled_comparisons"]
        if row["against"] == "A1" and row["scorer"] in ("A5", "A5E") and row.get("low") is not None
    ]
    passing = [row for row in combined if row["low"] > 0]
    best = max(passing, key=lambda row: row["difference"]) if passing else None
    return {
        **result,
        "task": "TXT",
        "decision": {
            "keep_text": best is not None,
            "scorer": best["scorer"] if best else None,
            "rule": "pooled AP difference over A1 across development folds has a lower bound above zero",
            "evidence": combined,
        },
        "disclosure": TEXT_DISCLOSURE,
    }


def _drug_classes(ctx: EvalContext) -> dict[str, set[str]]:
    """ATC level 2 class to pharm entities. Empty if ChEMBL's ATC table has not been staged."""
    settings = ctx.settings
    path = settings.paths.staged("chembl", settings.current_version("chembl")) / "atc_classes.parquet"
    entities = settings.paths.biology / "drug_entities.parquet"
    if not path.exists() or not entities.exists():
        return {}
    con = connect()
    identity: dict[str, str] = {}
    for entity, parents, drugs in con.execute(
        f"SELECT pharm_entity, parent_ids, drug_ids FROM {read_parquet(entities)}"
    ).fetchall():
        for chembl_id in [*(parents or []), *(drugs or [])]:
            identity[chembl_id] = entity
    classes: dict[str, set[str]] = defaultdict(set)
    for chembl_id, level2 in con.execute(f"SELECT parent_chembl_id, level2 FROM {read_parquet(path)}").fetchall():
        entity = identity.get(chembl_id)
        if entity and level2:
            classes[level2].add(entity)
    return classes


def _entry_events(ctx: EvalContext, fold: EntryFold, group: str, attention: GraphBundle, first_dates) -> tuple:
    """The E1 candidates and positives for one group and fold, with drugs already tried in the group."""
    first = _first_in_group(first_dates, ctx.scope.closure(group))
    before = {drug for drug, day in first.items() if day <= fold.train_through}
    end = fold.test_end or date.max
    future = {drug for drug, day in first.items() if fold.test_start <= day <= end}
    universe = [drug for drug in attention.nodes["drug"] if drug not in before]
    return universe, future & set(universe), before


def run_novel_mechanisms(ctx: EvalContext, scorers: list[str], folds: list[EntryFold], groups: list[str]) -> dict:
    """Does a scorer only rediscover mechanisms a disease has already tried?

    A positive counts as novel if none of its targets is a target of a drug tried in the group by the cutoff. Other
    positives leave the universe, so the score shows ranking of new mechanisms against all non-positive drugs.
    """
    settings = ctx.settings
    first_dates = load_first_dates(settings)
    rows = []
    for fold in folds:
        attention = ctx.graph(fold.train_through, "attention")
        support = ctx.graph(fold.train_through, "support")
        tier = support.relations["drug_gene_tier"].tocsr()
        support_index = support.index("drug")
        targets_of = {drug: set(tier[position].indices.tolist()) for drug, position in support_index.items()}
        fitted = {
            name: fit_scorer(name, attention if AXIS_OF[name] == "attention" else support, settings) for name in scorers
        }
        for group in groups:
            universe, positives, before = _entry_events(ctx, fold, group, attention, first_dates)
            tried: set[int] = set()
            for drug in before:
                tried |= targets_of.get(drug, set())
            novel = {drug for drug in positives if targets_of.get(drug) and not (targets_of[drug] & tried)}
            if len(novel) < 2:
                continue
            kept = [drug for drug in universe if drug not in positives or drug in novel]
            labels = np.array([drug in novel for drug in kept], dtype=bool)
            for name, scorer in fitted.items():
                scores, _, _ = scorer.score_arrays(group, kept)
                rows.append(
                    {
                        "fold": fold.name,
                        "group": group,
                        "scorer": name,
                        "novel_positives": len(novel),
                        "all_positives": len(positives),
                        "candidates": len(kept),
                        "ap": m.average_precision(labels, scores, settings.eval.metrics.seed),
                        "base_rate": float(labels.mean()),
                        "auroc": m.auroc(labels, scores),
                    }
                )
        ctx.clear()
    return {"rows": rows, "scorers": scorers}


def run_class_holdouts(
    ctx: EvalContext, scorers: list[str], fold: EntryFold, groups: list[str], top_classes: int = 3
) -> dict:
    """Is a result carried by one drug class? Each large class in turn leaves the candidates and the trial graph.

    A big drop for a class means the score mostly recovers that class. Support graphs have no trial edges, so for
    support scorers only the candidates change.
    """
    settings = ctx.settings
    classes = _drug_classes(ctx)
    if not classes:
        return {"status": "skipped", "reason": "ChEMBL ATC classes are not staged", "rows": []}
    first_dates = load_first_dates(settings)
    attention = ctx.graph(fold.train_through, "attention")
    support = ctx.graph(fold.train_through, "support")
    events = {group: _entry_events(ctx, fold, group, attention, first_dates) for group in groups}
    counts: dict[str, int] = defaultdict(int)
    for _, positives, _ in events.values():
        for code, members in classes.items():
            counts[code] += len(positives & members)
    chosen = [code for code, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if n > 0][:top_classes]
    baseline_fit = {
        name: fit_scorer(name, attention if AXIS_OF[name] == "attention" else support, settings) for name in scorers
    }
    rows = []
    for code in chosen:
        members = frozenset(classes[code])
        hidden = ctx.graph(fold.train_through, "attention", Holdout(drugs=members))
        held_fit = {
            name: fit_scorer(name, hidden if AXIS_OF[name] == "attention" else support, settings) for name in scorers
        }
        for group, (universe, positives, _) in events.items():
            kept = [drug for drug in universe if drug not in members]
            labels = np.array([drug in positives for drug in kept], dtype=bool)
            if labels.sum() < 2:
                continue
            all_labels = np.array([drug in positives for drug in universe], dtype=bool)
            for name in scorers:
                full, _, _ = baseline_fit[name].score_arrays(group, universe)
                without, _, _ = held_fit[name].score_arrays(group, kept)
                rows.append(
                    {
                        "fold": fold.name,
                        "group": group,
                        "scorer": name,
                        "atc_level2": code,
                        "positives_in_class": len(positives & members),
                        "positives_left": int(labels.sum()),
                        "ap_all": m.average_precision(all_labels, full, settings.eval.metrics.seed),
                        "ap_without_class": m.average_precision(labels, without, settings.eval.metrics.seed),
                        "base_rate_all": float(all_labels.mean()),
                        "base_rate_without_class": float(labels.mean()),
                    }
                )
    ctx.clear()
    return {"status": "run", "classes": chosen, "rows": rows}


def _kind_strata(entry: dict) -> list[dict]:
    """Mean results per kind of group. Monogenic and polygenic groups are never pooled into one number."""
    buckets: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in entry.get("rows", []):
        buckets[(row["fold"], row["scorer"], row.get("kind") or "unknown")].append(row)
    summary = []
    for (fold, scorer, kind), rows in sorted(buckets.items()):
        finite = [row["ap"] for row in rows if row["ap"] is not None and np.isfinite(row["ap"])]
        ratios = [row["ap"] / row["base_rate"] for row in rows if row["base_rate"] and np.isfinite(row["ap"])]
        summary.append(
            {
                "fold": fold,
                "scorer": scorer,
                "kind": kind,
                "groups": len(rows),
                "positives": sum(row["positives"] for row in rows),
                "macro_ap": float(np.mean(finite)) if finite else None,
                "macro_ap_over_base_rate": float(np.mean(ratios)) if ratios else None,
            }
        )
    return summary


def _direct_drugs(ctx: EvalContext, graph: GraphBundle, group: str) -> set[str]:
    scorer = fit_scorer("S0", graph, ctx.settings)
    vector = scorer.vector(group)
    names = graph.nodes["drug"]
    return {names[i] for i in np.flatnonzero((vector.scores > 0) & vector.assessable)}


def run_frozen_lists(ctx: EvalContext, folds: list[EntryFold]) -> dict:
    """Compare the default seeds with published gene lists frozen at their publication date.

    A list counts in a fold only if published by the cutoff. Otherwise this reports candidate overlap on current
    knowledge, which shows how far the curated seeds and the published lists disagree without implying any prediction.
    """
    from repositioner.ingest.sensitivity import load_gene_sets

    settings = ctx.settings
    sets = load_gene_sets(settings)
    if not sets:
        return {"status": "skipped", "reason": "no frozen gene lists are configured", "rows": []}
    ledger = settings.paths.ledger / "gene_associated_with_disease.parquet"
    present = {row[0] for row in connect().execute(f"SELECT DISTINCT source FROM {read_parquet(ledger)}").fetchall()}
    latest = connect().execute(f"SELECT max(first_posted) FROM {_evidence(settings)}").fetchone()[0]
    rows, fold_rows, missing = [], [], []
    for item in sets:
        source = item["source"]
        if source not in present:
            missing.append(source)
            continue
        current = ctx.graph(latest, "support", mode="release")
        frozen = ctx.graph(latest, "support", mode="release", seed_sources=(source,))
        default_drugs = _direct_drugs(ctx, current, item["group"])
        frozen_drugs = _direct_drugs(ctx, frozen, item["group"])
        union = default_drugs | frozen_drugs
        rows.append(
            {
                "list": item["name"],
                "group": item["group"],
                "published": item["published"].isoformat(),
                "genes": item["n_genes"],
                "direct_drugs_default_seeds": len(default_drugs),
                "direct_drugs_frozen_list": len(frozen_drugs),
                "direct_drugs_both": len(default_drugs & frozen_drugs),
                "jaccard": len(default_drugs & frozen_drugs) / len(union) if union else None,
            }
        )
        for fold in folds:
            if item["published"] > fold.train_through:
                fold_rows.append({"list": item["name"], "fold": fold.name, "status": "published after this cutoff"})
                continue
            result = run_entry(ctx, ["S0"], folds=[fold], groups=[item["group"]])
            default_ap = next((row["ap"] for row in result["rows"]), None)
            graph = ctx.graph(fold.train_through, "support", seed_sources=(source,))
            attention = ctx.graph(fold.train_through, "attention")
            universe, positives, _ = _entry_events(ctx, fold, item["group"], attention, load_first_dates(settings))
            scores, _, _ = fit_scorer("S0", graph, settings).score_arrays(item["group"], universe)
            labels = np.array([drug in positives for drug in universe], dtype=bool)
            fold_rows.append(
                {
                    "list": item["name"],
                    "fold": fold.name,
                    "status": "run",
                    "ap_default_seeds": default_ap,
                    "ap_frozen_list": m.average_precision(labels, scores, settings.eval.metrics.seed),
                    "positives": int(labels.sum()),
                }
            )
        ctx.clear()
    return {"status": "run", "rows": rows, "folds": fold_rows, "lists_not_in_ledger": missing}


def run_robustness(
    ctx: EvalContext,
    cohort: SuccessCohort | None = None,
    folds: list[EntryFold] | None = None,
    groups: list[str] | None = None,
) -> dict:
    """WP4.2 on development windows. Each part either runs or says why it did not; nothing is silently left out."""
    settings = ctx.settings
    development = folds or [fold for fold in settings.eval.entry_folds if not fold.sealed]
    if any(fold.sealed for fold in development):
        raise ValueError("robustness on a sealed window belongs after the freeze, and needs its own decision")
    chosen_groups = groups or ctx.scope.tier("A")
    cohort = cohort or next(item for item in settings.eval.success_cohorts if not item.sealed)
    if cohort.sealed:
        raise ValueError("robustness on a sealed cohort belongs after the freeze")
    result: dict = {"task": "robustness", "cohort": cohort.name, "folds": [fold.name for fold in development]}

    swap = {}
    for network in sorted({settings.graph.networks.default, "curated"}):
        success = run_success(ctx, ["S0", "S3"], cohort, overrides={"S3": {"network": network}})
        stratum = success["strata"].get("neuro_psychiatric", {})
        swap[network] = {
            "coverage_without_direct": stratum.get("coverage_without_direct"),
            "gain_over_direct": stratum.get("gain_over_direct"),
            "warnings": success["warnings"],
        }
    result["network_swap"] = swap

    result["frozen_lists"] = run_frozen_lists(ctx, development)

    entry = run_entry(ctx, ["A1", "S0", "S3"], folds=development, groups=chosen_groups)
    result["strata_by_kind"] = _kind_strata(entry)
    result["novel_mechanisms"] = run_novel_mechanisms(ctx, ["A0", "A1", "S0", "S3"], development, chosen_groups)
    result["drug_class_holdouts"] = run_class_holdouts(ctx, ["A1", "S0", "S3"], development[-1], chosen_groups)
    result["academic_profile"] = _academic_sensitivity(settings, cohort)
    return result


def _academic_sensitivity(settings: Settings, cohort: SuccessCohort) -> dict:
    """Re-run E2 under the academic licence profile, but only if an academic source has actually been supplied.

    Without one the profile's seeds equal the default seeds, so running it would only repeat the primary result.
    """
    staged = settings.paths.biology / "gene_disease_sensitivity.parquet"
    academic = settings.graph.association.academic_seed_sources
    sources: list[str] = []
    if staged.exists():
        sources = [
            row[0]
            for row in connect()
            .execute(f"SELECT DISTINCT source FROM {read_parquet(staged)} WHERE source IN {sql_list(academic)}")
            .fetchall()
        ]
    if not sources:
        return {
            "status": "skipped",
            "reason": "no academic source has been staged. SFARI's terms are unconfirmed and DISGENET needs an account",
            "needs": academic,
        }
    context = EvalContext.create(settings, "academic")
    success = run_success(context, ["S0", "S3"], cohort)
    stratum = success["strata"].get("neuro_psychiatric", {})
    return {
        "status": "run",
        "sources": sources,
        "direct": stratum.get("S0"),
        "coverage_without_direct": stratum.get("coverage_without_direct"),
        "gain_over_direct": stratum.get("gain_over_direct"),
    }


def run_selftests(ctx: EvalContext, fold: EntryFold | None = None) -> dict:
    """The harness tests itself. A planted leak must be caught, and shuffled labels must look like noise."""
    from copy import deepcopy

    import scipy.sparse as sp

    from repositioner.graph.bundle import ProvenanceEntry
    from repositioner.graph.ledger import TRIAL_DERIVED

    settings = ctx.settings
    fold = fold or next(item for item in settings.eval.entry_folds if not item.sealed)
    as_of = fold.train_through
    results: list[dict] = []

    group = next(iter(ctx.scope.tier("A")), None) or next(iter(ctx.scope.groups))
    hidden = next(iter(sorted(ctx.scope.closure(group))))
    graph = ctx.graph(as_of, "attention", Holdout(groups=frozenset({group})))
    tampered = deepcopy(graph)
    tampered.nodes["disease"] = [*tampered.nodes["disease"], hidden]
    tampered._index = {}
    matrix = tampered.relations["drug_disease"]
    extended = sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], 1))]).tocsr()
    tampered.relations["drug_disease"] = extended
    failed = [result.check for result in check_graph(tampered, settings, ctx.scope) if not result.passed]
    results.append({"test": "planted_disease_leak", "passed": "L2" in failed, "detail": failed})

    support = ctx.graph(as_of, "support")
    planted = deepcopy(support)
    planted.provenance.append(
        ProvenanceEntry(
            relation="gene_disease",
            source=settings.graph.association.trial_derived_sources[0],
            source_version="planted",
            leakage_class=TRIAL_DERIVED,
            licence_tag="opentargets",
            n_edges=1,
            max_valid_from=None,
        )
    )
    failed = [result.check for result in check_graph(planted, settings, ctx.scope) if not result.passed]
    results.append({"test": "planted_clinical_evidence", "passed": "L3" in failed, "detail": failed})

    from datetime import timedelta

    future = deepcopy(support)
    future.provenance.append(
        ProvenanceEntry(
            relation="gene_disease",
            source=settings.graph.association.seed_sources[0],
            source_version="planted",
            leakage_class="independent",
            licence_tag="opentargets",
            n_edges=1,
            max_valid_from=(as_of + timedelta(days=366)).isoformat(),
        )
    )
    failed = [result.check for result in check_graph(future, settings, ctx.scope) if not result.passed]
    results.append({"test": "planted_future_biology", "passed": "L5" in failed, "detail": failed})

    tolerance = settings.eval.gates.get("g2", {}).get("shuffled_auroc_tolerance", 0.02)
    attention = ctx.graph(as_of, "attention")
    scorer = fit_scorer("A1", attention, settings)
    first_dates = load_first_dates(settings)
    rng = np.random.default_rng(settings.eval.metrics.seed)
    values = []
    for candidate in ctx.scope.tier("A"):
        first = _first_in_group(first_dates, ctx.scope.closure(candidate))
        before = {drug for drug, day in first.items() if day <= as_of}
        end = fold.test_end or date.max
        future_drugs = {drug for drug, day in first.items() if fold.test_start <= day <= end}
        universe = [drug for drug in attention.nodes["drug"] if drug not in before]
        labels = np.array([drug in future_drugs for drug in universe], dtype=bool)
        if labels.sum() == 0 or (~labels).sum() == 0:
            continue
        scores, _, _ = scorer.score_arrays(candidate, universe)
        for _ in range(200):
            values.append(m.auroc(rng.permutation(labels), scores))
    if values:
        mean = float(np.mean(values))
        results.append(
            {
                "test": "shuffled_labels_auroc",
                "passed": abs(mean - 0.5) <= tolerance,
                "detail": mean,
                "draws": len(values),
            }
        )
    else:
        results.append({"test": "shuffled_labels_auroc", "passed": False, "detail": "no group had positives"})
    ctx.clear()
    return {"task": "selftest", "fold": fold.name, "results": results, "passed": all(r["passed"] for r in results)}
