"""Leak tests L1 to L10. They run on every graph build and every evaluation.

| ID  | Leak                                 | Measured example in the feasibility probe            |
| L1  | Held-out pair's trial edge remains   | 55% of approved pairs have a same-disease trial edge |
| L2  | Sibling disease IDs remain           | Bumetanide sits under three ASD IDs                  |
| L3  | Trial evidence recycled as biology   | Risperidone for ASD: rank 1 becomes 122              |
| L4  | Literature channels                  | STRING text mining, Europe PMC                       |
| L5  | Future biology                       | Curated ASD genes: 25 in 2016, 199 in 2026           |
| L6  | Labels from the trial corpus         | Oxytocin for ASD marked approved                     |
| L7  | Same drug under another identity     | Methylphenidate and dexmethylphenidate               |
| L8  | Later outcomes in features           | Status overwritten by the registry                   |
| L9  | Future candidates                    | Drug first seen after the cutoff                     |
| L10 | Tuning on sealed windows             | Enforced by evaluate.sealed                          |
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

from repositioner.config import Settings
from repositioner.graph.bundle import GraphBundle
from repositioner.graph.ledger import INDEPENDENT, STRUCTURE, TRIAL_DERIVED
from repositioner.resolve.scope import Scope


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class CheckResult:
    check: str
    passed: bool
    severity: str
    detail: str


def _ok(check: str, detail: str = "") -> CheckResult:
    return CheckResult(check, True, "info", detail)


def _fail(check: str, detail: str) -> CheckResult:
    return CheckResult(check, False, "fail", detail)


def _warn(check: str, detail: str) -> CheckResult:
    return CheckResult(check, True, "warn", detail)


def check_graph(bundle: GraphBundle, settings: Settings, scope: Scope) -> list[CheckResult]:
    """Run the checks that apply to a single graph."""
    results: list[CheckResult] = []
    cfg = settings.graph
    as_of = bundle.as_of.isoformat()

    if bundle.axis == "attention":
        from repositioner.graph.materialize import resolve_holdout

        hidden_diseases, hidden_drugs, hidden_pairs = resolve_holdout(bundle.holdout, scope, settings)
        drug_index = bundle.index("drug")
        disease_index = bundle.index("disease")
        matrix = bundle.relations["drug_disease"].tocsr()

        leaked_pairs = [
            (drug, disease)
            for drug, disease in hidden_pairs
            if drug in drug_index and disease in disease_index and matrix[drug_index[drug], disease_index[disease]] != 0
        ]
        results.append(
            _fail("L1", f"held-out pairs still have trial edges: {leaked_pairs[:5]}") if leaked_pairs else _ok("L1")
        )
        leaked_diseases = sorted(hidden_diseases & set(disease_index))
        results.append(
            _fail("L2", f"held-out disease IDs are still in the graph: {leaked_diseases[:5]}")
            if leaked_diseases
            else _ok("L2")
        )
        leaked_drugs = sorted(hidden_drugs & set(drug_index))
        results.append(
            _fail("L7", f"held-out drugs are still in the graph: {leaked_drugs[:5]}") if leaked_drugs else _ok("L7")
        )
        max_outcome = bundle.meta.get("max_outcome_date")
        results.append(
            _fail("L8", f"outcome dated {max_outcome} used in a graph as of {as_of}")
            if max_outcome and max_outcome > as_of
            else _ok("L8")
        )
        late = [
            entry
            for entry in bundle.provenance
            if entry.max_valid_from and entry.max_valid_from > as_of and bundle.mode == "fold"
        ]
        results.append(_fail("L5", f"trial evidence newer than {as_of}: {late[0]}") if late else _ok("L5"))
    else:
        bad_classes = [e for e in bundle.provenance if e.leakage_class not in (INDEPENDENT, STRUCTURE)]
        recycled = [e for e in bundle.provenance if e.source in cfg.association.trial_derived_sources]
        trial_relations = [name for name in bundle.relations if name.startswith("drug_disease")]
        if bad_classes or recycled or trial_relations:
            results.append(
                _fail("L3", f"trial evidence in a support graph: {bad_classes[:2]} {recycled[:2]} {trial_relations}")
            )
        else:
            results.append(_ok("L3"))

        literature = [e for e in bundle.provenance if e.source in cfg.association.literature_sources]
        channels = set(cfg.networks.string_channels) & set(cfg.networks.disallowed_channels)
        if literature or channels:
            results.append(_fail("L4", f"literature evidence in the graph: {literature[:2]} {sorted(channels)}"))
        else:
            results.append(_ok("L4"))

        if bundle.mode == "fold":
            future = [e for e in bundle.provenance if e.max_valid_from and e.max_valid_from > as_of]
            undated = [e for e in bundle.provenance if e.n_undated]
            fallback = [e for e in bundle.provenance if e.version_fallback]
            not_permitted = [e for e in fallback if e.source not in _fallback_sources(settings)]
            if future or undated or not_permitted:
                results.append(
                    _fail("L5", f"future or undated biology: {future[:2]} {undated[:2]} {not_permitted[:2]}")
                )
            elif fallback:
                names = sorted({f"{e.relation}:{e.source} {e.source_version}" for e in fallback})
                results.append(_warn("L5", f"newer versions used because none predates {as_of}: {names}"))
            else:
                results.append(_ok("L5"))
    return results


def _fallback_sources(settings: Settings) -> set[str]:
    """Evidence families whose licence tag allows an as-of version fallback."""
    allowed = set(settings.graph.as_of.version_fallback_allowed)
    families = {
        "chembl_mechanism": {"opentargets", "opentargets_mechanism"},
        "drugcentral": {"drugcentral"},
        "chembl_activity": {"chembl"},
        "string": {"string"},
        "intact": {"opentargets"},
        "reactome": {"opentargets"},
        "signor": {"opentargets"},
    }
    return {family for family, licences in families.items() if licences & allowed}


def assert_graph_clean(bundle: GraphBundle, settings: Settings, scope: Scope) -> None:
    """Raise on any failed check. Warnings are kept on the graph, so reports can disclose them."""
    results = check_graph(bundle, settings, scope)
    bundle.meta["leak_checks"] = [vars(result) for result in results]
    failed = [result for result in results if not result.passed]
    if failed:
        raise LeakageError("; ".join(f"{r.check}: {r.detail}" for r in failed))


def check_scorer(scorer, settings: Settings) -> CheckResult:
    """L3 for a scorer that reads evidence directly, not through a graph. The positive control must trip this."""
    recycled = sorted(
        set(getattr(scorer, "evidence_sources", ())) & set(settings.graph.association.trial_derived_sources)
    )
    return _fail("L3", f"{scorer.name} reads trial-derived evidence: {recycled}") if recycled else _ok("L3")


def check_labels(sources: Iterable[str], settings: Settings) -> CheckResult:
    """L6: approval labels may only come from regulator or label sources, or adjudicated curation."""
    allowed = set(settings.eval.regulator_sources) | {"curation"}
    bad = sorted(set(sources) - allowed)
    return _fail("L6", f"labels from non-regulator sources: {bad}") if bad else _ok("L6")


def check_universe(universe: Iterable[str], first_seen: Mapping[str, date], as_of: date) -> CheckResult:
    """L9: a candidate must have been visible at the cutoff."""
    late = [drug for drug in universe if first_seen.get(drug) is None or first_seen[drug] > as_of]
    return _fail("L9", f"candidates not visible by {as_of}: {late[:5]}") if late else _ok("L9")


def trial_derived_class() -> str:
    return TRIAL_DERIVED
