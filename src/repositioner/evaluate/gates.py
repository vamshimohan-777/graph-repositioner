"""Gate decisions from recorded results. Gates 1, 2 and 3 have numeric pass conditions.

Gates 0, 4, 5 and 6 are process checks (people, freeze, reporting, release) and are tracked in the implementation plan.
"""

from __future__ import annotations

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.trials.truth import ADJUDICATED

# The plan defines Gate 3 on these. S5 is only unlocked by it, and S6 comes later and learns from approval labels.
G3_SCORERS = ("S2", "S3", "S4")
CONTROL = "control_overall_with_clinical"


def _criterion(name: str, value, threshold, passed: bool | None) -> dict:
    return {"criterion": name, "value": value, "threshold": threshold, "passed": passed}


def _at_least(name: str, value: float | None, threshold: float) -> dict:
    return _criterion(name, value, threshold, None if value is None else value >= threshold)


def _decide(gate: str, criteria: list[dict], extra: dict | None = None) -> dict:
    missing = [c["criterion"] for c in criteria if c["passed"] is None]
    # A failed check is the news, even if others are still waiting for a person.
    if any(c["passed"] is False for c in criteria):
        status = "fail"
    elif missing:
        status = "incomplete"
    else:
        status = "pass"
    return {"gate": gate, "status": status, "criteria": criteria, "missing": missing, **(extra or {})}


def evaluate_g1(settings: Settings, entities: dict, crosscheck: dict | None) -> dict:
    """Gate 1: trial evidence is valid. Needs the annotated gold samples from WP1.5."""
    cfg = settings.eval.gates.get("g1", {})
    scores = entities.get("scores", {})

    def value(sample: str, key: str) -> float | None:
        return scores.get(sample, {}).get(key)

    criteria = [
        _at_least(
            "drug precision on the NDD sample", value("drug_ndd", "precision"), cfg.get("drug_precision_ndd", 0.97)
        ),
        _at_least("drug recall on the NDD sample", value("drug_ndd", "recall"), cfg.get("drug_recall_ndd", 0.90)),
        _at_least(
            "drug precision on the global sample",
            value("drug_global", "precision"),
            cfg.get("drug_precision_global", 0.95),
        ),
        _at_least(
            "condition precision on NDD strings",
            value("condition_ndd", "precision"),
            cfg.get("condition_precision_ndd", 0.97),
        ),
        _at_least("arm-role agreement", value("arm_role", "agreement"), cfg.get("arm_role_agreement", 0.95)),
    ]
    extra = {}
    if crosscheck:
        extra["disagreements_to_explain"] = int(cfg.get("explained_disagreements", 50))
        extra["crosscheck"] = {key: crosscheck.get(key) for key in crosscheck if not key.startswith("only_")}
    return _decide("G1", criteria, extra)


def _truth_counts(settings: Settings) -> tuple[int, int]:
    path = settings.paths.labels / "ndd_truth.parquet"
    if not path.exists():
        return 0, 0
    rows = connect().execute(f"SELECT status FROM {read_parquet(path)}").fetchall()
    return sum(1 for row in rows if row[0] == ADJUDICATED), len(rows)


def evaluate_g2(
    settings: Settings,
    selftest: dict,
    entry: dict | None,
    success: dict | None,
    replication: dict | None = None,
    control: dict | None = None,
) -> dict:
    """Gate 2: the harness is trustworthy. A harness that cannot be trusted makes every later result worthless."""
    cfg = settings.eval.gates.get("g2", {})
    floors = settings.eval.floors
    criteria = [
        _criterion(result["test"], result.get("detail"), "must be caught or near chance", bool(result["passed"]))
        for result in selftest.get("results", [])
    ]
    tolerance = cfg.get("floor_auroc_tolerance", 0.03)
    failed_leaks = [
        check
        for checks in (entry or {}).get("leak_checks", {}).values()
        for check in checks
        if check.get("passed") is False
    ]
    criteria.append(
        _criterion(
            "leak tests L1-L10 hold on every entry graph",
            len(failed_leaks),
            "0 failures",
            None if entry is None else not failed_leaks,
        )
    )
    # The plan asks for the pilot's comparable runs. The pilot used raw edges and raw events, and open-ended windows, so
    # the replication uses those definitions on the long development window, the fairest cut short of the sealed window.
    summaries = {(row["fold"], row["scorer"]): row for row in (replication or {}).get("summaries", [])}
    for scorer, floor_key in (("A0", "entry_popularity_auroc_t2016"), ("A1", "entry_cf_auroc_t2016")):
        row = summaries.get(("dev_long_2015_2020", scorer))
        measured = row.get("macro_auroc") if row else None
        floor = floors.get(floor_key)
        passed = None if measured is None or floor is None else abs(measured - floor) <= tolerance
        criteria.append(
            _criterion(
                f"{scorer} repeats the pilot's T=2016 result on its own definitions",
                measured,
                f"{floor} +/- {tolerance}",
                passed,
            )
        )
    neuro = (success or {}).get("strata", {}).get("neuro_psychiatric", {})
    rr = neuro.get("S0", {}).get("rr_direct", {}).get("rr") if neuro else None
    low, high = cfg.get("direct_rr_low", 2.65), cfg.get("direct_rr_high", 6.36)
    criteria.append(
        _criterion(
            "direct support risk ratio in the pilot's range",
            rr,
            f"{low} to {high}",
            None if rr is None else low <= rr <= high,
        )
    )
    # The control scores nearly every pair above zero, so a risk ratio at zero says nothing about it. What a leak inflates
    # is ranking within a disease, so that is what it is compared on.
    stratum = (control or {}).get("strata", {}).get("neuro_psychiatric", {})
    control_auroc = stratum.get(CONTROL, {}).get("within_disease")
    clean_auroc = stratum.get("S0", {}).get("within_disease")
    flagged = CONTROL in (control or {}).get("audit_flags", {})
    criteria.append(
        _criterion(
            "the positive control ranks better than clean support and the audit flags it",
            {
                "control_within_disease_auroc": control_auroc,
                "clean_within_disease_auroc": clean_auroc,
                "flagged": flagged,
            },
            "control above clean, and flagged",
            None if control_auroc is None or clean_auroc is None else control_auroc > clean_auroc and flagged,
        )
    )
    adjudicated, total = _truth_counts(settings)
    criteria.append(
        _criterion(
            "truth tables are adjudicated by a person",
            f"{adjudicated} of {total}",
            "all rows",
            True if total and adjudicated == total else None,
        )
    )
    return _decide("G2", criteria)


def evaluate_g3(settings: Settings, success: dict, stratum: str = "neuro_psychiatric") -> dict:
    """Gate 3: is biology beyond direct evidence real? The best network scorer passes on either criterion.

    Failing is a planned outcome: S-A and S-B ship, network paths stay as explanation, and the GNN is cancelled.
    """
    cfg = settings.eval.gates.get("g3", {})
    if success.get("sealed"):
        raise ValueError("Gate 3 must use a development cohort")
    results = success.get("strata", {}).get(stratum, {})
    coverage = results.get("coverage_without_direct", {})
    gains = results.get("gain_over_direct", {})
    candidates = []
    others = []
    for name in sorted(set(gains) | {key for key in coverage if key != "pairs"}):
        top = coverage.get(name, {}).get("top_decile", {})
        rr, low = top.get("rr"), top.get("low")
        gain = gains.get(name, {})
        coverage_pass = (
            rr is not None
            and low is not None
            and rr >= cfg.get("coverage_rr", 1.5)
            and low > cfg.get("coverage_ci_low", 1.0)
        )
        discrimination_pass = (
            gain.get("gain") is not None
            and gain.get("low") is not None
            and gain["gain"] >= cfg.get("discrimination_gain", 0.03)
            and gain["low"] > 0
        )
        record = {
            "scorer": name,
            "coverage_rr": rr,
            "coverage_low": low,
            "gain": gain.get("gain"),
            "gain_low": gain.get("low"),
            "coverage_pass": coverage_pass,
            "discrimination_pass": discrimination_pass,
            "passed": coverage_pass or discrimination_pass,
        }
        (candidates if name in G3_SCORERS else others).append(record)
    if not candidates:
        return {
            "gate": "G3",
            "status": "incomplete",
            "candidates": [],
            "not_counted": others,
            "missing": ["network scorers in E2 and E3"],
        }
    passed = [candidate["scorer"] for candidate in candidates if candidate["passed"]]
    consequence = (
        "S-C ships as a scored hypothesis tier; the GNN may be unlocked if it has a credible path to improvement"
        if passed
        else "Stop support-model development; ship S-A and S-B with network paths as explanation; cancel the GNN"
    )
    return {
        "gate": "G3",
        "status": "pass" if passed else "fail",
        "candidates": candidates,
        "passing_scorers": passed,
        "consequence": consequence,
        "not_counted": others,
        "not_counted_reason": "the plan defines this gate on S2 to S4, so other scorers are shown but do not decide it",
        "warnings": success.get("warnings", []),
    }
