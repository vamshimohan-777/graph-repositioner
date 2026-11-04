"""Write evaluation results as JSON and Markdown. Every AUROC is printed next to its floor."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

from repositioner.config import Settings


def _value(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(_value(item) for item in row) + " |")
    return "\n".join(lines)


def _entry_section(result: dict, floors: dict) -> str:
    lines = [
        "## E1: trial entry",
        "",
        f"Trial edge mode: `{result.get('trial_edge_mode')}`.",
        f"Pilot at T=2016, the nearest comparison for the long window: popularity AUROC "
        f"{floors.get('entry_popularity_auroc_t2016')}, AP {floors.get('entry_popularity_ap_t2016')}; "
        f"CF AUROC {floors.get('entry_cf_auroc_t2016')}, AP {floors.get('entry_cf_ap_t2016')}. The pilot's windows were "
        "open-ended and reached into what is now sealed, so these are not an exact repeat. AUROC is secondary: a score "
        "with no disease knowledge reaches about 0.8.",
        "",
    ]
    rows = [
        [
            s["fold"],
            s["scorer"],
            s["groups"],
            s["positives"],
            s["macro_ap"],
            s.get("hits_at_100"),
            s.get("macro_enrichment"),
            s["macro_auroc"],
            s.get("macro_auroc_assessable"),
        ]
        for s in result.get("summaries", [])
    ]
    lines.append(
        _table(
            [
                "Fold",
                "Scorer",
                "Groups",
                "Positives",
                "Macro AP",
                "Hits@100",
                "Enrichment 1%",
                "Macro AUROC",
                "AUROC among assessable",
            ],
            rows,
        )
    )
    if result.get("comparisons"):
        lines += [
            "",
            "Comparisons, pooled across groups by within-group percentile. `all_folds` pools only non-overlapping windows:",
            "",
        ]
        lines.append(
            _table(
                ["Fold", "Scorer", "Against", "AP difference", "CI low", "CI high"],
                [
                    [c["fold"], c["scorer"], c.get("against"), c["difference"], c["low"], c["high"]]
                    for c in [*result["comparisons"], *result.get("pooled_comparisons", [])]
                ],
            )
        )
    if result.get("skipped"):
        names = ", ".join(f"{s['group']} ({s['fold']}, {s['positives']} positives)" for s in result["skipped"][:30])
        lines += ["", f"Skipped for too few positives: {names}."]
    return "\n".join(lines)


def _success_section(result: dict) -> str:
    lines = [
        "## E2 and E3: success among tested pairs",
        "",
        f"Cohort `{result.get('cohort')}`, {result.get('n_pairs')} pairs, repurposing-type only: {result.get('repurposing_only')}.",
        "",
    ]
    for name, detail in (result.get("audit_flags") or {}).items():
        lines += [f"**Flagged by the leak audit, so never to be read as a result:** {name}. {detail}", ""]
    if result.get("training_label_disclosure"):
        lines += ["**Training labels:** " + " ".join(result["training_label_disclosure"].split()), ""]
    for name, reason in (result.get("scorers_not_run") or {}).items():
        lines += [f"{name} did not run: {reason}", ""]
    for stratum, data in result.get("strata", {}).items():
        lines += [
            f"### {stratum}",
            "",
            f"{data.get('pairs')} pairs, {data.get('pairs_with_target')} with a known target.",
            "",
        ]
        rows = []
        for name, entry in data.items():
            if not isinstance(entry, dict) or "auroc" not in entry:
                continue
            rr = entry.get("rr_direct", {})
            rows.append(
                [
                    name,
                    entry["n"],
                    entry["approved"],
                    rr.get("rr"),
                    rr.get("low"),
                    rr.get("high"),
                    entry["within_disease"],
                    entry["auroc_within_year"],
                    entry["auroc"],
                ]
            )
        lines.append(
            _table(
                [
                    "Scorer",
                    "Pairs",
                    "Approved",
                    "RR",
                    "CI low",
                    "CI high",
                    "Within-disease AUROC",
                    "AUROC within start year",
                    "Raw AUROC",
                ],
                rows,
            )
        )
        direction = data.get("direction_test")
        if direction:
            lines += [
                "",
                "Direction among pairs with direct support. The direction table is current, so this is descriptive:",
                "",
            ]
            rr = direction.get("concordant_vs_discordant") or {}
            lines.append(
                _table(
                    ["Direction", "Pairs", "Approved"],
                    [[k, v["pairs"], v["approved"]] for k, v in direction.get("by_direction", {}).items()],
                )
            )
            lines += [
                "",
                f"Concordant against discordant: RR {_value(rr.get('rr'))} ({_value(rr.get('low'))} to {_value(rr.get('high'))}).",
            ]
        coverage = data.get("coverage_without_direct", {})
        coverage_rows = []
        for name, entry in coverage.items():
            if isinstance(entry, dict):
                top = entry["top_decile"]
                coverage_rows.append(
                    [
                        name,
                        entry["n"],
                        entry["approved"],
                        top.get("rr"),
                        top.get("low"),
                        top.get("high"),
                        entry["within_disease"],
                    ]
                )
        if coverage_rows:
            lines += ["", "Pairs with no direct support, top decile against the rest:", ""]
            lines.append(
                _table(
                    ["Scorer", "Pairs", "Approved", "RR", "CI low", "CI high", "Within-disease AUROC"], coverage_rows
                )
            )
        gains = data.get("gain_over_direct", {})
        if gains:
            lines += ["", "Within-disease AUROC gain over direct support:", ""]
            lines.append(
                _table(
                    ["Scorer", "Gain", "CI low", "CI high", "Diseases"],
                    [[name, g["gain"], g["low"], g["high"], g["n_diseases"]] for name, g in gains.items()],
                )
            )
        lines.append("")
    if result.get("warnings"):
        lines += ["Disclosures from the leak checks:", ""] + [f"- {warning}" for warning in result["warnings"]]
    return "\n".join(lines)


def _truth_section(result: dict) -> str:
    lines = ["## E4 and E5: known NDD outcomes (descriptive)", ""]
    if result.get("seed_truth_included"):
        lines += [
            "**This run includes seed truth rows that have not been adjudicated. Do not report it as a result.**",
            "",
        ]
    if result.get("note"):
        lines += [result["note"], ""]
    rows = [
        [
            g["group"],
            g["scorer"],
            g["successes"],
            g["failures"],
            g["mean_percentile_successes"],
            g["mean_percentile_failures"],
            g["permutation_p"],
            g.get("permutation_p_bh"),
            g["mann_whitney_p"],
        ]
        for g in result.get("groups", [])
    ]
    lines.append(
        _table(
            [
                "Group",
                "Scorer",
                "Successes",
                "Failures",
                "Mean pct, successes",
                "Mean pct, failures",
                "Permutation p",
                "BH-adjusted p",
                "Mann-Whitney p",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def _pilot_section(result: dict) -> str:
    pilot = result.get("pilot_t2016", {})
    rows = [
        [s["scorer"], s["groups"], s["positives"], s["macro_auroc"], pilot.get(s["scorer"]), s["macro_ap"]]
        for s in result.get("summaries", [])
    ]
    return "\n".join(
        [
            "## Pilot replication",
            "",
            f"Window `{result.get('fold')}`, using {result.get('definitions')}. An exact repeat would need the sealed window.",
            "",
            _table(["Scorer", "Groups", "Positives", "Macro AUROC", "Pilot AUROC, T=2016", "Macro AP"], rows),
        ]
    )


def _text_section(result: dict, floors: dict) -> str:
    decision = result.get("decision", {})
    lines = [
        "# Text ablation (WP3.6)",
        "",
        f"**Decision: {'keep ' + str(decision.get('scorer')) if decision.get('keep_text') else 'drop trial text'}.** "
        f"Rule: {decision.get('rule')}.",
        "",
        result.get("disclosure", ""),
        "",
        _entry_section(result, floors),
    ]
    return "\n".join(lines)


def _robustness_section(result: dict) -> str:
    lines = [f"# Robustness on development windows (cohort `{result.get('cohort')}`)", ""]
    lines += ["## Network swap: neuro-psychiatric stratum, pairs with no direct support", ""]
    rows = []
    for network, data in (result.get("network_swap") or {}).items():
        top = ((data.get("coverage_without_direct") or {}).get("S3") or {}).get("top_decile", {})
        gain = (data.get("gain_over_direct") or {}).get("S3") or {}
        rows.append([network, top.get("rr"), top.get("low"), top.get("high"), gain.get("gain"), gain.get("low")])
    lines.append(_table(["Network", "Top-decile RR", "CI low", "CI high", "AUROC gain", "Gain CI low"], rows))

    frozen = result.get("frozen_lists") or {}
    lines += ["", "## Frozen gene lists: drugs with direct support, on current knowledge", ""]
    if frozen.get("status") == "skipped":
        lines.append(f"Skipped: {frozen.get('reason')}.")
    else:
        lines.append(
            _table(
                ["List", "Group", "Published", "Genes", "Default seeds", "Frozen list", "Both", "Jaccard"],
                [
                    [
                        row["list"],
                        row["group"],
                        row["published"],
                        row["genes"],
                        row["direct_drugs_default_seeds"],
                        row["direct_drugs_frozen_list"],
                        row["direct_drugs_both"],
                        row["jaccard"],
                    ]
                    for row in frozen.get("rows", [])
                ],
            )
        )
        lines += ["", "In folds whose cutoff is after publication:", ""]
        lines.append(
            _table(
                ["List", "Fold", "Status", "AP default", "AP frozen", "Positives"],
                [
                    [
                        r["list"],
                        r["fold"],
                        r["status"],
                        r.get("ap_default_seeds"),
                        r.get("ap_frozen_list"),
                        r.get("positives"),
                    ]
                    for r in frozen.get("folds", [])
                ],
            )
        )

    lines += ["", "## Results by kind of group", ""]
    lines.append(
        _table(
            ["Fold", "Scorer", "Kind", "Groups", "Positives", "Macro AP", "AP over base rate"],
            [
                [
                    r["fold"],
                    r["scorer"],
                    r["kind"],
                    r["groups"],
                    r["positives"],
                    r["macro_ap"],
                    r["macro_ap_over_base_rate"],
                ]
                for r in result.get("strata_by_kind", [])
            ],
        )
    )

    novel = result.get("novel_mechanisms") or {}
    lines += ["", "## Positives with a mechanism new to the group", ""]
    lines.append(
        _table(
            ["Fold", "Group", "Scorer", "Novel", "All positives", "AP", "Base rate", "AUROC"],
            [
                [
                    r["fold"],
                    r["group"],
                    r["scorer"],
                    r["novel_positives"],
                    r["all_positives"],
                    r["ap"],
                    r["base_rate"],
                    r["auroc"],
                ]
                for r in novel.get("rows", [])
            ],
        )
    )

    holdouts = result.get("drug_class_holdouts") or {}
    lines += ["", "## Drug class holdouts", ""]
    if holdouts.get("status") == "skipped":
        lines.append(f"Skipped: {holdouts.get('reason')}.")
    else:
        lines.append(
            _table(
                ["Group", "Scorer", "ATC class", "Class positives", "Left", "AP, all", "AP, without class"],
                [
                    [
                        r["group"],
                        r["scorer"],
                        r["atc_level2"],
                        r["positives_in_class"],
                        r["positives_left"],
                        r["ap_all"],
                        r["ap_without_class"],
                    ]
                    for r in holdouts.get("rows", [])
                ],
            )
        )

    academic = result.get("academic_profile") or {}
    lines += ["", "## Academic profile", ""]
    lines.append(
        f"Skipped: {academic.get('reason')}."
        if academic.get("status") == "skipped"
        else f"Ran with {academic.get('sources')}. See the JSON report for its numbers."
    )
    return "\n".join(lines)


def _generic_section(result: dict) -> str:
    return f"## {result.get('task', 'Result')}\n\n```json\n{json.dumps(result, indent=2, default=str)[:20000]}\n```"


def write_report(settings: Settings, result: dict, name: str) -> Path:
    """Write <eval>/<name>.json and <eval>/<name>.md. Pair-level rows go only into the JSON."""
    directory = settings.paths.eval
    directory.mkdir(parents=True, exist_ok=True)
    stamped = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": result.get("profile"),
        **result,
    }
    (directory / f"{name}.json").write_text(json.dumps(stamped, indent=1, default=str), encoding="utf8")
    task = result.get("task")
    if task == "E1":
        body = _entry_section(result, settings.eval.floors)
    elif task == "E2_E3":
        body = _success_section(result)
    elif task == "E4_E5":
        body = _truth_section(result)
    elif task == "PILOT":
        body = _pilot_section(result)
    elif task == "TXT":
        body = _text_section(result, settings.eval.floors)
    elif task == "robustness":
        body = _robustness_section(result)
    elif task == "H2":
        rows = [
            [r["trial_edge_mode"], r["fold"], r["scorer"], r["macro_ap"], r.get("hits_at_100"), r["macro_auroc"]]
            for r in result["table"]
        ]
        body = (
            "## H2: trial edge semantics\n\nEvery mode ranks the same candidates against the same events.\n\n"
            + _table(["Mode", "Fold", "Scorer", "Macro AP", "Hits@100", "Macro AUROC"], rows)
        )
        if result.get("comparisons"):
            body += (
                "\n\nPaired AP differences on within-group percentiles. `all_folds` pools non-overlapping windows:\n\n"
            )
            body += _table(
                ["Fold", "Scorer", "Mode", "Against", "AP difference", "CI low", "CI high"],
                [
                    [c["fold"], c["scorer"], c["mode"], c["against"], c["difference"], c["low"], c["high"]]
                    for c in result["comparisons"]
                ],
            )
    else:
        body = _generic_section(result)
    path = directory / f"{name}.md"
    path.write_text(f"# Evaluation: {name}\n\nGenerated {stamped['generated_at']}.\n\n{body}\n", encoding="utf8")
    _log_mlflow(name, result)
    return path


def _log_mlflow(name: str, result: dict) -> None:
    """Optional local tracking, on when GR_MLFLOW=1 and MLflow is installed."""
    if os.environ.get("GR_MLFLOW") != "1":
        return
    import mlflow

    metrics: dict[str, float] = {}
    for summary in result.get("summaries", []):
        for key in ("macro_ap", "macro_auroc"):
            value = summary.get(key)
            if value is not None:
                metrics[f"{summary['fold']}.{summary['scorer']}.{key}"] = float(value)
    with mlflow.start_run(run_name=name):
        mlflow.log_param("task", result.get("task"))
        if metrics:
            mlflow.log_metrics(metrics)
