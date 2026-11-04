"""The gr command line."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import typer

from repositioner.config import Settings

app = typer.Typer(help="Clinical-trials graph repositioner. Research use only.", no_args_is_help=True)
resolve_app = typer.Typer(help="Map drugs and conditions to identifiers.", no_args_is_help=True)
evidence_app = typer.Typer(help="Build trial evidence, biology and the ledger.", no_args_is_help=True)
graph_app = typer.Typer(help="Materialise leak-safe graphs.", no_args_is_help=True)
review_app = typer.Typer(help="Blinded clinician review.", no_args_is_help=True)
release_app = typer.Typer(help="Build read-only releases.", no_args_is_help=True)
curation_app = typer.Typer(help="Worksheets for human curators.", no_args_is_help=True)
app.add_typer(curation_app, name="curation")
app.add_typer(resolve_app, name="resolve")
app.add_typer(evidence_app, name="evidence")
app.add_typer(graph_app, name="graph")
app.add_typer(review_app, name="review")
app.add_typer(release_app, name="release")


def _settings() -> Settings:
    return Settings()


def _echo(payload) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command()
def snapshot(
    source: str = typer.Argument(..., help="A source name from configs/sources.yaml, or 'all'."),
    version: str | None = typer.Option(None, help="Pinned version. Defaults to the current one."),
    profile: str = typer.Option("commercial_safe", help="Licence profile. A source outside it is refused."),
    dataset: list[str] = typer.Option([], help="Only these directories, for directory-based sources."),
    verify: bool = typer.Option(False, help="Recompute hashes instead of downloading."),
    force: bool = typer.Option(False, help="Download again even if the file is recorded."),
) -> None:
    """Download pinned sources and record hashes, or verify an existing snapshot."""
    from repositioner.ingest.others import fetch_sysndd
    from repositioner.ingest.snapshot import snapshot_source, verify_snapshot

    settings = _settings()
    names = settings.allowed_sources(profile) if source == "all" else {source}
    problems: list[str] = []
    for name in sorted(names):
        spec = settings.sources.sources[name]
        chosen = version or spec.current
        if verify:
            problems.extend(verify_snapshot(settings, name, chosen))
            continue
        if spec.optional or spec.versions[chosen].manual:
            if source != "all":
                raise typer.BadParameter(f"{name} is a manual source. Use: gr register {name} <name> <path>")
            continue
        if name == "sysndd":
            typer.echo(f"sysndd: {fetch_sysndd(settings, chosen)} entities")
        elif name == "openfda":
            typer.echo("openfda: fetched per drug. Run: gr labels")
        else:
            versions = (
                [chosen] if source != "all" or name not in ("string", "opentargets_mechanism") else list(spec.versions)
            )
            for item in versions:
                manifest = snapshot_source(settings, name, item, profile, dataset or None, force)
                typer.echo(f"{name} {item}: {len(manifest['files'])} files")
    if verify:
        if problems:
            _echo(problems)
            raise typer.Exit(1)
        typer.echo("all recorded hashes match")


@app.command()
def register(source: str, name: str, path: Path, version: str | None = None) -> None:
    """Record a file or directory obtained by hand, into the raw store and manifest."""
    from repositioner.ingest.snapshot import register_local

    manifest = register_local(_settings(), source, version, name, path)
    typer.echo(f"{source}: {len(manifest['files'])} files recorded")


@app.command()
def ingest(
    source: str = typer.Argument(
        ..., help="ctgov, opentargets, opentargets_mechanism, drugcentral, string, gencc, sysndd, chembl, cto or all."
    ),
    input_path: Path | None = typer.Option(
        None, "--input", help="Override the input file, for example a JSONL subset."
    ),
    keep_database: bool = typer.Option(False, help="Keep the large ChEMBL SQLite file after staging."),
) -> None:
    """Parse downloaded sources into staged tables."""
    from repositioner.ingest import others
    from repositioner.ingest.ctgov import ingest_ctgov
    from repositioner.ingest.opentargets import stage_historical_mechanisms, stage_opentargets

    settings = _settings()

    def run(name: str) -> None:
        match name:
            case "ctgov":
                _echo({"ctgov": ingest_ctgov(settings, input_path)})
            case "opentargets":
                _echo({"opentargets": stage_opentargets(settings)})
            case "opentargets_mechanism":
                _echo({"opentargets_mechanism": stage_historical_mechanisms(settings)})
            case "drugcentral":
                _echo({"drugcentral": others.stage_drugcentral(settings)})
            case "string":
                counts = {}
                for version in settings.sources.sources["string"].versions:
                    spec = settings.sources.sources["string"].versions[version]
                    if (settings.paths.raw("string", version) / spec.files[0].name).exists():
                        counts[version] = others.stage_string(settings, version)
                _echo({"string": counts})
            case "gencc":
                _echo({"gencc": others.stage_gencc(settings)})
            case "sysndd":
                _echo({"sysndd": others.stage_sysndd(settings)})
            case "chembl":
                _echo({"chembl": others.stage_chembl(settings, keep_database=keep_database)})
            case "cto":
                if input_path is None:
                    raise typer.BadParameter("cto needs --input with nct_id and label columns")
                _echo({"cto": others.stage_cto(settings, input_path)})
            case _:
                raise typer.BadParameter(f"unknown source: {name}")

    if source == "all":
        for name in (
            "opentargets",
            "opentargets_mechanism",
            "ctgov",
            "drugcentral",
            "string",
            "gencc",
            "sysndd",
            "chembl",
        ):
            run(name)
    else:
        run(source)


@app.command()
def validate() -> None:
    """Check the data contracts on staged tables, trial evidence and the ledger."""
    from repositioner.schemas import assert_no_orphans, validate_all

    settings = _settings()
    problems = validate_all(settings) + assert_no_orphans(settings)
    if problems:
        _echo(problems)
        raise typer.Exit(1)
    typer.echo("all contracts hold")


@app.command()
def labels(
    release: Path | None = typer.Option(
        None, help="Fetch for carded candidates in this release. Default: approved drugs."
    ),
) -> None:
    """Fetch openFDA label sections for the overlay, then re-run gr release build."""
    from repositioner.dbutil import connect, read_parquet
    from repositioner.ingest.others import fetch_openfda_labels

    settings = _settings()
    if release:
        import duckdb

        con = duckdb.connect(str(release), read_only=True)
        names = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT c.drug_name FROM candidates c JOIN cards USING (drug_id)"
            ).fetchall()
        ]
        con.close()
    else:
        table = read_parquet(settings.paths.biology / "drug_entities.parquet")
        names = [
            row[0] for row in connect().execute(f"SELECT name FROM {table} WHERE max_stage = 'APPROVAL'").fetchall()
        ]
    typer.echo(f"{fetch_openfda_labels(settings, names)} labels")


@resolve_app.command("drugs")
def resolve_drugs_command() -> None:
    """Resolve interventions through the cascade, and write a review queue."""
    from repositioner.resolve.drugs import resolve_drugs

    _echo(resolve_drugs(_settings()))


@resolve_app.command("conditions")
def resolve_conditions_command() -> None:
    """Map conditions to diseases, and tag condition roles and symptom domains."""
    from repositioner.resolve.conditions import resolve_conditions

    _echo(resolve_conditions(_settings()))


@resolve_app.command("crosscheck")
def crosscheck_command(top: int = 50) -> None:
    """Compare resolved trial-drug pairs with Open Targets. Gate 1 needs the top disagreements explained."""
    from repositioner.resolve.drugs import crosscheck_open_targets

    settings = _settings()
    result = crosscheck_open_targets(settings, top)
    path = settings.paths.eval / "crosscheck.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf8")
    _echo(result)


@resolve_app.command("sample")
def sample_command(
    kind: str = "drug", ndd: int = 500, global_sample: int = typer.Option(300, "--global"), out: Path | None = None
) -> None:
    """Draw a blank gold sample for two annotators."""
    from repositioner.resolve.drugs import draw_annotation_sample

    settings = _settings()
    target = out or settings.curation_dir / "annotation" / f"{kind}_sample.csv"
    typer.echo(f"{draw_annotation_sample(settings, kind, ndd, global_sample, target)} rows written to {target}")


@resolve_app.command("pubchem")
def pubchem_command(ndd_only: bool = True, limit: int | None = None) -> None:
    """Look up unresolved research codes through PubChem. Re-run gr resolve drugs afterwards."""
    from repositioner.resolve.drugs import save_external_links
    from repositioner.resolve.llm import unresolved_mentions
    from repositioner.resolve.pubchem import pubchem_links

    settings = _settings()
    links = pubchem_links(settings, unresolved_mentions(settings, ndd_only, limit))
    save_external_links(settings, "pubchem", links)
    typer.echo(f"{len(links)} mentions resolved. Re-run: gr resolve drugs")


@resolve_app.command("llm")
def llm_command(
    ndd_only: bool = True,
    limit: int | None = None,
    model: str = "claude-opus-5-5",
    yes: bool = typer.Option(
        False, "--yes", help="Confirm the spend. Without this the command only reports what it would do."
    ),
) -> None:
    """Adjudicate unresolved strings with Claude through the Message Batches API. This costs money."""
    from repositioner.resolve.drugs import save_external_links
    from repositioner.resolve.llm import adjudicate, unresolved_mentions

    settings = _settings()
    mentions = unresolved_mentions(settings, ndd_only, limit)
    if not yes:
        typer.echo(
            f"Would adjudicate {len(mentions)} strings with {model}. Pass --yes to run, which spends API credits."
        )
        return
    links = adjudicate(settings, mentions, model=model)
    save_external_links(settings, "llm", links)
    typer.echo(
        f"{sum(1 for v in links.values() if v)} of {len(links)} mentions linked. Review them, then re-run: gr resolve drugs"
    )


@evidence_app.command("build")
def evidence_build(
    similarity: bool = typer.Option(False, help="Also build drug similarity edges. Needs RDKit."),
) -> None:
    """Build truth, trial evidence, biology, labels and the ledger, in order."""
    from repositioner.biology.associations import build_associations, build_curated_associations
    from repositioner.biology.direction import build_direction
    from repositioner.biology.networks import build_gene_links
    from repositioner.biology.targets import build_drug_entities, build_drug_targets
    from repositioner.graph.ledger import build_drug_similarity, build_ledger
    from repositioner.ingest.sensitivity import build_sensitivity_associations
    from repositioner.trials.evidence import build_trial_evidence
    from repositioner.trials.truth import build_global_labels, build_truth

    settings = _settings()
    results = {
        "truth": build_truth(settings),
        "trial_evidence": build_trial_evidence(settings),
        "global_labels": build_global_labels(settings),
        "associations": build_associations(settings),
        "curated_associations": build_curated_associations(settings),
        "sensitivity_associations": build_sensitivity_associations(settings),
        "drug_entities": build_drug_entities(settings),
        "drug_targets": build_drug_targets(settings),
        "gene_links": build_gene_links(settings),
        "direction": build_direction(settings),
        "ledger": build_ledger(settings),
    }
    if similarity:
        results["drug_similarity"] = build_drug_similarity(settings)
    _echo(results)


@evidence_app.command("text")
def evidence_text() -> None:
    """Index trial documents for A4, and compare the stop text reader with Open Targets' categories."""
    from repositioner.trials.text import build_text_index, stop_text_agreement

    settings = _settings()
    agreement = stop_text_agreement(settings)
    path = settings.paths.eval / "stop_text_agreement.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(agreement, indent=1), encoding="utf8")
    _echo({"text_index": build_text_index(settings), "stop_text_agreement": agreement})


@evidence_app.command("embed")
def evidence_embed(
    model: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64, device: str | None = None
) -> None:
    """Encode trial documents once for A4E. Needs the text extra, and downloads the model on first use."""
    from repositioner.trials.text import embed_documents

    _echo(embed_documents(_settings(), model_name=model, batch_size=batch_size, device=device))


@curation_app.command("worksheet")
def curation_worksheet() -> None:
    """Write gene direction and truth worksheets. Nothing here changes a status; a person adjudicates."""
    from repositioner.resolve.worksheets import direction_worksheet, truth_worksheet

    settings = _settings()
    _echo({"gene_direction": direction_worksheet(settings), "truth": truth_worksheet(settings)})


def _holdout(group: list[str], disease: list[str], drug: list[str]):
    from repositioner.graph.bundle import Holdout

    return Holdout(groups=frozenset(group), diseases=frozenset(disease), drugs=frozenset(drug))


@graph_app.command("build")
def graph_build(
    as_of: str = typer.Option(..., help="Cutoff date, YYYY-MM-DD."),
    axis: str = typer.Option(..., help="attention or support."),
    holdout: list[str] = typer.Option([], help="A group to hold out. Repeatable."),
    holdout_disease: list[str] = typer.Option([], help="A disease ID to hold out. Repeatable."),
    holdout_drug: list[str] = typer.Option(
        [], help="A drug to hold out, with its salts and stereoisomers. Repeatable."
    ),
    profile: str = "commercial_safe",
    mode: str = "fold",
    trial_edge_mode: str = "role_filtered",
) -> None:
    """Materialise one graph, run the leak checks, and save it."""
    from repositioner.graph.materialize import build_graph

    settings = _settings()
    bundle = build_graph(
        settings,
        date.fromisoformat(as_of),
        axis,
        _holdout(holdout, holdout_disease, holdout_drug),
        profile,
        mode,
        trial_edge_mode,
    )
    path = bundle.save(settings.paths.graphs)
    _echo(
        {
            "hash": bundle.content_hash,
            "path": str(path),
            "nodes": {key: len(value) for key, value in bundle.nodes.items()},
            "edges": {key: int(value.nnz) for key, value in bundle.relations.items()},
            "leak_checks": bundle.meta.get("leak_checks"),
        }
    )


@app.command()
def score(
    scorer: str = typer.Option(..., help="A0-A5, S0-S4. S5 and S6 need training pairs, so use gr eval."),
    disease: str = typer.Option(..., help="An NDD group or disease ID."),
    as_of: str = typer.Option(..., help="Cutoff date, YYYY-MM-DD."),
    top: int = 25,
    profile: str = "commercial_safe",
    mode: str = "fold",
) -> None:
    """Score one disease and print the top drugs."""
    from repositioner.evaluate.tasks import AXIS_OF
    from repositioner.graph.materialize import build_graph
    from repositioner.models.registry import fit_scorer

    settings = _settings()
    graph = build_graph(settings, date.fromisoformat(as_of), AXIS_OF[scorer], profile=profile, mode=mode)
    fitted = fit_scorer(scorer, graph, settings)
    table = fitted.score([disease], graph.nodes["drug"]).drop_nulls("score").sort("score", descending=True).head(top)
    typer.echo(table.select(["drug_id", "score", "assessable"]).write_csv())


@app.command("eval")
def eval_command(
    task: str = typer.Option(
        ...,
        help="E0, E1, E2 (also runs E3), E4 (also runs E5), H2, TXT (text ablation), robustness, PILOT (pilot replication), "
        "CONTROL (positive control) or selftest.",
    ),
    scorers: str = typer.Option("", help="Comma-separated scorer IDs."),
    fold: list[str] = typer.Option([], help="Entry fold names. Default: all development folds."),
    cohort: str | None = typer.Option(None, help="Success cohort name. Default: the development cohort."),
    groups: str = typer.Option("", help="Comma-separated groups. Default: tier A."),
    unseal: bool = typer.Option(
        False, help="Open a sealed window. This is logged, and should happen once, after the freeze."
    ),
    force_rerun: bool = typer.Option(
        False, help="Re-open a sealed window. Logged, and must be disclosed as a deviation."
    ),
    include_seed_truth: bool = typer.Option(False, help="Use unadjudicated truth rows. The report says so."),
    profile: str = "commercial_safe",
    name: str | None = typer.Option(None, help="Report name. Defaults to the task."),
) -> None:
    """Run an evaluation task and write JSON and Markdown reports."""
    from repositioner.evaluate.entity import evaluate_entities
    from repositioner.evaluate.report import write_report
    from repositioner.evaluate.tasks import (
        EvalContext,
        run_edge_ablation,
        run_entry,
        run_pilot_replication,
        run_positive_control,
        run_robustness,
        run_selftests,
        run_success,
        run_text_ablation,
        run_truth,
    )

    settings = _settings()
    chosen = [item for item in scorers.split(",") if item]
    chosen_groups = [item for item in groups.split(",") if item] or None
    if task == "E0":
        result = evaluate_entities(settings)
    else:
        context = EvalContext.create(settings, profile)
        folds = [item for item in settings.eval.entry_folds if item.name in fold] if fold else None
        match task:
            case "E1":
                result = run_entry(
                    context, chosen or ["A0", "A1", "A2", "S0", "S1", "S3"], folds, chosen_groups, unseal, force_rerun
                )
            case "E2":
                wanted = cohort or next(c.name for c in settings.eval.success_cohorts if not c.sealed)
                selected = next(c for c in settings.eval.success_cohorts if c.name == wanted)
                result = run_success(context, chosen or ["A0", "A1", "S0", "S1", "S3"], selected, unseal, force_rerun)
            case "E4":
                result = run_truth(context, chosen or ["A1", "S0", "S1", "S3"], include_seed_truth)
            case "H2":
                result = run_edge_ablation(context, chosen or ["A1"], folds)
            case "TXT":
                result = run_text_ablation(context, chosen or None, folds)
            case "PILOT":
                result = run_pilot_replication(context)
            case "CONTROL":
                result = run_positive_control(context)
            case "robustness":
                wanted = cohort or next(c.name for c in settings.eval.success_cohorts if not c.sealed)
                selected = next(c for c in settings.eval.success_cohorts if c.name == wanted)
                result = run_robustness(context, selected, folds, chosen_groups)
            case "selftest":
                result = run_selftests(context)
            case _:
                raise typer.BadParameter(f"unknown task: {task}")
    result["profile"] = profile
    path = write_report(settings, result, name or task)
    typer.echo(f"report: {path}")
    if task == "selftest" and not result.get("passed"):
        raise typer.Exit(1)


@app.command()
def gate(which: str = typer.Argument(..., help="g1, g2 or g3. Reads reports from gr eval.")) -> None:
    """Decide a numeric gate from recorded reports."""
    from repositioner.evaluate.gates import evaluate_g1, evaluate_g2, evaluate_g3

    settings = _settings()

    def load(name: str) -> dict | None:
        path = settings.paths.eval / f"{name}.json"
        return json.loads(path.read_text(encoding="utf8")) if path.exists() else None

    match which:
        case "g1":
            result = evaluate_g1(settings, load("E0") or {}, load("crosscheck"))
        case "g2":
            result = evaluate_g2(
                settings, load("selftest") or {}, load("E1"), load("E2"), load("PILOT"), load("CONTROL")
            )
        case "g3":
            success = load("E2")
            if success is None:
                raise typer.BadParameter("no E2 report. Run: gr eval --task E2")
            result = evaluate_g3(settings, success)
        case _:
            raise typer.BadParameter(f"unknown gate: {which}")
    _echo(result)
    (settings.paths.eval / f"gate_{which}.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf8")
    if result["status"] != "pass":
        raise typer.Exit(1)


@review_app.command("build")
def review_build(release: Path, out: Path | None = None, per_group: int = 10) -> None:
    """Write a blinded packet with decoys, and a separate key that must not go to reviewers."""
    from repositioner.evaluate.review import build_review_packet

    settings = _settings()
    _echo(build_review_packet(settings, release, out or settings.paths.review, per_group))


@review_app.command("analyze")
def review_analyze(key: Path, ratings: Path) -> None:
    """Compare ratings for candidates and decoys."""
    from repositioner.evaluate.review import analyze_review

    _echo(analyze_review(key, ratings))


@release_app.command("build")
def release_build(version: str, as_of: str | None = None, profile: str = "commercial_safe", groups: str = "") -> None:
    """Score all groups on current knowledge and write a read-only release."""
    from repositioner.serve.release import build_release

    selected = [item for item in groups.split(",") if item] or None
    path = build_release(_settings(), version, date.fromisoformat(as_of) if as_of else None, profile, selected)
    typer.echo(f"release: {path}")


@app.command()
def serve(release: Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve a release over HTTP."""
    import uvicorn

    from repositioner.serve.api import create_app

    uvicorn.run(create_app(release), host=host, port=port)


@app.command()
def ui(release: Path, port: int = 8501) -> None:
    """Open the Streamlit view of a release."""
    script = Path(__file__).parent / "serve" / "ui.py"
    environment = {**os.environ, "GR_RELEASE": str(release)}
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port)], env=environment, check=True
    )


if __name__ == "__main__":
    app()
