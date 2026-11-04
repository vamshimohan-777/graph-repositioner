"""End-to-end behaviour on the synthetic world, whose outcomes are known in advance."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from repositioner.dbutil import connect, read_parquet
from repositioner.evaluate.entity import evaluate_entities
from repositioner.evaluate.gates import evaluate_g1, evaluate_g2, evaluate_g3
from repositioner.evaluate.report import write_report
from repositioner.evaluate.sealed import Seal, SealedWindowError
from repositioner.evaluate.tasks import (
    EvalContext,
    load_success_pairs,
    run_edge_ablation,
    run_entry,
    run_selftests,
    run_success,
    run_truth,
)
from repositioner.graph.bundle import GraphBundle
from repositioner.graph.materialize import build_graph
from repositioner.models.registry import fit_scorer
from repositioner.schemas import assert_no_orphans, validate_all

ASD = "MONDO_0005258"


def rows(path, query="SELECT * FROM t"):
    con = connect()
    con.execute(f"CREATE VIEW t AS SELECT * FROM {read_parquet(path)}")
    cursor = con.execute(query)
    columns = [c[0] for c in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


@pytest.fixture(scope="module")
def context(settings):
    return EvalContext.create(settings)


@pytest.fixture(scope="module")
def entry(context):
    return run_entry(context, ["A0", "A1", "A2", "S0", "S1", "S3"], groups=["ASD"])


@pytest.fixture(scope="module")
def success(context, settings):
    return run_success(context, ["A0", "A1", "S0", "S1", "S3"], settings.eval.success_cohorts[0], network_stratum="all")


@pytest.fixture(scope="module")
def release(settings):
    from repositioner.serve.release import build_release

    return build_release(settings, "test-1", groups=["ASD", "Rett", "FragileX", "ADHD"])


@pytest.fixture(scope="module")
def client(release):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from repositioner.serve.api import create_app

    return TestClient(create_app(release))


class TestContracts:
    def test_all_tables_conform(self, settings):
        assert validate_all(settings) == []

    def test_no_orphan_edges(self, settings):
        assert assert_no_orphans(settings) == []


class TestIngestAndIdentity:
    def test_stereoisomers_share_an_entity(self, settings):
        drugs = {r["name"]: r for r in rows(settings.paths.staged("opentargets", "26.09") / "drugs.parquet")}
        assert drugs["METHYLPHENIDATE"]["pharm_entity"] == drugs["DEXMETHYLPHENIDATE"]["pharm_entity"]
        assert drugs["METHYLPHENIDATE"]["parent_id"] != drugs["DEXMETHYLPHENIDATE"]["parent_id"]

    def test_salt_takes_its_parent(self, settings):
        drugs = {r["name"]: r for r in rows(settings.paths.staged("opentargets", "26.09") / "drugs.parquet")}
        assert drugs["RISPERIDONE HYDROCHLORIDE"]["parent_id"] == "CHEMBL85"
        assert drugs["RISPERIDONE HYDROCHLORIDE"]["pharm_entity"] == drugs["RISPERIDONE"]["pharm_entity"]

    def test_only_string_channels_survive(self, settings):
        links = rows(settings.paths.staged("string", "12.5") / "links.parquet")
        scores = sorted(round(r["score"], 3) for r in links)
        # SLC6A4 and G0 have text mining of 999 but weak experimental and database scores, so they are dropped.
        assert len(links) == 4
        assert "textmining" not in links[0]
        assert min(scores) >= 0.4


class TestResolution:
    def mentions(self, settings):
        return rows(settings.paths.resolved / "drug_mentions.parquet")

    def by_name(self, settings, name):
        return [r for r in self.mentions(settings) if r["mention"] == name]

    def test_dose_and_form_are_cleaned(self, settings):
        row = self.by_name(settings, "Risperidone 2 mg tablets")[0]
        assert row["parent_id"] == "CHEMBL85" and row["tier"] == "cleaned"

    def test_research_code_resolves_through_curation(self, settings):
        row = self.by_name(settings, "ZX008 0.2 or 0.8 mg/kg/day")[0]
        assert row["parent_id"] == "CHEMBL87493" and row["tier"] == "manual"

    def test_ambiguous_key_never_auto_links(self, settings):
        row = self.by_name(settings, "sharedbrand")[0]
        assert row["status"] == "ambiguous" and row["parent_id"] is None

    def test_non_drug_gets_its_own_class(self, settings):
        assert self.by_name(settings, "blood samples")[0]["status"] == "non_drug"

    def test_combination_splits(self, settings):
        found = self.by_name(settings, "Methylphenidate 18 mg + PSYCHDRUG0")
        assert {r["parent_id"] for r in found} == {"CHEMBL796", "CHEMBL3000"}
        assert {r["tier"] for r in found} == {"combination"}

    def test_comparator_role_is_recorded(self, settings):
        assert self.by_name(settings, "ONCODRUG0")[0]["role"] in ("experimental", "comparator")
        comparator = [r for r in self.mentions(settings) if r["mention"] == "Dexmethylphenidate"][0]
        assert comparator["role"] == "comparator"
        assert comparator["pharm_entity"] == "DUGOZIWVEXMGBE"

    def test_review_queue_lists_hard_strings(self, settings):
        queue = rows(settings.paths.resolved / "review_queue_drugs.parquet")
        assert ("sharedbrand", "ambiguous") in {(r["mention"], r["reason"]) for r in queue}

    def test_condition_maps_by_whole_string(self, settings):
        links = rows(settings.paths.resolved / "condition_links.parquet")
        autistic = {r["disease_id"] for r in links if r["condition"] == "Autistic Disorder"}
        assert autistic == {"MONDO_0005260"}

    def test_unknown_condition_goes_to_review(self, settings):
        queue = rows(settings.paths.resolved / "review_queue_conditions.parquet")
        assert "dravet syndrome" in {r["condition"] for r in queue}

    def test_ndd_beside_a_cancer_is_the_population(self, settings):
        roles = rows(settings.paths.resolved / "condition_roles.parquet")
        by_disease = {
            r["disease_id"]: r
            for r in roles
            if "MONDO_0008608" in {x["disease_id"] for x in roles if x["nct_id"] == r["nct_id"]}
        }
        assert by_disease["MONDO_0008608"]["condition_role"] == "population"
        assert by_disease["MONDO_0004967"]["condition_role"] == "target"

    def test_symptom_domains_are_tagged(self, settings):
        roles = rows(settings.paths.resolved / "condition_roles.parquet")
        links = rows(settings.paths.resolved / "drug_mentions.parquet")
        nct = next(r["nct_id"] for r in links if r["mention"] == "Risperidone 2 mg tablets")
        domains = next(r["symptom_domains"] for r in roles if r["nct_id"] == nct)
        assert "irritability" in domains and "tics" not in domains

    def test_crosscheck_with_open_targets(self, settings):
        from repositioner.resolve.drugs import crosscheck_open_targets

        result = crosscheck_open_targets(settings)
        assert result["agree"] > 0 and 0 < result["agree_share_of_resolved"] <= 1


class TestEvidence:
    def evidence(self, settings):
        return rows(settings.paths.trials / "trial_evidence.parquet")

    def test_open_targets_only_trials_are_marked(self, settings):
        row = next(r for r in self.evidence(settings) if r["nct_id"] == "NCT99999999")
        assert row["role"] == "unknown" and row["date_basis"] == "start_date" and row["outcome"] == "unknown"

    def test_completed_trial_outcome_is_unknown(self, settings):
        completed = [
            r for r in self.evidence(settings) if r["overall_status"] == "COMPLETED" and r["outcome_source"] == "none"
        ]
        assert completed and {r["outcome"] for r in completed} == {"unknown"}

    def test_stop_reason_becomes_a_dated_outcome(self, settings):
        row = next(r for r in self.evidence(settings) if r["why_stopped"] == "Lack of efficacy")
        assert row["outcome"] == "negative" and row["outcome_date"] == date(2019, 6, 1)

    def test_posted_results(self, settings):
        outcomes = {r["outcome"] for r in self.evidence(settings) if r["outcome_source"] == "posted_results"}
        assert outcomes == {"positive", "negative"}

    def test_curated_failure_overrides_the_registry(self, settings):
        oxytocin = [r for r in self.evidence(settings) if r["parent_id"] == "CHEMBL395429" and r["disease_id"] == ASD]
        assert oxytocin and oxytocin[0]["outcome"] == "negative" and oxytocin[0]["outcome_source"] == "curated"
        assert oxytocin[0]["outcome_date"] == date(2021, 10, 14)

    def test_labels_need_a_regulator(self, settings):
        labels = {
            (r["pharm_entity"], r["disease_id"]): r for r in rows(settings.paths.labels / "global_labels.parquet")
        }
        drugs = {r["name"]: r["pharm_entity"] for r in rows(settings.paths.biology / "drug_entities.parquet")}
        oxytocin = labels[(drugs["OXYTOCIN"], ASD)]
        assert oxytocin["approved"] is False and oxytocin["any_approval_record"] is True
        assert labels[(drugs["RISPERIDONE"], ASD)]["approved"] is True

    def test_truth_keeps_only_resolved_rows(self, settings):
        truth = rows(settings.paths.labels / "ndd_truth.parquet")
        assert {r["drug_name"] for r in truth} >= {"RISPERIDONE", "OXYTOCIN"}

    def test_bad_truth_rows_are_rejected(self, settings, tmp_path):
        import shutil

        from repositioner.config import Settings
        from repositioner.trials.truth import TruthTableError, build_truth

        curation = tmp_path / "curation"
        shutil.copytree(settings.curation_dir, curation)
        (curation / "ndd_truth.csv").write_text(
            "group,symptom_domain,drug_name,tier,citation,date_first_known,adjudicator,status,comment\n"
            "NotAGroup,x,RISPERIDONE,T9,,,,adjudicated,\n",
            encoding="utf8",
        )
        other = Settings(settings.config_dir, curation, settings.paths.root)
        with pytest.raises(TruthTableError, match="unknown group"):
            build_truth(other)


class TestAsOfGraphs:
    def seeds(self, settings, scope, as_of, mode="fold"):
        graph = build_graph(settings, as_of, "support", scope=scope, mode=mode)
        scorer = fit_scorer("S0", graph, settings)
        values = scorer.seed_scores("ASD")
        symbols = {
            r["gene_id"]: r["symbol"] for r in rows(settings.paths.staged("opentargets", "26.09") / "genes.parquet")
        }
        return {symbols[graph.nodes["gene"][i]] for i in np.flatnonzero(values)}, graph

    def test_future_genes_are_invisible(self, settings, scope):
        seeds, _ = self.seeds(settings, scope, date(2018, 12, 31))
        assert "SCN2A" in seeds and "LATEGENE" not in seeds

    def test_gene_appears_after_its_year(self, settings, scope):
        seeds, _ = self.seeds(settings, scope, date(2021, 12, 31))
        assert "LATEGENE" in seeds

    def test_mid_year_cutoff_does_not_see_that_year(self, settings, scope):
        seeds, _ = self.seeds(settings, scope, date(2021, 6, 30))
        assert "LATEGENE" not in seeds

    def test_undated_evidence_only_in_a_release(self, settings, scope):
        fold, graph = self.seeds(settings, scope, date(2026, 10, 31))
        assert "UNDATED" not in fold
        assert all(entry.n_undated == 0 for entry in graph.provenance)
        release, _ = self.seeds(settings, scope, date(2026, 10, 31), mode="release")
        assert "UNDATED" in release

    def test_clinical_precedence_never_becomes_a_seed(self, settings, scope):
        fold, graph = self.seeds(settings, scope, date(2026, 10, 31), mode="release")
        assert "DRD2" not in fold
        assert "clinical_precedence" not in {entry.source for entry in graph.provenance}

    def test_curated_associations_are_seeds_from_their_date(self, settings, scope):
        graph = build_graph(settings, date(2016, 12, 31), "support", scope=scope)
        scorer = fit_scorer("S0", graph, settings)
        symbols = {
            r["gene_id"]: r["symbol"] for r in rows(settings.paths.staged("opentargets", "26.09") / "genes.parquet")
        }
        fragile = {symbols[graph.nodes["gene"][i]] for i in np.flatnonzero(scorer.seed_scores("FragileX"))}
        assert "FMR1" in fragile
        assert "gencc" in {entry.source for entry in graph.provenance}
        assert "sysndd" in {entry.source for entry in graph.provenance}

    def test_network_version_follows_the_cutoff(self, settings, scope):
        versions = {}
        for as_of in (date(2018, 12, 31), date(2022, 12, 31), date(2026, 10, 31)):
            graph = build_graph(settings, as_of, "support", scope=scope)
            versions[as_of.year] = {
                e.source_version: e.version_fallback for e in graph.provenance if e.source == "string"
            }
        assert versions[2018] == {"11.5": True}
        assert versions[2022] == {"11.5": False}
        assert versions[2026] == {"12.5": False}

    def test_fallback_is_disclosed_as_a_warning(self, settings, scope):
        graph = build_graph(settings, date(2018, 12, 31), "support", scope=scope)
        l5 = next(c for c in graph.meta["leak_checks"] if c["check"] == "L5")
        assert l5["severity"] == "warn" and "string" in l5["detail"]

    def test_mechanism_version_follows_the_cutoff(self, settings, scope):
        drugs = {r["name"]: r["pharm_entity"] for r in rows(settings.paths.biology / "drug_entities.parquet")}
        early = build_graph(settings, date(2023, 1, 31), "support", scope=scope)
        late = build_graph(settings, date(2026, 10, 31), "support", scope=scope)
        assert drugs["LATEDRUG"] not in early.nodes["drug"]
        assert drugs["LATEDRUG"] in late.nodes["drug"]

    def test_attention_sees_only_posted_trials(self, settings, scope):
        drugs = {r["name"]: r["pharm_entity"] for r in rows(settings.paths.biology / "drug_entities.parquet")}
        graph = build_graph(settings, date(2018, 12, 31), "attention", scope=scope)
        scorer = fit_scorer("A1", graph, settings)
        tried = scorer.group_drugs("ASD")
        names = graph.nodes["drug"]
        trial_drugs = {names[i] for i in np.flatnonzero(tried)}
        assert drugs["PSYCHDRUG6"] in trial_drugs
        assert drugs["PSYCHDRUG16"] not in trial_drugs

    def test_outcomes_after_the_cutoff_are_censored(self, settings, scope):
        before = build_graph(settings, date(2015, 12, 31), "attention", scope=scope)
        after = build_graph(settings, date(2022, 12, 31), "attention", scope=scope)
        assert before.meta["max_outcome_date"] <= "2015-12-31"
        assert after.meta["max_outcome_date"] >= "2021-10-14"

    def test_builds_are_deterministic(self, settings, scope):
        first = build_graph(settings, date(2018, 12, 31), "support", scope=scope)
        second = build_graph(settings, date(2018, 12, 31), "support", scope=scope)
        assert first.content_hash == second.content_hash
        assert first.content_hash != build_graph(settings, date(2022, 12, 31), "support", scope=scope).content_hash

    def test_save_and_load_round_trip(self, settings, scope, tmp_path):
        graph = build_graph(settings, date(2018, 12, 31), "support", scope=scope)
        loaded = GraphBundle.load(graph.save(tmp_path))
        assert loaded.nodes == graph.nodes
        assert loaded.compute_hash() == graph.content_hash

    def test_unknown_profile_is_refused(self, settings, scope):
        with pytest.raises(KeyError, match="licence profile"):
            build_graph(settings, date(2018, 12, 31), "support", profile="nonsense", scope=scope)


class TestEvaluation:
    def macro(self, entry, fold, scorer):
        return next(s for s in entry["summaries"] if s["fold"] == fold and s["scorer"] == scorer)

    def test_the_trial_network_beats_popularity(self, entry):
        for fold in ("dev_2015_2016", "dev_2019_2020"):
            assert self.macro(entry, fold, "A1")["macro_ap"] > self.macro(entry, fold, "A0")["macro_ap"]

    def test_flow_also_beats_popularity(self, entry):
        assert (
            self.macro(entry, "dev_2019_2020", "A2")["macro_ap"] > self.macro(entry, "dev_2019_2020", "A0")["macro_ap"]
        )

    def test_positives_match_the_plant(self, entry):
        assert self.macro(entry, "dev_2019_2020", "A1")["positives"] == 5
        # Five planted first trials, two from the earlier ASD series, and the trial with a comparator arm.
        assert self.macro(entry, "dev_2015_2016", "A1")["positives"] == 8

    def test_groups_with_too_few_positives_are_skipped(self, context):
        result = run_entry(context, ["A1"], groups=["Rett"])
        assert result["rows"] == [] and result["skipped"]

    def test_comparison_against_the_floor_is_reported(self, entry):
        assert {c["scorer"] for c in entry["comparisons"]} >= {"A1"}

    def test_report_prints_auroc_with_floor(self, settings, entry):
        text = write_report(settings, entry, "test_E1").read_text(encoding="utf8")
        assert "Macro AUROC" in text and "0.762" in text

    def test_success_pairs_use_regulator_labels(self, context, settings):
        cohort = settings.eval.success_cohorts[0]
        pairs = load_success_pairs(context, cohort)
        assert pairs and all(cohort.first_trial_from <= p["first_year"] <= cohort.first_trial_to for p in pairs)
        assert {p["label"] for p in pairs} == {0, 1}

    def test_genetic_support_enriches_for_approval(self, success):
        rr = success["strata"]["all"]["S0"]["rr_direct"]
        assert rr["rr"] > 2 and rr["low"] > 1

    def test_scores_use_knowledge_from_before_the_first_trial(self, success):
        # Associations in the world are dated 2004 to 2006, so all should be visible by the first trials from 2006.
        supported = [p for p in success["pairs"] if (p["scores"].get("S0") or 0) > 0]
        assert supported

    def test_coverage_analysis_is_present(self, success):
        coverage = success["strata"]["all"]["coverage_without_direct"]
        assert coverage["pairs"] > 0
        assert "gain_over_direct" in success["strata"]["all"]

    def test_success_report_renders(self, settings, success):
        text = write_report(settings, success, "test_E2").read_text(encoding="utf8")
        assert "Within-disease AUROC" in text

    def test_gate_3_decides_from_results(self, settings, success):
        decision = evaluate_g3(settings, success, stratum="all")
        assert decision["status"] in ("pass", "fail")
        assert decision["consequence"]

    def test_gate_3_refuses_a_sealed_cohort(self, settings, success):
        with pytest.raises(ValueError, match="development"):
            evaluate_g3(settings, {**success, "sealed": True})

    def test_truth_uses_adjudicated_rows_by_default(self, context):
        result = run_truth(context, ["A1", "S0"])
        assert {r["name"] for r in result["rows"]} == {"RISPERIDONE", "ARIPIPRAZOLE", "OXYTOCIN", "TROFINETIDE"}
        assert result["seed_truth_included"] is False

    def test_seed_truth_needs_asking_for_and_is_labelled(self, settings, context):
        result = run_truth(context, ["A1"], include_seed=True)
        assert "GRININHIB" in {r["name"] for r in result["rows"]}
        assert "not been adjudicated" in write_report(settings, result, "test_seed").read_text(encoding="utf8")

    def test_truth_pairs_are_hidden_from_the_trial_graph(self, context, settings):
        from repositioner.resolve.dictionary import load_dictionary

        result = run_truth(context, ["A1"])
        risperidone = next(r for r in result["rows"] if r["name"] == "RISPERIDONE")
        # Risperidone's own ASD trial is hidden, and it still has a schizophrenia route, so it ranks well.
        assert risperidone["percentile"] > 0.5
        assert load_dictionary(settings).entity_of("CHEMBL85")[1] == risperidone["drug"]

    def test_the_leak_control_outranks_clean_support(self, context):
        """Positive control: with clinical evidence kept, known drugs look far better than they should."""
        result = run_truth(context, ["S0", "control_overall_with_clinical"])
        by_scorer = {r["scorer"]: r for r in result["rows"] if r["name"] == "RISPERIDONE"}
        assert by_scorer["control_overall_with_clinical"]["percentile"] > by_scorer["S0"]["percentile"]

    def test_selftests_pass(self, context):
        result = run_selftests(context)
        assert result["passed"], result["results"]
        assert {r["test"] for r in result["results"]} >= {
            "planted_disease_leak",
            "planted_clinical_evidence",
            "shuffled_labels_auroc",
        }

    def test_gate_2_reports_each_criterion(self, settings, context, entry, success):
        decision = evaluate_g2(settings, run_selftests(context), entry, success)
        assert decision["gate"] == "G2" and decision["status"] in ("pass", "fail", "incomplete")
        assert any("planted" in c["criterion"] for c in decision["criteria"])

    def test_edge_modes_differ(self, settings, scope):
        drugs = {r["name"]: r["pharm_entity"] for r in rows(settings.paths.biology / "drug_entities.parquet")}
        as_of = date(2018, 12, 31)
        raw = build_graph(settings, as_of, "attention", scope=scope, trial_edge_mode="raw")
        filtered = build_graph(settings, as_of, "attention", scope=scope, trial_edge_mode="role_filtered")
        aware = build_graph(settings, as_of, "attention", scope=scope, trial_edge_mode="outcome_aware")

        def has_edge(graph, drug, disease):
            i, j = graph.index("drug").get(drug), graph.index("disease").get(disease)
            return i is not None and j is not None and graph.relations["drug_disease"][i, j] != 0

        # A comparator-only mention creates an edge only in raw mode.
        assert has_edge(raw, drugs["ONCODRUG0"], ASD)
        assert not has_edge(filtered, drugs["ONCODRUG0"], ASD)
        # A cancer trial in Down syndrome is not evidence about Down syndrome.
        assert has_edge(raw, drugs["ONCODRUG1"], "MONDO_0008608")
        assert not has_edge(filtered, drugs["ONCODRUG1"], "MONDO_0008608")
        # Once a failure is public, outcome-aware mode lowers that edge's weight.
        i, j = aware.index("drug")[drugs["PSYCHDRUG0"]], aware.index("disease")[ASD]
        assert aware.relations["drug_disease"][i, j] == pytest.approx(0.75)

    def test_edge_ablation_table(self, context, settings):
        folds = [f for f in settings.eval.entry_folds if f.name == "dev_2019_2020"]
        result = run_edge_ablation(context, ["A1"], folds)
        assert {row["trial_edge_mode"] for row in result["table"]} == {"raw", "role_filtered", "outcome_aware"}

    def test_entity_evaluation_and_gate_1(self, settings, tmp_path):
        import shutil

        from repositioner.config import Settings

        curation = tmp_path / "curation"
        shutil.copytree(settings.curation_dir, curation)
        (curation / "annotation" / "gold.csv").write_text(
            "kind,sample,mention,annotator_a,annotator_b,gold\n"
            "drug,ndd,Risperidone 2 mg tablets,CHEMBL85,CHEMBL85,CHEMBL85\n"
            "drug,ndd,sharedbrand,none,CHEMBL2001,none\n"
            "drug,global,PSYCHDRUG1,CHEMBL3001,CHEMBL3001,CHEMBL3001\n"
            "condition,ndd,Autistic Disorder,MONDO_0005260,MONDO_0005260,MONDO_0005260\n",
            encoding="utf8",
        )
        other = Settings(settings.config_dir, curation, settings.paths.root)
        result = evaluate_entities(other)
        assert result["scores"]["drug_ndd"]["precision"] == 1.0
        assert result["scores"]["drug_ndd"]["coverage"] == 0.5
        assert result["scores"]["condition_ndd"]["precision"] == 1.0
        decision = evaluate_g1(other, result, None)
        assert decision["status"] == "incomplete"
        assert "arm-role agreement" in decision["missing"]


class TestSealedWindows:
    def test_sealed_fold_needs_unseal(self, settings, tmp_path):
        from repositioner.config import Settings

        fresh = Settings(settings.config_dir, settings.curation_dir, settings.paths.root)
        context = EvalContext(fresh, EvalContext.create(fresh).scope)
        sealed = [fold for fold in fresh.eval.entry_folds if fold.sealed]
        with pytest.raises(SealedWindowError, match="sealed"):
            run_entry(context, ["A1"], folds=sealed, groups=["ASD"])

    def test_unseal_is_logged_and_runs_once(self, settings, tmp_path):
        seal = Seal(settings)
        seal.path = tmp_path / "unseal.jsonl"
        seal.open_window("sealed_x", True, True, "E1")
        assert len(seal.entries()) == 1 and seal.entries()[0]["rerun"] is False
        with pytest.raises(SealedWindowError, match="already unsealed"):
            seal.open_window("sealed_x", True, True, "E1")
        seal.open_window("sealed_x", True, True, "E1", force_rerun=True)
        assert seal.entries()[-1]["rerun"] is True

    def test_development_windows_are_open(self, settings, tmp_path):
        seal = Seal(settings)
        seal.path = tmp_path / "unseal.jsonl"
        seal.open_window("dev", False, False, "E1")
        assert not seal.path.exists()


class TestRelease:
    def candidates(self, client, **params):
        response = client.get("/v1/diseases/ASD/candidates", params={"limit": 200, **params})
        assert response.status_code == 200, response.text
        return response.json()

    def tier_of(self, client, name, **params):
        rows = self.candidates(client, include_caution=True, **params)["candidates"]
        return next(r["support_tier"] for r in rows if r["drug_name"] == name)

    def test_concordant_direct_evidence_is_top_tier(self, client):
        assert self.tier_of(client, "GRINACT") == "S-A"
        assert self.tier_of(client, "CHROMATINOL") == "S-A"

    def test_wrong_direction_goes_to_caution(self, client):
        assert self.tier_of(client, "GRININHIB") == "caution"
        # SCN2A loss of function comes from the curated file.
        assert self.tier_of(client, "SCNBLOCK") == "caution"

    def test_direct_evidence_without_direction_is_the_middle_tier(self, client):
        assert self.tier_of(client, "LATEDRUG") == "S-B"

    def test_no_target_is_not_low_support(self, client):
        assert self.tier_of(client, "NOTARGETDRUG") == "not_assessable"

    def test_network_tier_stays_off_until_gate_3(self, client):
        assert client.get("/v1/meta").json()["network_tier_shipped"] is False
        tiers = {r["support_tier"] for r in self.candidates(client)["candidates"]}
        assert "S-C" not in tiers

    def test_caution_is_hidden_unless_asked_for(self, client):
        names = {r["drug_name"] for r in self.candidates(client)["candidates"]}
        assert "GRININHIB" not in names
        cautions = client.get("/v1/diseases/ASD/cautions").json()["cautions"]
        assert "GRININHIB" in {r["drug_name"] for r in cautions}

    def test_priority_order(self, client):
        rows = self.candidates(client)["candidates"]
        keys = [(r["tier_rank"], r["attention_percentile"]) for r in rows]
        assert keys == sorted(keys)
        assert rows[0]["support_tier"] == "S-A"

    def test_every_response_carries_the_disclaimer_and_date(self, client):
        body = self.candidates(client)
        assert "Not a treatment recommendation" in body["disclaimer"]
        assert body["ctgov_processed"] == "2026-11-03"

    def test_disease_id_maps_to_its_group(self, client):
        assert client.get("/v1/diseases/MONDO_0005260/candidates", params={"limit": 1}).json()["group"] == "ASD"

    def test_unknown_ids_are_404(self, client):
        assert client.get("/v1/diseases/NOPE/candidates").status_code == 404
        assert client.get("/v1/drugs/NOPE/indications").status_code == 404

    def test_drug_lookup_by_id_or_name(self, client):
        by_id = client.get("/v1/drugs/CHEMBL85/indications").json()
        by_name = client.get("/v1/drugs/risperidone/indications").json()
        assert by_id["drug_id"] == by_name["drug_id"]
        assert {row["group"] for row in by_id["indications"]} == {"ASD", "Rett", "FragileX", "ADHD"}

    def test_stereoisomer_ids_reach_the_same_drug(self, client):
        assert (
            client.get("/v1/drugs/CHEMBL827/indications").json()["drug_id"]
            == client.get("/v1/drugs/CHEMBL796/indications").json()["drug_id"]
        )

    def test_card_explains_the_pair(self, client):
        card = client.get("/v1/pairs/GRINACT/ASD").json()["card"]
        assert card["support"]["tier"] == "S-A"
        path = card["support"]["paths"][0]
        assert path["symbol"] == "GRIN2B" and path["direction"] == "concordant" and path["disease_mechanism"] == "LoF"
        assert card["support"]["shared_pathways"] == ["R-HSA-1"]
        assert "Not a treatment recommendation" in card["disclaimer"]
        assert card["provenance"]["ctgov_processed"] == "2026-11-03"

    def test_card_shows_failed_trials_with_reasons(self, client):
        card = client.get("/v1/pairs/PSYCHDRUG22/FragileX").json()["card"]
        assert card["flags"]["evidence_status"] == "tested_and_failed"
        assert card["trials"]["this_disease"][0]["why_stopped"] == "Lack of efficacy"

    def test_card_shows_routes(self, client):
        card = client.get("/v1/pairs/PSYCHDRUG0/ASD").json()["card"]
        assert card["attention"]["routes"]

    def test_uncarded_pair_returns_a_summary(self, client):
        body = client.get("/v1/pairs/ONCODRUG5/ASD").json()
        assert body["card"] is None and body["summary"]["drug_name"] == "ONCODRUG5"

    def test_related_trials_include_failures(self, client):
        trials = client.get("/v1/trials/related", params={"drug_id": "PSYCHDRUG22", "disease_id": "FragileX"}).json()[
            "trials"
        ]
        assert trials[0]["in_group"] is True and trials[0]["outcome"] == "negative"

    def test_filters(self, client):
        assert all(r["support_tier"] == "S-A" for r in self.candidates(client, tier="S-A")["candidates"])
        assert not any(r["tested_in_group"] for r in self.candidates(client, untested_only=True)["candidates"])
        assert all(r["attention_percentile"] <= 0.5 for r in self.candidates(client, attention_max=0.5)["candidates"])
        assert all(r["paediatric_trials"] > 0 for r in self.candidates(client, paediatric_only=True)["candidates"])
        assert client.get("/v1/diseases/ASD/candidates", params={"sort": "nonsense"}).status_code == 422

    def test_overlay_flags(self, client):
        card = client.get("/v1/pairs/RISPERIDONE/ASD").json()["card"]
        assert card["flags"]["serious_warning"] is True
        assert card["flags"]["top_adverse_events"] == ["weight increased"]
        assert card["flags"]["paediatric_trials"] >= 1

    def test_meta_lists_licences_and_modifications(self, client):
        meta = client.get("/v1/meta").json()
        assert meta["attributions"]["chembl"]["share_alike"] is True
        assert "mapped" in meta["modifications"]
        assert meta["disclosures"] == [] or isinstance(meta["disclosures"], list)

    def test_review_packet_is_blinded(self, settings, release, tmp_path):
        from repositioner.evaluate.review import analyze_review, build_review_packet

        counts = build_review_packet(settings, release, tmp_path, per_group=5)
        assert counts["items"] > 0
        header = (tmp_path / "review_packet.csv").read_text(encoding="utf8").splitlines()[0]
        assert "tier" not in header and "arm" not in header
        lines = (tmp_path / "review_key_do_not_share.csv").read_text(encoding="utf8").splitlines()[1:]
        ratings = ["blind_id,reviewer,mechanism,paediatric_feasibility,prior_evidence"]
        for line in lines:
            blind, arm, *_ = line.split(",")
            score = 4 if arm == "candidate" else 2
            ratings.append(f"{blind},r1,{score},{score},{score}")
            ratings.append(f"{blind},r2,{score},{score},{score}")
        (tmp_path / "ratings.csv").write_text("\n".join(ratings) + "\n", encoding="utf8")
        result = analyze_review(tmp_path / "review_key_do_not_share.csv", tmp_path / "ratings.csv")
        assert result["ratings"]["mechanism"]["mean_candidate"] == 4
        assert json.dumps(result)


class TestCli:
    def test_commands_are_wired(self):
        from typer.testing import CliRunner

        from repositioner.cli import app

        runner = CliRunner()
        for arguments in (
            ["--help"],
            ["resolve", "--help"],
            ["evidence", "--help"],
            ["graph", "--help"],
            ["eval", "--help"],
            ["gate", "--help"],
            ["release", "--help"],
            ["review", "--help"],
            ["validate", "--help"],
        ):
            result = runner.invoke(app, arguments)
            assert result.exit_code == 0, result.output

    def test_end_to_end_commands_against_the_world(self, settings, monkeypatch):
        from typer.testing import CliRunner

        from repositioner.cli import app

        monkeypatch.setenv("GR_DATA_ROOT", str(settings.paths.root))
        monkeypatch.setenv("GR_CONFIG_DIR", str(settings.config_dir))
        monkeypatch.setenv("GR_CURATION_DIR", str(settings.curation_dir))
        runner = CliRunner()
        built = runner.invoke(app, ["graph", "build", "--as-of", "2018-12-31", "--axis", "support"])
        assert built.exit_code == 0, built.output
        assert '"hash"' in built.output
        scored = runner.invoke(
            app, ["score", "--scorer", "A1", "--disease", "ASD", "--as-of", "2018-12-31", "--top", "3"]
        )
        assert scored.exit_code == 0, scored.output
        assert "drug_id" in scored.output
        checked = runner.invoke(app, ["validate"])
        assert checked.exit_code == 0, checked.output
        tested = runner.invoke(app, ["eval", "--task", "selftest", "--name", "cli_selftest"])
        assert tested.exit_code == 0, tested.output
        refused = runner.invoke(
            app, ["eval", "--task", "E1", "--fold", "sealed_2021_on", "--scorers", "A1", "--groups", "ASD"]
        )
        assert refused.exit_code != 0
        assert isinstance(refused.exception, SealedWindowError)
        spend = runner.invoke(app, ["resolve", "llm"])
        assert spend.exit_code == 0 and "Pass --yes" in spend.output
