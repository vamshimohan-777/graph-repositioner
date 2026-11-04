"""Stop text, serious events, trial text scorers, pair training, sensitivity sources, direction and worksheets."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

AS_OF = date(2018, 12, 31)


class TestStopText:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Terminated due to safety concerns", "safety_stop"),
            ("Not due to safety concerns", None),
            ("Business decision; not related to safety", "administrative_stop"),
            ("Sponsor decision, no safety issues", "administrative_stop"),
            ("lack of efficacy", "negative"),
            ("Futility analysis at interim", "negative"),
            ("Slow enrollment", "administrative_stop"),
            ("no funding", "administrative_stop"),
            ("Lack of funding and side effects", "safety_stop"),
            ("The study did not meet its primary endpoint", "negative"),
            ("Not due to lack of efficacy or safety", None),
            ("Terminated by sponsor, not because of safety or efficacy", "administrative_stop"),
            ("No safety concerns; drug supply ended", "administrative_stop"),
            ("No SAE, but futility", "negative"),
            ("study halted prematurely", None),
            ("Data and Safety Monitoring Board recommended stopping for futility", "negative"),
            ("Did not meet the primary efficacy endpoint. The safety profile was consistent", "negative"),
            ("", None),
            (None, None),
        ],
    )
    def test_reader(self, text, expected):
        from repositioner.trials.text import classify_why_stopped

        assert classify_why_stopped(text) == expected

    def test_outcome_uses_stop_text_only_after_open_targets_and_only_for_a_stopped_trial(self):
        from repositioner.trials.outcome import trial_outcome

        updated = date(2020, 1, 1)
        assert trial_outcome([], None, [], "TERMINATED", None, updated, None, "safety_stop") == (
            "safety_stop",
            "stop_text",
            updated,
        )
        # Open Targets' category outranks our reading of the text.
        assert trial_outcome([], None, ["Negative"], "TERMINATED", None, updated, None, "safety_stop")[1] == (
            "stop_reason"
        )
        # A completed trial keeps its unknown outcome, whatever text is present.
        assert trial_outcome([], None, [], "COMPLETED", None, updated, None, "safety_stop")[0] == "unknown"
        # With no class from the text a stopped trial stays administrative.
        assert trial_outcome([], None, [], "TERMINATED", None, updated, None, None)[1] == "status_only"

    def test_agreement_report_runs(self, settings):
        from repositioner.trials.text import stop_text_agreement

        report = stop_text_agreement(settings)
        assert "trials_with_both" in report and "per_class" in report


class TestSeriousEvents:
    def test_counts_sum_across_every_arm(self):
        from repositioner.ingest.ctgov import parse_study

        study = {
            "protocolSection": {"identificationModule": {"nctId": "NCT00000001"}},
            "resultsSection": {
                "adverseEventsModule": {
                    "seriousEvents": [
                        {
                            "term": "Seizure",
                            "organSystem": "Nervous system disorders",
                            "stats": [
                                {"groupId": "EG000", "numAffected": 2, "numAtRisk": 30},
                                {"groupId": "EG001", "numAffected": 1, "numAtRisk": 31},
                            ],
                        },
                        {"term": "Rash", "stats": [{"groupId": "EG000"}]},
                    ]
                }
            },
        }
        rows = parse_study(study)["serious_events"]
        assert rows[0] == {
            "nct_id": "NCT00000001",
            "term": "Seizure",
            "organ_system": "Nervous system disorders",
            "num_affected": 3,
            "num_at_risk": 61,
        }
        assert rows[1]["num_affected"] == 0 and rows[1]["num_at_risk"] == 0

    def test_a_study_with_no_results_has_no_events(self):
        from repositioner.ingest.ctgov import parse_study

        study = {"protocolSection": {"identificationModule": {"nctId": "NCT00000002"}}}
        assert parse_study(study)["serious_events"] == []

    def test_overlay_says_events_are_not_attributed_to_the_drug(self, settings, scope):
        from repositioner.overlay.flags import Overlay

        flags = Overlay(settings, scope).flags("UNKNOWN_DRUG")
        assert "all arms" in flags["trial_serious_events"]["note"]
        assert flags["trial_serious_events"]["events"] == []


@pytest.fixture(scope="module")
def text_index(settings):
    from repositioner.trials.text import build_text_index

    return build_text_index(settings)


@pytest.fixture(scope="module")
def attention(settings, scope):
    from repositioner.graph.materialize import build_graph

    return build_graph(settings, AS_OF, "attention", scope=scope)


@pytest.fixture(scope="module")
def support(settings, scope):
    from repositioner.graph.materialize import build_graph

    return build_graph(settings, AS_OF, "support", scope=scope)


def _hash_encoder(texts: list[str]) -> np.ndarray:
    """A stand-in for a sentence model: repeatable, normalised vectors with no download."""
    from repositioner.trials.text import tokenize

    vectors = np.zeros((len(texts), 32), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in tokenize(text):
            vectors[i, sum(token.encode()) % 32] += 1.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class TestTextIndex:
    def test_index_covers_the_evidence_trials(self, settings, text_index):
        from repositioner.dbutil import connect, read_parquet
        from repositioner.trials.text import text_paths

        paths = text_paths(settings)
        documents = connect().execute(f"SELECT count(*) FROM {read_parquet(paths['docs'])}").fetchone()[0]
        assert documents == text_index["documents"] > 0
        matrix = sp.load_npz(paths["counts"])
        vocabulary = json.loads(paths["vocab"].read_text(encoding="utf8"))
        assert matrix.shape == (documents, len(vocabulary))
        assert "test" in vocabulary or len(vocabulary) > 0

    def test_tokenizer_drops_boilerplate(self):
        from repositioner.trials.text import tokenize

        assert tokenize("A randomized placebo-controlled STUDY of Risperidone in autism") == [
            "placebo-controlled",
            "risperidone",
            "autism",
        ]


class TestTrialTextScorer:
    def test_scores_are_cosine_similarities(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer

        vector = fit_scorer("A4", attention, settings).vector("ASD")
        assert vector.scores.shape == (len(attention.nodes["drug"]),)
        assert vector.assessable.any()
        assert (vector.scores >= -1e-9).all() and (vector.scores <= 1 + 1e-9).all()

    def test_unknown_disease_is_not_assessable(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer

        assert not fit_scorer("A4", attention, settings).vector("NOT_A_DISEASE").assessable.any()

    def test_later_documents_cannot_change_a_score(self, settings, scope, text_index, tmp_path, monkeypatch):
        """Scramble every document posted after the cutoff. Scores at the cutoff must not move at all."""
        from repositioner import models
        from repositioner.dbutil import connect, read_parquet
        from repositioner.graph.materialize import build_graph
        from repositioner.models.registry import fit_scorer
        from repositioner.trials.text import text_paths

        cutoff = date(2012, 12, 31)
        graph = build_graph(settings, cutoff, "attention", scope=scope)
        before = fit_scorer("A4", graph, settings).vector("ASD").scores

        paths = text_paths(settings)
        later = [
            row[0]
            for row in connect()
            .execute(f"SELECT doc FROM {read_parquet(paths['docs'])} WHERE first_posted > DATE '{cutoff.isoformat()}'")
            .fetchall()
        ]
        assert later, "the world must have documents after the cutoff for this test to mean anything"
        counts = sp.load_npz(paths["counts"]).tolil()
        rng = np.random.default_rng(3)
        for doc in later:
            counts[doc, rng.integers(0, counts.shape[1], 5)] = 50.0
        scrambled = tmp_path / "counts.npz"
        sp.save_npz(scrambled, counts.tocsr())
        changed = {**paths, "counts": scrambled}
        monkeypatch.setattr(models.text, "text_paths", lambda _settings: changed)
        after = fit_scorer("A4", graph, settings).vector("ASD").scores
        assert np.array_equal(before, after)

    def test_a_document_touching_a_hidden_group_is_dropped_whole(self, settings, scope, text_index):
        from repositioner.graph.bundle import Holdout
        from repositioner.graph.materialize import build_graph
        from repositioner.models.registry import fit_scorer

        full = fit_scorer("A4", build_graph(settings, AS_OF, "attention", scope=scope), settings)
        hidden_graph = build_graph(settings, AS_OF, "attention", Holdout(groups=frozenset({"ASD"})), scope=scope)
        hidden = fit_scorer("A4", hidden_graph, settings)
        assert hidden.drug_docs.sum() < full.drug_docs.sum()
        assert not hidden.vector("ASD").assessable.any()

    def test_strict_variant_reads_only_unedited_records(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer

        strict = fit_scorer("A4S", attention, settings)
        full = fit_scorer("A4", attention, settings)
        assert strict.config["strict_unchanged"] is True
        assert strict.doc_vectors.shape[0] <= full.doc_vectors.shape[0]

    def test_embedding_backend_runs_from_its_cache(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer
        from repositioner.trials.text import embed_documents, text_paths

        result = embed_documents(settings, encoder=_hash_encoder)
        assert result["documents"] == text_index["documents"]
        vector = fit_scorer("A4E", attention, settings).vector("ASD")
        assert vector.assessable.any() and np.isfinite(vector.scores).all()
        text_paths(settings)["embeddings"].unlink()

    def test_missing_embeddings_are_a_clear_error(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer

        with pytest.raises(FileNotFoundError, match="gr evidence embed"):
            fit_scorer("A4E", attention, settings)

    def test_rank_sum_stays_on_the_attention_axis(self, settings, attention, text_index):
        from repositioner.models.registry import fit_scorer, make_scorer
        from repositioner.models.text import RankSumAttention

        with pytest.raises(ValueError, match="attention axis"):
            RankSumAttention([make_scorer("S0", settings)])
        vector = fit_scorer("A5", attention, settings).vector("ASD")
        assert ((vector.scores >= 0) & (vector.scores <= 1)).all()

    def test_support_ranker_refuses_text_features(self, settings):
        from repositioner.models.fusion import SupportRanker
        from repositioner.models.registry import make_scorer

        with pytest.raises(ValueError, match="attention"):
            SupportRanker([make_scorer("A4", settings)])


class TestTextAblation:
    def test_decision_follows_the_stated_rule(self, settings, text_index):
        from repositioner.evaluate.tasks import EvalContext, run_text_ablation

        result = run_text_ablation(EvalContext.create(settings))
        decision = result["decision"]
        evidence = decision["evidence"]
        assert result["task"] == "TXT"
        assert decision["keep_text"] == any(row["low"] > 0 for row in evidence)
        assert "snapshot" in result["disclosure"]
        assert {row["against"] for row in result["pooled_comparisons"]} == {"A0", "A1"}

    def test_it_refuses_a_sealed_window(self, settings):
        from repositioner.evaluate.tasks import EvalContext, run_text_ablation

        sealed = [fold for fold in settings.eval.entry_folds if fold.sealed]
        with pytest.raises(ValueError, match="sealed"):
            run_text_ablation(EvalContext.create(settings), folds=sealed)

    def test_report_states_the_decision(self, settings, text_index):
        from repositioner.evaluate.report import write_report
        from repositioner.evaluate.tasks import EvalContext, run_text_ablation

        path = write_report(settings, run_text_ablation(EvalContext.create(settings)), "TXT_test")
        text = path.read_text(encoding="utf8")
        assert "Decision:" in text and "snapshot" in text


class TestPairTraining:
    def test_training_pairs_are_earlier_and_never_ndd(self, settings, scope):
        from repositioner.evaluate.tasks import EvalContext, _labelled_pairs, training_pairs

        context = EvalContext.create(settings)
        pairs = training_pairs(context, 2013)
        ndd = {member for group in scope.groups for member in scope.closure(group)}
        years = {(pair["drug"], pair["disease"]): pair["first_year"] for pair in _labelled_pairs(context)}
        assert pairs, "the world must have training pairs"
        for drug, disease, _ in pairs:
            assert disease not in ndd
            assert years[(drug, disease)] < 2013

    def test_including_ndd_is_a_choice_the_caller_must_make(self, settings):
        from repositioner.evaluate.tasks import EvalContext, training_pairs

        context = EvalContext.create(settings)
        assert len(training_pairs(context, 2030, exclude_ndd=False)) >= len(training_pairs(context, 2030))

    def test_success_pairs_are_copies(self, settings):
        from repositioner.evaluate.tasks import EvalContext, load_success_pairs

        context = EvalContext.create(settings)
        cohort = next(item for item in settings.eval.success_cohorts if not item.sealed)
        first = load_success_pairs(context, cohort)
        first[0]["scores"] = {"S0": 1.0}
        assert "scores" not in load_success_pairs(context, cohort)[0]

    @pytest.mark.ml
    def test_ranker_runs_in_the_entry_task_with_pairs_it_got_from_the_harness(self, settings):
        pytest.importorskip("lightgbm")
        from repositioner.evaluate.tasks import EvalContext, run_entry

        fold = next(item for item in settings.eval.entry_folds if item.name == "dev_2019_2020")
        result = run_entry(
            EvalContext.create(settings),
            ["A0", "S0", "S6"],
            folds=[fold],
            overrides={"S6": {"components": ["S0", "S3"], "n_estimators": 10}},
        )
        assert any(row["scorer"] == "S6" for row in result["rows"])

    @pytest.mark.ml
    def test_ranker_runs_in_the_success_task_and_discloses_its_labels(self, settings):
        pytest.importorskip("lightgbm")
        from repositioner.evaluate.tasks import EvalContext, run_success

        cohort = next(item for item in settings.eval.success_cohorts if not item.sealed)
        result = run_success(
            EvalContext.create(settings),
            ["S0", "S3", "S6"],
            cohort,
            overrides={"S6": {"components": ["S0", "S3"], "n_estimators": 10}},
        )
        assert "S6" in result["scorers_not_run"] or any("S6" in pair["scores"] for pair in result["pairs"])
        assert "current release" in result["training_label_disclosure"]


@pytest.fixture()
def small_graph():
    """Two drugs, two genes and one disease, where one gene pair has edges of two relation types."""
    from repositioner.graph.bundle import GraphBundle, Holdout

    relations = {
        "drug_gene_tier": sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]])),
        "gene_disease": sp.csr_matrix(np.array([[0.9], [0.8]])),
        "gene_gene:string_physical": sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]])),
    }
    return GraphBundle(
        as_of=AS_OF,
        axis="support",
        profile="commercial_safe",
        mode="fold",
        holdout=Holdout(),
        nodes={"drug": ["D0", "D1"], "gene": ["G0", "G1"], "disease": ["X"]},
        relations=relations,
        groups={},
        meta={"seed_threshold": 0.5},
    )


@pytest.mark.gnn
class TestNeighbourSampler:
    def _scorer(self, graph, **config):
        pytest.importorskip("torch_geometric")
        from repositioner.models.gnn import RelationalGNN

        scorer = RelationalGNN({"device": "cpu", "hidden_dim": 8, **config})
        scorer.fit(graph)
        return scorer

    def test_two_relation_types_between_one_pair_stay_separate(self, small_graph):
        scorer = self._scorer(small_graph)
        kinds = set(scorer.in_kinds.tolist())
        assert kinds <= set(range(6))
        assert kinds >= {4, 5}

    def test_sampled_edges_are_real_edges_and_stay_within_the_fanout(self, settings, support):
        pytest.importorskip("torch_geometric")
        scorer = self._scorer(support)
        rng = np.random.default_rng(1)
        seeds = np.array([0, 1, scorer.offset["disease"]])
        nodes, source, target, kind, positions = scorer._sample_subgraph(seeds, [3, 3], rng)
        assert (nodes[positions] == seeds).all()
        real = set(
            zip(
                scorer.edge_index[0].numpy().tolist(),
                scorer.edge_index[1].numpy().tolist(),
                scorer.edge_type.numpy().tolist(),
                strict=True,
            )
        )
        for a, b, c in zip(nodes[source].tolist(), nodes[target].tolist(), kind.tolist(), strict=True):
            assert (a, b, c) in real
        counts = np.bincount(target, minlength=len(nodes))
        assert counts.max() <= 6, "at most fanout edges per node per layer, across two layers"

    def test_a_node_with_no_edges_gives_an_empty_sample(self, small_graph):
        scorer = self._scorer(small_graph)
        scorer.in_ptr = np.zeros_like(scorer.in_ptr)
        nodes, source, _, _, positions = scorer._sample_subgraph(np.array([0]), [2, 2], np.random.default_rng(0))
        assert nodes.tolist() == [0] and len(source) == 0 and positions.tolist() == [0]


def _write_gene_list(settings, name: str, symbols: list[str], published: str, group: str = "ASD") -> None:
    directory = settings.curation_dir / "frozen_gene_lists"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.csv").write_text("gene_symbol\n" + "\n".join(symbols) + "\n", encoding="utf8")
    path = settings.config_dir / "gene_sets.yaml"
    path.write_text(
        f"gene_sets:\n  {name}:\n    group: {group}\n    file: {name}.csv\n    published: {published}\n"
        "    citation: test\n",
        encoding="utf8",
    )


@pytest.fixture(scope="module")
def sensitivity_world(tmp_path_factory):
    """Its own world, because these tests add curation files and manual sources."""
    from repositioner.graph.ledger import build_ledger
    from repositioner.ingest.sensitivity import build_sensitivity_associations
    from tests.fixtures.world import run_pipeline, write_world

    root = tmp_path_factory.mktemp("sensitivity")
    settings, handles = write_world(root)
    run_pipeline(settings, handles["trials_path"])
    _write_gene_list(settings, "testlist", ["SCN2A", "GRIN2B", "NOT_A_GENE"], "2016-06-01")
    raw = settings.paths.raw("sfari", "manual")
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "sfari_genes.csv").write_text(
        "status,gene-symbol,gene-name,gene-score,syndromic\n"
        "9,CHD8,chromodomain,1,0\n"
        "9,SHANK3,shank,,1\n"
        "9,NOT_A_GENE,x,1,0\n"
        "9,DRD2,weak,4,0\n",
        encoding="utf8",
    )
    result = build_sensitivity_associations(settings)
    build_ledger(settings)
    return settings, result


class TestSensitivitySources:
    def test_unknown_symbols_are_reported_rather_than_lost(self, sensitivity_world):
        _, result = sensitivity_world
        assert result["symbols_not_found"]["frozen_testlist"] == ["NOT_A_GENE"]

    def test_a_primary_graph_ignores_every_sensitivity_source(self, sensitivity_world):
        from repositioner.graph.materialize import build_graph

        settings, _ = sensitivity_world
        graph = build_graph(settings, date(2026, 11, 1), "support", mode="release")
        assert not {entry.source for entry in graph.provenance} & {"sfari", "frozen_testlist"}

    def test_a_frozen_list_needs_a_cutoff_after_publication(self, sensitivity_world):
        from repositioner.graph.materialize import build_graph
        from repositioner.models.registry import make_scorer

        settings, _ = sensitivity_world
        early = build_graph(settings, date(2014, 12, 31), "support", seed_sources=["frozen_testlist"])
        late = build_graph(settings, date(2018, 12, 31), "support", seed_sources=["frozen_testlist"])
        assert early.relations["gene_disease"].nnz == 0
        assert late.relations["gene_disease"].nnz > 0
        scorer = make_scorer("S0", settings)
        scorer.fit(late)
        assert np.count_nonzero(scorer.seed_scores("ASD")) == 2

    def test_commercial_profile_refuses_sfari_even_when_asked(self, sensitivity_world):
        from repositioner.graph.materialize import build_graph

        settings, _ = sensitivity_world
        graph = build_graph(settings, date(2026, 11, 1), "support", mode="release", seed_sources=["sfari"])
        assert graph.relations["gene_disease"].nnz == 0

    def test_academic_profile_adds_sfari_to_its_seeds(self, sensitivity_world):
        from repositioner.graph.materialize import build_graph

        settings, _ = sensitivity_world
        graph = build_graph(settings, date(2026, 11, 1), "support", profile="academic", mode="release")
        assert "sfari" in {entry.source for entry in graph.provenance}

    def test_sfari_rows_have_no_date_so_a_fold_excludes_them(self, sensitivity_world):
        from repositioner.dbutil import connect, read_parquet

        settings, _ = sensitivity_world
        table = read_parquet(settings.paths.biology / "gene_disease_sensitivity.parquet")
        rows = connect().execute(f"SELECT DISTINCT year, score FROM {table} WHERE source = 'sfari'").fetchall()
        assert rows and all(year is None for year, _ in rows)
        assert {score for _, score in rows} == {1.0}, "score 4 is below the bar; syndromic counts as score 1"

    def test_disgenet_drops_literature_rows(self, sensitivity_world, tmp_path):
        from repositioner.ingest.sensitivity import load_disgenet

        settings, _ = sensitivity_world
        path = tmp_path / "gda.tsv"
        path.write_text(
            "geneSymbol\tdiseaseId\tscore\tsource\tYearInitial\n"
            "SCN2A\tUMLS_C0000001\t0.9\tCURATED\t2010\n"
            "SCN2A\tUMLS_C0000001\t0.9\tBEFREE\t2010\n"
            "SCN2A\tUMLS_C0000001\t0.1\tCURATED\t2010\n",
            encoding="utf8",
        )
        settings_umls = {"C0000001": "MONDO_0005258"}
        import repositioner.ingest.sensitivity as module

        original = module._umls_map
        module._umls_map = lambda _settings, _version=None: settings_umls
        try:
            rows = load_disgenet(settings, path)
        finally:
            module._umls_map = original
        assert [(row["disease_id"], row["year"], row["licence_tag"]) for row in rows] == [
            ("MONDO_0005258", 2010, "disgenet")
        ]

    def test_frozen_list_comparison_reports_overlap_and_folds(self, sensitivity_world):
        from repositioner.evaluate.tasks import EvalContext, run_frozen_lists

        settings, _ = sensitivity_world
        folds = [fold for fold in settings.eval.entry_folds if not fold.sealed]
        result = run_frozen_lists(EvalContext.create(settings), folds)
        assert result["rows"][0]["list"] == "testlist" and result["rows"][0]["genes"] == 3
        statuses = {row["fold"]: row["status"] for row in result["folds"]}
        assert statuses["dev_2015_2016"] == "published after this cutoff"
        assert statuses["dev_2017_2018"] == "run"


class TestRobustness:
    def test_every_part_runs_or_says_why_not(self, settings):
        from repositioner.evaluate.report import write_report
        from repositioner.evaluate.tasks import EvalContext, run_robustness

        result = run_robustness(EvalContext.create(settings))
        assert set(result["network_swap"]) == {"string_physical", "curated"}
        assert result["frozen_lists"]["status"] in ("run", "skipped")
        assert result["academic_profile"]["status"] == "skipped"
        assert "SFARI" in result["academic_profile"]["reason"]
        assert result["drug_class_holdouts"]["status"] in ("run", "skipped")
        assert result["strata_by_kind"]
        path = write_report(settings, result, "robustness_test")
        assert "Network swap" in path.read_text(encoding="utf8")

    def test_it_refuses_sealed_windows(self, settings):
        from repositioner.evaluate.tasks import EvalContext, run_robustness

        context = EvalContext.create(settings)
        sealed_fold = [fold for fold in settings.eval.entry_folds if fold.sealed]
        with pytest.raises(ValueError, match="sealed"):
            run_robustness(context, folds=sealed_fold)
        sealed_cohort = next(item for item in settings.eval.success_cohorts if item.sealed)
        with pytest.raises(ValueError, match="sealed"):
            run_robustness(context, cohort=sealed_cohort)


class TestDirectionEvidence:
    def test_summary_treats_both_directions_as_mixed(self):
        from repositioner.biology.direction import _summarise

        assert _summarise({"LoF"}) == "LoF"
        assert _summarise({"LoF", "GoF"}) == "mixed"
        assert _summarise({"other"}) == "unknown"

    def test_every_source_that_spoke_is_named_and_curated_still_wins(self, tmp_path_factory):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from repositioner.biology.direction import build_direction
        from repositioner.dbutil import connect, read_parquet
        from tests.fixtures.world import run_pipeline, write_world

        root = tmp_path_factory.mktemp("direction")
        settings, handles = write_world(root)
        run_pipeline(settings, handles["trials_path"])
        staged = settings.paths.staged("opentargets", settings.current_version("opentargets"))
        genes = dict(
            connect().execute(f"SELECT symbol, gene_id FROM {read_parquet(staged / 'genes.parquet')}").fetchall()
        )
        rows = [
            {
                "gene_id": genes["GRIN2B"],
                "disease_id": "MONDO_0005258",
                "direction_on_target": "LoF",
                "source": "orphanet",
            },
            {"gene_id": genes["GRIN2B"], "disease_id": "MONDO_0005258", "direction_on_target": "LoF", "source": "eva"},
            {"gene_id": genes["CHD8"], "disease_id": "MONDO_0005258", "direction_on_target": "LoF", "source": "eva"},
            {
                "gene_id": genes["CHD8"],
                "disease_id": "MONDO_0005258",
                "direction_on_target": "GoF",
                "source": "orphanet",
            },
            # The curated file already gives SCN2A in ASD, so this computed row must not appear.
            {"gene_id": genes["SCN2A"], "disease_id": "MONDO_0005258", "direction_on_target": "GoF", "source": "eva"},
        ]
        pq.write_table(pa.Table.from_pylist(rows), staged / "direction_evidence.parquet")
        result = build_direction(settings)
        table = read_parquet(settings.paths.biology / "gene_direction.parquet")
        found = {
            (gene, source): mechanism
            for gene, source, mechanism in connect()
            .execute(f"""SELECT gene_id, source, mechanism FROM {table} WHERE scope = 'ASD'""")
            .fetchall()
        }
        assert found[(genes["GRIN2B"], "eva+orphanet")] == "LoF"
        assert found[(genes["CHD8"], "eva+orphanet")] == "mixed"
        assert found[(genes["SCN2A"], "curated")] == "LoF"
        assert not any(gene == genes["SCN2A"] and source != "curated" for gene, source in found)
        assert result["computed_mixed"] >= 1 and result["computed_rows_by_source"]["eva"] >= 2

    def test_opentargets_stage_gathers_direction_from_every_table_that_has_it(self, settings):
        from repositioner.dbutil import connect, read_parquet

        staged = settings.paths.staged("opentargets", settings.current_version("opentargets"))
        rows = (
            connect()
            .execute(f"SELECT DISTINCT source FROM {read_parquet(staged / 'direction_evidence.parquet')}")
            .fetchall()
        )
        assert ("gene2phenotype",) in rows


class TestWorksheets:
    def test_direction_worksheet_lists_only_signed_seed_targets(self, settings):
        from repositioner.resolve.worksheets import direction_worksheet

        result = direction_worksheet(settings)
        rows = list(csv.DictReader(Path(result["file"]).open(encoding="utf8", newline="")))
        assert rows and {row["status"] for row in rows} == {""}, "a worksheet never records a decision"
        assert all(int(row["direct_drugs"]) > 0 for row in rows)

    def test_truth_worksheet_suggests_but_never_adjudicates(self, settings):
        from repositioner.resolve.worksheets import truth_worksheet

        before = (settings.curation_dir / "ndd_truth.csv").read_text(encoding="utf8")
        result = truth_worksheet(settings)
        rows = list(csv.DictReader(Path(result["file"]).open(encoding="utf8", newline="")))
        assert {row["adjudicator"] for row in rows} == {""}
        assert any(row["drug_name"] == "GRININHIB" and row["in_truth_file"] == "True" for row in rows)
        assert not any(row["drug_name"] == "RISPERIDONE" and row["in_truth_file"] == "True" for row in rows)
        assert (settings.curation_dir / "ndd_truth.csv").read_text(encoding="utf8") == before

    def test_role_sample_is_readable_by_the_entity_evaluation(self, settings, tmp_path):
        from repositioner.resolve.drugs import draw_annotation_sample

        path = tmp_path / "role.csv"
        assert draw_annotation_sample(settings, "role", 5, 5, path) > 0
        rows = list(csv.DictReader(path.open(encoding="utf8", newline="")))
        assert rows[0]["kind"] == "role" and ":" in rows[0]["mention"] and rows[0]["gold"] == ""


class TestEdgeSemantics:
    def test_every_mode_answers_the_same_question(self, settings):
        from repositioner.evaluate.tasks import EvalContext, run_edge_ablation

        folds = [fold for fold in settings.eval.entry_folds if fold.name == "dev_2019_2020"]
        result = run_edge_ablation(EvalContext.create(settings), ["A1"], folds)
        rows = {
            mode: {(row["group"], row["candidates"], row["positives"]) for row in details["rows"]}
            for mode, details in result["details"].items()
        }
        assert rows["raw"] == rows["role_filtered"] == rows["outcome_aware"]
        assert {row["against"] for row in result["comparisons"]} == {"raw", "role_filtered"}
        assert "_arrays" not in result["details"]["raw"]


class TestLongWindow:
    def test_an_overlapping_window_is_reported_but_never_pooled(self, settings):
        from repositioner.evaluate.tasks import EvalContext, run_entry

        development = [fold for fold in settings.eval.entry_folds if not fold.sealed]
        assert [fold.name for fold in development if not fold.pooled] == ["dev_long_2015_2020"]
        result = run_entry(EvalContext.create(settings), ["A0", "A1"], folds=development, keep_arrays=True)
        poolable = [fold.name for fold in development if fold.pooled]
        pooled_positives = sum(
            int(labels.sum()) for name in poolable for labels, _ in result["_arrays"][name].get("A0", [])
        )
        counted = sum(row["positives"] for row in result["rows"] if row["scorer"] == "A0" and row["fold"] in poolable)
        assert pooled_positives == counted
        assert all(row["fold"] == "all_folds" for row in result["pooled_comparisons"])


class TestDirectionDisclosure:
    def test_h5_counts_only_pairs_with_direct_support(self):
        from repositioner.evaluate.tasks import _direction_test

        pairs = [
            {"scores": {"S0": 0.9}, "direction": "concordant", "label": 1},
            {"scores": {"S0": 0.9}, "direction": "concordant", "label": 1},
            {"scores": {"S0": 0.9}, "direction": "concordant", "label": 0},
            {"scores": {"S0": 0.9}, "direction": "discordant", "label": 1},
            {"scores": {"S0": 0.9}, "direction": "discordant", "label": 0},
            {"scores": {"S0": 0.9}, "direction": "discordant", "label": 0},
            {"scores": {"S0": 0.9}, "label": 0},
            {"scores": {"S0": 0.0}, "direction": "concordant", "label": 1},
        ]
        result = _direction_test(pairs)
        assert result["direct_pairs"] == 7
        assert result["by_direction"]["concordant"] == {"pairs": 3, "approved": 2}
        assert result["by_direction"]["unknown"] == {"pairs": 1, "approved": 0}
        assert result["concordant_vs_discordant"]["rr"] == pytest.approx(2.0)

    def test_success_report_carries_the_direction_test(self, settings):
        from repositioner.evaluate.report import write_report
        from repositioner.evaluate.tasks import EvalContext, run_success

        cohort = next(item for item in settings.eval.success_cohorts if not item.sealed)
        result = run_success(EvalContext.create(settings), ["S0", "S1"], cohort)
        assert "direction_test" in result["strata"]["all"]
        text = write_report(settings, result, "E2_direction_test").read_text(encoding="utf8")
        assert "Direction among pairs" in text

    def test_a_support_path_names_its_mechanism_source(self, settings, support):
        from repositioner.models.registry import fit_scorer

        scorer = fit_scorer("S1", support, settings)
        _, _, paths = scorer.classify("ASD")
        found = [path for rows in paths for path in rows if path["disease_mechanism"]]
        assert found and all(path["mechanism_source"] for path in found)

    def test_the_release_says_how_little_direction_is_confirmed(self, settings):
        from repositioner.serve.release import _direction_disclosure

        note = _direction_disclosure(settings)[0]
        assert "adjudicated by a person" in note and "gain of function" in note


class TestGatesMatchThePlan:
    @staticmethod
    def _success(**coverage):
        return {
            "sealed": False,
            "strata": {
                "neuro_psychiatric": {
                    "coverage_without_direct": {
                        "pairs": 100,
                        **{name: {"top_decile": {"rr": rr, "low": low}} for name, (rr, low) in coverage.items()},
                    },
                    "gain_over_direct": {},
                }
            },
        }

    def test_gate_3_is_not_decided_by_a_scorer_the_plan_does_not_name(self, settings):
        from repositioner.evaluate.gates import evaluate_g3

        decision = evaluate_g3(settings, self._success(S3=(1.1, 0.7), S6=(1.8, 1.2)))
        assert decision["status"] == "fail"
        assert decision["passing_scorers"] == []
        assert [row["scorer"] for row in decision["not_counted"]] == ["S6"]
        assert decision["not_counted"][0]["coverage_pass"] is True

    def test_gate_3_passes_on_a_named_scorer(self, settings):
        from repositioner.evaluate.gates import evaluate_g3

        assert evaluate_g3(settings, self._success(S4=(1.8, 1.2)))["status"] == "pass"

    def test_a_failed_check_outranks_a_missing_one(self):
        from repositioner.evaluate.gates import _criterion, _decide

        decision = _decide("G", [_criterion("a", 1, 2, False), _criterion("b", None, 2, None)])
        assert decision["status"] == "fail" and decision["missing"] == ["b"]

    def test_gate_2_waits_for_a_person_on_the_truth_tables(self, settings):
        from repositioner.evaluate.gates import evaluate_g2

        criteria = evaluate_g2(settings, {}, None, None)["criteria"]
        truth = next(row for row in criteria if "truth tables" in row["criterion"])
        assert truth["passed"] is None and " of " in truth["value"]

    def test_the_positive_control_looks_too_good_and_is_flagged(self, settings):
        from repositioner.evaluate.report import write_report
        from repositioner.evaluate.tasks import EvalContext, run_positive_control

        result = run_positive_control(EvalContext.create(settings))
        assert "control_overall_with_clinical" in result["audit_flags"]
        assert "clinical_precedence" in result["audit_flags"]["control_overall_with_clinical"]
        assert "Flagged by the leak audit" in write_report(settings, result, "CONTROL_test").read_text(encoding="utf8")

    def test_a_clean_scorer_is_not_flagged(self, settings, support):
        from repositioner.evaluate.leakage import check_scorer
        from repositioner.models.registry import fit_scorer

        assert check_scorer(fit_scorer("S0", support, settings), settings).passed

    def test_pilot_replication_uses_the_pilots_definitions(self, settings):
        from repositioner.evaluate.report import write_report
        from repositioner.evaluate.tasks import EvalContext, run_pilot_replication

        result = run_pilot_replication(EvalContext.create(settings))
        assert result["task"] == "PILOT" and "raw edges" in result["definitions"]
        assert "Pilot replication" in write_report(settings, result, "PILOT_test").read_text(encoding="utf8")
