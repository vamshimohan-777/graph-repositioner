"""The heavier optional scorers. These train briefly on the synthetic world, to prove that they run and are sane."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

AS_OF = date(2018, 12, 31)


@pytest.fixture(scope="module")
def support(settings, scope):
    from repositioner.graph.materialize import build_graph

    return build_graph(settings, AS_OF, "support", scope=scope)


@pytest.fixture(scope="module")
def attention(settings, scope):
    from repositioner.graph.materialize import build_graph

    return build_graph(settings, AS_OF, "attention", scope=scope)


def training_pairs(settings, context_cohort=0):
    from repositioner.evaluate.tasks import EvalContext, load_success_pairs

    context = EvalContext.create(settings)
    pairs = load_success_pairs(context, settings.eval.success_cohorts[context_cohort])
    return [(p["drug"], p["disease"], p["label"]) for p in pairs]


@pytest.mark.ml
def test_trial_graph_embedding_runs(settings, attention):
    pytest.importorskip("pykeen")
    from repositioner.models.registry import fit_scorer

    scorer = fit_scorer(
        "A3", attention, settings, {"epochs": 3, "embedding_dim": 16, "batch_size": 256, "device": "cpu"}
    )
    vector = scorer.vector("ASD")
    assert vector.scores.shape == (len(attention.nodes["drug"]),)
    assert np.isfinite(vector.scores).all() and vector.assessable.any()
    assert not scorer.vector("NOT_A_DISEASE").assessable.any()


@pytest.mark.ml
def test_support_embedding_uses_a_path_query_with_no_label_relation(settings, support):
    pytest.importorskip("pykeen")
    from repositioner.models.registry import fit_scorer

    scorer = fit_scorer("S4", support, settings, {"epochs": 3, "embedding_dim": 16, "batch_size": 256, "device": "cpu"})
    relations = set(scorer.factory.relation_to_id)
    assert relations <= {"drug_acts_on_gene", "gene_associated_with_disease", "gene_interacts_with_gene"}
    vector = scorer.vector("ASD")
    assert np.isfinite(vector.scores).all() and vector.assessable.any()


@pytest.mark.ml
def test_support_embedding_refuses_other_models(settings, support):
    pytest.importorskip("pykeen")
    from repositioner.models.registry import fit_scorer

    with pytest.raises(ValueError, match="TransE"):
        fit_scorer("S4", support, settings, {"model": "ComplEx", "epochs": 1})


@pytest.mark.ml
def test_ranker_trains_on_tested_pairs(settings, support):
    pytest.importorskip("lightgbm")
    from repositioner.models.registry import fit_scorer

    pairs = training_pairs(settings)
    scorer = fit_scorer(
        "S6", support, settings, {"components": ["S0", "S3"], "training_pairs": pairs, "n_estimators": 20}
    )
    vector = scorer.vector("MONDO_0900000")
    assert vector.scores.shape == (len(support.nodes["drug"]),)
    assert set(scorer.feature_importance()) == {"S0", "S3"}


@pytest.mark.ml
def test_ranker_needs_both_labels(settings, support):
    pytest.importorskip("lightgbm")
    from repositioner.models.registry import fit_scorer

    with pytest.raises(ValueError, match="both labels"):
        fit_scorer(
            "S6",
            support,
            settings,
            {"components": ["S0"], "training_pairs": [(support.nodes["drug"][0], "MONDO_0900000", 1)]},
        )


@pytest.mark.gnn
def test_gnn_trains_and_separates_training_pairs(settings, support):
    pytest.importorskip("torch_geometric")
    from repositioner.evaluate.metrics import auroc
    from repositioner.models.registry import fit_scorer

    pairs = [(d, x, y) for d, x, y in training_pairs(settings) if d in support.index("drug")]
    scorer = fit_scorer(
        "S5", support, settings, {"training_pairs": pairs, "epochs": 30, "hidden_dim": 16, "device": "cpu"}
    )
    scores, labels = [], []
    for drug, disease, label in pairs:
        vector = scorer.vector(disease)
        scores.append(vector.scores[support.index("drug")[drug]])
        labels.append(bool(label))
    assert auroc(np.array(labels), np.array(scores)) > 0.6


@pytest.mark.gnn
def test_gnn_must_be_trained_before_scoring(settings, support):
    pytest.importorskip("torch_geometric")
    from repositioner.models.registry import fit_scorer

    scorer = fit_scorer("S5", support, settings, {"device": "cpu"})
    with pytest.raises(RuntimeError, match="trained"):
        scorer.vector("ASD")


@pytest.mark.chem
def test_cns_estimate_ranks_a_small_lipophilic_molecule_above_a_large_polar_one():
    pytest.importorskip("rdkit")
    from repositioner.overlay.flags import cns_estimate

    caffeine_like = cns_estimate("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    big_polar = cns_estimate("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1OC2OC(CO)C(O)C(O)C2O")
    assert caffeine_like["score"] > big_polar["score"]
    assert "no pKa" in caffeine_like["basis"]
    assert cns_estimate("not a smiles") is None
    assert cns_estimate(None) is None


@pytest.mark.chem
def test_drug_similarity_edges(settings):
    pytest.importorskip("rdkit")
    from repositioner.graph.ledger import build_drug_similarity

    # Every drug in the world shares one SMILES, so all pairs are identical.
    assert build_drug_similarity(settings, threshold=0.9) > 0


@pytest.mark.serve
def test_ui_runs_against_a_release(settings, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from repositioner.config import repo_root
    from repositioner.serve.release import build_release

    path = build_release(settings, "test-ui", groups=["ASD"])
    monkeypatch.setenv("GR_RELEASE", str(path))
    app = AppTest.from_file(str(repo_root() / "src" / "repositioner" / "serve" / "ui.py"), default_timeout=60).run()
    assert not app.exception
    assert any("Not a treatment recommendation" in warning.value for warning in app.warning)


@pytest.mark.serve
def test_ui_reports_a_missing_release(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from repositioner.config import repo_root

    monkeypatch.setenv("GR_RELEASE", "does-not-exist.duckdb")
    app = AppTest.from_file(str(repo_root() / "src" / "repositioner" / "serve" / "ui.py"), default_timeout=30).run()
    assert not app.exception and app.error
