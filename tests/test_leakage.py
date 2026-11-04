"""Leak tests L1 to L10. Each one plants the leak it is meant to catch."""

from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta

import pytest
import scipy.sparse as sp

from repositioner.evaluate.leakage import LeakageError, assert_graph_clean, check_graph, check_labels, check_universe
from repositioner.graph.bundle import Holdout, ProvenanceEntry
from repositioner.graph.ledger import LABEL, TRIAL_DERIVED
from repositioner.graph.materialize import GraphBuildError, _check_axis_classes, build_graph

AS_OF = date(2018, 12, 31)
ASD_ROOT = "MONDO_0005258"
ASD_SIBLING = "MONDO_0005260"
ASD_CHILD = "MONDO_0100001"


def failures(graph, settings, scope):
    return {result.check for result in check_graph(graph, settings, scope) if not result.passed}


def add_disease_node(graph, disease):
    tampered = deepcopy(graph)
    tampered.nodes["disease"] = [*tampered.nodes["disease"], disease]
    tampered._index = {}
    matrix = tampered.relations["drug_disease"]
    tampered.relations["drug_disease"] = sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], 1))]).tocsr()
    return tampered


def drug_id(settings, name):
    from repositioner.resolve.dictionary import load_dictionary
    from repositioner.resolve.normalize import norm_basic

    return load_dictionary(settings).lookup(norm_basic(name))[1]


class TestHoldoutClosure:
    def test_clean_build_passes(self, settings, scope):
        graph = build_graph(settings, AS_OF, "attention", scope=scope)
        assert failures(graph, settings, scope) == set()

    def test_holdout_closes_over_descendants_and_siblings(self, settings, scope):
        graph = build_graph(settings, date(2024, 1, 1), "attention", Holdout(groups=frozenset({"ASD"})), scope=scope)
        diseases = set(graph.nodes["disease"])
        assert not diseases & {ASD_ROOT, ASD_SIBLING, ASD_CHILD}
        assert failures(graph, settings, scope) == set()

    def test_group_closure_includes_all_members(self, scope):
        assert scope.closure("ASD") >= {ASD_ROOT, ASD_SIBLING, ASD_CHILD}

    def test_holding_out_one_disease_includes_its_descendants(self, settings, scope):
        graph = build_graph(
            settings, date(2024, 1, 1), "attention", Holdout(diseases=frozenset({ASD_ROOT})), scope=scope
        )
        assert not set(graph.nodes["disease"]) & {ASD_ROOT, ASD_CHILD}

    def test_holding_out_a_drug_hides_its_stereoisomer(self, settings, scope):
        entity = drug_id(settings, "METHYLPHENIDATE")
        full = build_graph(settings, date(2024, 1, 1), "attention", scope=scope)
        assert entity in full.nodes["drug"]
        # Asking to hide the stereoisomer by its own ChEMBL ID must hide the shared entity.
        graph = build_graph(
            settings, date(2024, 1, 1), "attention", Holdout(drugs=frozenset({"CHEMBL827"})), scope=scope
        )
        assert entity not in graph.nodes["drug"]
        assert failures(graph, settings, scope) == set()

    def test_pair_holdout_hides_only_that_pair(self, settings, scope):
        entity = drug_id(settings, "RISPERIDONE")
        graph = build_graph(
            settings, date(2024, 1, 1), "attention", Holdout(pairs=frozenset({(entity, "ASD")})), scope=scope
        )
        i = graph.index("drug")[entity]
        assert graph.relations["drug_disease"][i, graph.index("disease")[ASD_ROOT]] == 0
        assert graph.relations["drug_disease"][i, graph.index("disease")["MONDO_0005090"]] != 0
        assert failures(graph, settings, scope) == set()


class TestPlantedLeaks:
    def test_l1_held_out_pair_edge(self, settings, scope):
        entity = drug_id(settings, "RISPERIDONE")
        graph = build_graph(
            settings, date(2024, 1, 1), "attention", Holdout(pairs=frozenset({(entity, "ASD")})), scope=scope
        )
        tampered = deepcopy(graph)
        matrix = tampered.relations["drug_disease"].tolil()
        matrix[tampered.index("drug")[entity], tampered.index("disease")[ASD_ROOT]] = 1.0
        tampered.relations["drug_disease"] = matrix.tocsr()
        assert "L1" in failures(tampered, settings, scope)

    def test_l2_sibling_disease(self, settings, scope):
        graph = build_graph(settings, date(2024, 1, 1), "attention", Holdout(groups=frozenset({"ASD"})), scope=scope)
        assert "L2" in failures(add_disease_node(graph, ASD_SIBLING), settings, scope)

    def test_l3_recycled_trial_evidence(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        tampered = deepcopy(graph)
        tampered.provenance.append(
            ProvenanceEntry("gene_disease", "clinical_precedence", "x", TRIAL_DERIVED, "opentargets", 1, None)
        )
        assert "L3" in failures(tampered, settings, scope)
        tampered = deepcopy(graph)
        tampered.relations["drug_disease"] = sp.csr_matrix((1, 1))
        assert "L3" in failures(tampered, settings, scope)

    def test_l4_literature_source(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        tampered = deepcopy(graph)
        tampered.provenance.append(
            ProvenanceEntry("gene_disease", "europepmc", "x", "independent", "opentargets", 1, None)
        )
        assert "L4" in failures(tampered, settings, scope)

    def test_l4_text_mining_channel(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        changed = deepcopy(settings)
        changed.graph.networks.string_channels = ["experimental", "textmining"]
        assert "L4" in failures(graph, changed, scope)

    def test_l5_future_biology(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        tampered = deepcopy(graph)
        future = (AS_OF + timedelta(days=1)).isoformat()
        tampered.provenance.append(
            ProvenanceEntry("gene_disease", "gene2phenotype", "x", "independent", "opentargets", 1, future)
        )
        assert "L5" in failures(tampered, settings, scope)

    def test_l5_undated_biology_in_a_fold(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        tampered = deepcopy(graph)
        tampered.provenance.append(
            ProvenanceEntry("gene_disease", "orphanet", "x", "independent", "opentargets", 1, None, n_undated=1)
        )
        assert "L5" in failures(tampered, settings, scope)

    def test_l5_future_trial(self, settings, scope):
        graph = build_graph(settings, AS_OF, "attention", scope=scope)
        tampered = deepcopy(graph)
        tampered.provenance[0].max_valid_from = (AS_OF + timedelta(days=30)).isoformat()
        assert "L5" in failures(tampered, settings, scope)

    def test_l5_fallback_not_permitted(self, settings, scope):
        changed = deepcopy(settings)
        changed.graph.as_of.version_fallback_allowed = []
        with pytest.raises(GraphBuildError, match="may not fall back"):
            build_graph(changed, AS_OF, "support", scope=scope)

    def test_l7_held_out_drug(self, settings, scope):
        entity = drug_id(settings, "RISPERIDONE")
        graph = build_graph(settings, AS_OF, "attention", scope=scope)
        tampered = deepcopy(graph)
        tampered.holdout = Holdout(drugs=frozenset({entity}))
        assert "L7" in failures(tampered, settings, scope)

    def test_l8_future_outcome(self, settings, scope):
        graph = build_graph(settings, AS_OF, "attention", scope=scope)
        tampered = deepcopy(graph)
        tampered.meta["max_outcome_date"] = (AS_OF + timedelta(days=1)).isoformat()
        assert "L8" in failures(tampered, settings, scope)

    def test_builds_raise_on_a_failed_check(self, settings, scope):
        graph = build_graph(settings, AS_OF, "attention", Holdout(groups=frozenset({"ASD"})), scope=scope)
        with pytest.raises(LeakageError, match="L2"):
            assert_graph_clean(add_disease_node(graph, ASD_ROOT), settings, scope)


class TestAxisRefusal:
    def test_support_refuses_trial_and_label_classes(self):
        with pytest.raises(GraphBuildError):
            _check_axis_classes("support", {"independent", TRIAL_DERIVED})
        with pytest.raises(GraphBuildError):
            _check_axis_classes("support", {LABEL})

    def test_attention_refuses_labels(self):
        with pytest.raises(GraphBuildError):
            _check_axis_classes("attention", {TRIAL_DERIVED, LABEL})

    def test_clean_classes_pass(self):
        _check_axis_classes("support", {"independent", "structure"})
        _check_axis_classes("attention", {TRIAL_DERIVED, "structure"})

    def test_support_graph_has_no_trial_relations(self, settings, scope):
        graph = build_graph(settings, AS_OF, "support", scope=scope)
        assert not [name for name in graph.relations if name.startswith("drug_disease")]

    def test_ranker_refuses_attention_features(self, settings):
        from repositioner.models.attention import TrialNetworkCF
        from repositioner.models.fusion import SupportRanker

        with pytest.raises(ValueError, match="attention features"):
            SupportRanker([TrialNetworkCF()])


class TestLabelAndUniverseChecks:
    def test_l6_labels(self, settings):
        assert check_labels(["FDA", "DailyMed", "curation"], settings).passed
        assert not check_labels(["FDA", "ATC"], settings).passed
        assert not check_labels(["ClinicalTrials.gov"], settings).passed

    def test_l9_universe(self):
        first_seen = {"a": date(2010, 1, 1), "b": date(2020, 1, 1)}
        assert check_universe(["a"], first_seen, date(2015, 1, 1)).passed
        assert not check_universe(["a", "b"], first_seen, date(2015, 1, 1)).passed
        assert not check_universe(["never"], first_seen, date(2015, 1, 1)).passed
