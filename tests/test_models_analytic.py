"""Scorers on tiny hand-built graphs, checked against values worked out by hand."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import scipy.sparse as sp

from repositioner.graph.bundle import GraphBundle, Holdout
from repositioner.models.attention import IndicationFlow, Popularity, TrialNetworkCF
from repositioner.models.base import max_by_row
from repositioner.models.support import DirectionGated, DirectSupport, NetworkProximity, PathwayOverlap, Propagation


def attention_graph() -> GraphBundle:
    """Drugs d0-d3 across diseases: G (target), R (similar), X (dissimilar).

    d0: G (2010) and R (2005). d1: R (2008). d2: X (2009). d3: G (2011) and X (2012).
    """
    matrix = sp.csr_matrix(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]], dtype=float))
    years = sp.csr_matrix(np.array([[2010, 2005, 0], [0, 2008, 0], [0, 0, 2009], [2011, 0, 2012]], dtype=float))
    return GraphBundle(
        as_of=date(2015, 12, 31),
        axis="attention",
        profile="commercial_safe",
        mode="fold",
        holdout=Holdout(),
        nodes={"drug": ["d0", "d1", "d2", "d3"], "disease": ["G", "R", "X"]},
        relations={"drug_disease": matrix, "drug_disease_first_year": years},
        groups={"GROUP": frozenset({"G"})},
    )


def flow_graph() -> GraphBundle:
    """d0 and d1 went R then G. d2 is only in R. d3 and d4 are only in X. d5 went G (2011) then X (2012)."""
    years = np.array(
        [[2010, 2005, 0], [2011, 2006, 0], [0, 2007, 0], [0, 0, 2005], [0, 0, 2006], [2011, 0, 2012]], dtype=float
    )
    return GraphBundle(
        as_of=date(2015, 12, 31),
        axis="attention",
        profile="commercial_safe",
        mode="fold",
        holdout=Holdout(),
        nodes={"drug": ["d0", "d1", "d2", "d3", "d4", "d5"], "disease": ["G", "R", "X"]},
        relations={
            "drug_disease": sp.csr_matrix((years > 0).astype(float)),
            "drug_disease_first_year": sp.csr_matrix(years),
        },
        groups={"GROUP": frozenset({"G"})},
    )


def support_graph() -> GraphBundle:
    """Genes g0-g3 form a path g0-g1-g2-g3. Seed for disease D is g0.

    d0 targets g0 as an inhibitor. d1 targets g0 as an activator. d2 targets g1. d3 targets g3. d4 has no target.
    """
    tier = sp.csr_matrix(
        (np.ones(4), ([0, 1, 2, 3], [0, 0, 1, 3])),
        shape=(5, 4),
    )
    sign = sp.csr_matrix((np.array([-1.0, 1.0, -1.0]), ([0, 1, 2], [0, 0, 1])), shape=(5, 4))
    gene_disease = sp.csr_matrix((np.array([0.8, 0.3]), ([0, 2], [0, 0])), shape=(4, 2))
    network = sp.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=float))
    return GraphBundle(
        as_of=date(2015, 12, 31),
        axis="support",
        profile="commercial_safe",
        mode="fold",
        holdout=Holdout(),
        nodes={
            "drug": ["d0", "d1", "d2", "d3", "d4"],
            "gene": ["g0", "g1", "g2", "g3"],
            "disease": ["D", "E"],
            "pathway": ["p0", "p1"],
            "phenotype": [],
        },
        relations={
            "drug_gene_tier": tier,
            "drug_gene_sign": sign,
            "gene_disease": gene_disease,
            "gene_gene:string_physical": network,
            "gene_pathway": sp.csr_matrix((np.ones(2), ([0, 3], [0, 1])), shape=(4, 2)),
            "disease_phenotype": sp.csr_matrix((2, 0)),
            "disease_parent": sp.csr_matrix((2, 2)),
        },
        groups={"GROUP": frozenset({"D"})},
        tables={
            "direction": [
                {"gene_id": "g0", "scope": "GROUP", "mechanism": "LoF", "source": "curated", "status": "adjudicated"}
            ]
        },
        meta={"seed_threshold": 0.5},
    )


class TestMaxByRow:
    def test_values_and_empty_rows(self):
        matrix = sp.csr_matrix(np.array([[1, 0, 1], [0, 0, 0], [0, 1, 0]], dtype=float))
        assert max_by_row(matrix, np.array([1.0, 5.0, 3.0]), -1).tolist() == [3.0, -1.0, 5.0]


class TestAttention:
    def test_popularity_excludes_the_target_disease(self):
        scorer = Popularity()
        scorer.fit(attention_graph())
        assert scorer.vector("GROUP").scores.tolist() == [1.0, 1.0, 1.0, 1.0]
        assert scorer.vector("R").scores.tolist() == [1.0, 0.0, 1.0, 2.0]

    def test_cf_by_hand(self):
        scorer = TrialNetworkCF()
        scorer.fit(attention_graph())
        # Group G has drugs {d0, d3}. R has {d0, d1}: overlap 1, so 1 / sqrt(2 * 2) = 0.5.
        # X has {d2, d3}: overlap 1, also 0.5. G's own column never counts.
        assert scorer.similarities("GROUP").tolist() == pytest.approx([0.0, 0.5, 0.5])
        scores = scorer.vector("GROUP").scores
        assert scores.tolist() == pytest.approx([0.5, 0.5, 0.5, 0.5])

    def test_cf_with_no_drugs_in_the_group_scores_nothing(self):
        scorer = TrialNetworkCF()
        scorer.fit(attention_graph())
        assert scorer.vector("UNKNOWN_DISEASE").scores.tolist() == [0.0, 0.0, 0.0, 0.0]

    def test_cf_explains_with_routes(self):
        scorer = TrialNetworkCF()
        scorer.fit(attention_graph())
        routes = scorer.routes("GROUP", "d1")
        assert routes == [{"via": "R", "weight": 0.5}]

    def test_flow_only_counts_earlier_diseases(self):
        scorer = IndicationFlow()
        scorer.fit(flow_graph())
        weights = scorer.route_weights("GROUP")
        # Two of R's three drugs reached G later, above the base rate of one in two. X's only link to G runs the wrong
        # way in time, and G's own column never counts.
        assert weights[1] == pytest.approx(np.log((2 + 1) / (1.5 + 1)))
        assert weights[2] == 0
        assert weights[0] == 0

    def test_flow_scores_drugs_through_routes(self):
        scorer = IndicationFlow()
        scorer.fit(flow_graph())
        scores = scorer.vector("GROUP").scores
        # d2 went through R, the route that leads to G. d3 went only through X, which does not.
        assert scores[2] > scores[3]

    def test_flow_explains_with_routes(self):
        scorer = IndicationFlow()
        scorer.fit(flow_graph())
        assert [route["via"] for route in scorer.routes("GROUP", "d2")] == ["R"]
        assert scorer.routes("GROUP", "d3") == []


class TestSupport:
    def test_direct_support_uses_the_threshold(self):
        scorer = DirectSupport()
        scorer.fit(support_graph())
        vector = scorer.vector("GROUP")
        # g2 scores 0.3, below the 0.5 threshold, so only g0 is a seed.
        assert vector.scores.tolist() == [0.8, 0.8, 0.0, 0.0, 0.0]
        assert vector.assessable.tolist() == [True, True, True, True, False]

    def test_direction_gate(self):
        scorer = DirectionGated()
        scorer.fit(support_graph())
        direction, scores, paths = scorer.classify("GROUP")
        # g0 causes disease by loss of function: an inhibitor is discordant, an activator is concordant.
        assert direction[0] == "discordant" and scores[0] == 0.0
        assert direction[1] == "concordant" and scores[1] == pytest.approx(0.8)
        assert paths[1][0]["gene"] == "g0" and paths[1][0]["disease_mechanism"] == "LoF"
        assert direction[2] == "unknown"

    def test_generic_scope_is_the_fallback(self):
        graph = support_graph()
        graph.tables["direction"] = [
            {
                "gene_id": "g0",
                "scope": "NDD_generic",
                "mechanism": "GoF",
                "source": "gene2phenotype",
                "status": "computed",
            }
        ]
        scorer = DirectionGated()
        scorer.fit(graph)
        direction, _, _ = scorer.classify("GROUP")
        assert direction[0] == "concordant" and direction[1] == "discordant"

    def test_curated_outranks_computed(self):
        graph = support_graph()
        graph.tables["direction"] = [
            {"gene_id": "g0", "scope": "GROUP", "mechanism": "GoF", "source": "gene2phenotype", "status": "computed"},
            {"gene_id": "g0", "scope": "GROUP", "mechanism": "LoF", "source": "curated", "status": "adjudicated"},
        ]
        scorer = DirectionGated()
        scorer.fit(graph)
        assert scorer.mechanism_of("GROUP", 0) == "LoF"

    def test_walk_matches_the_linear_solution(self):
        scorer = Propagation({"restart": 0.5, "iterations": 200})
        scorer.fit(support_graph())
        seeds = np.array([1.0, 0, 0, 0])
        walk = scorer._walk(seeds)
        # At convergence p = r * s + (1 - r) * W p, so p = r * inverse(I - (1 - r) W) * s.
        transition = scorer.transition.toarray()
        exact = 0.5 * np.linalg.solve(np.eye(4) - 0.5 * transition, seeds)
        assert walk == pytest.approx(exact, abs=1e-9)
        assert walk.sum() == pytest.approx(1.0)

    def test_propagation_prefers_closer_targets(self):
        scorer = Propagation({"small_seed": {"min_seeds": 1}})
        scorer.fit(support_graph())
        vector = scorer.vector("GROUP")
        # d2 targets g1, next to the seed. d3 targets g3, at the far end.
        assert vector.scores[2] > vector.scores[3]
        assert not vector.assessable[4]

    def test_propagation_without_seeds_is_not_assessable(self):
        scorer = Propagation({"small_seed": {"min_seeds": 1}})
        scorer.fit(support_graph())
        assert not scorer.vector("E").assessable.any()

    def test_proximity_prefers_closer_targets(self):
        scorer = NetworkProximity({"null_samples": 50, "degree_bins": 2, "small_seed": {"min_seeds": 1}})
        scorer.fit(support_graph())
        vector = scorer.vector("GROUP")
        assert vector.scores[0] > vector.scores[3]

    def test_proximity_is_reproducible(self):
        first = NetworkProximity({"null_samples": 20, "degree_bins": 2, "small_seed": {"min_seeds": 1}})
        second = NetworkProximity({"null_samples": 20, "degree_bins": 2, "small_seed": {"min_seeds": 1}})
        first.fit(support_graph())
        second.fit(support_graph())
        assert first.vector("GROUP").scores.tolist() == second.vector("GROUP").scores.tolist()

    def test_shared_pathways(self):
        scorer = PathwayOverlap()
        scorer.fit(support_graph())
        assert scorer.shared("GROUP", "d0") == ["p0"]
        assert scorer.shared("GROUP", "d3") == []

    def test_score_table_marks_unknown_drugs(self):
        scorer = DirectSupport()
        scorer.fit(support_graph())
        table = scorer.score(["GROUP"], ["d0", "never_seen"])
        rows = {row["drug_id"]: row for row in table.to_dicts()}
        assert rows["d0"]["score"] == pytest.approx(0.8)
        assert rows["never_seen"]["assessable"] is False
        assert rows["never_seen"]["score"] is None or np.isnan(rows["never_seen"]["score"])

    def test_wrong_axis_is_refused(self):
        with pytest.raises(ValueError, match="attention"):
            Popularity().fit(support_graph())
