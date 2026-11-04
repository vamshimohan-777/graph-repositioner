"""Named scorers, the leakage control, and support tier assignment."""

from __future__ import annotations

from typing import Any

import numpy as np

from repositioner.biology.direction import CONCORDANT, DISCORDANT
from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, sql_list
from repositioner.graph.bundle import GraphBundle
from repositioner.models.attention import IndicationFlow, Popularity, TrialNetworkCF
from repositioner.models.base import BaseScorer, ScoreVector, max_by_row
from repositioner.models.support import (
    MIXED_ACTION,
    DirectionGated,
    DirectSupport,
    NetworkProximity,
    PathwayOverlap,
    Propagation,
)

TIER_S_A = "S-A"
TIER_S_B = "S-B"
TIER_S_C = "S-C"
TIER_LOW = "low"
TIER_CAUTION = "caution"
TIER_NOT_ASSESSABLE = "not_assessable"


class LeakyOverallControl(BaseScorer):
    """A positive control for the leakage audit: scores by Open Targets evidence including clinical precedence.

    This scorer must look strong on leaky metrics, and the harness must flag it. It reads trial-derived evidence on
    purpose, so it can never appear in a release or a gate decision.
    """

    name = "control_overall_with_clinical"
    axis = "support"
    is_control = True

    def __init__(self, settings: Settings, config: dict | None = None) -> None:
        super().__init__(config)
        self.settings = settings

    def _prepare(self) -> None:
        assert self.graph is not None
        self.tier = self.graph.relations["drug_gene_tier"].tocsr()
        table = read_parquet(self.settings.paths.biology / "gene_disease_open_targets.parquet")
        sources = [
            *self.settings.graph.association.seed_sources,
            *self.settings.graph.association.trial_derived_sources,
        ]
        self.evidence_sources = sources
        self.scores: dict[str, dict[int, float]] = {}
        gene_index = self.graph.index("gene")
        for gene, disease, score in (
            connect()
            .execute(
                f"SELECT gene_id, disease_id, max(score) FROM {table} WHERE source IN {sql_list(sources)} GROUP BY 1, 2"
            )
            .fetchall()
        ):
            position = gene_index.get(gene)
            if position is not None:
                self.scores.setdefault(disease, {})[position] = max(
                    self.scores.get(disease, {}).get(position, 0.0), score
                )

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        values = np.zeros(self.tier.shape[1], dtype=np.float64)
        for member in self.graph.members(disease):
            for gene, score in self.scores.get(member, {}).items():
                values[gene] = max(values[gene], score)
        return ScoreVector(max_by_row(self.tier, values), np.diff(self.tier.indptr) > 0)


def _small_seed(settings: Settings) -> dict[str, Any]:
    return settings.graph.small_seed.model_dump()


def make_scorer(name: str, settings: Settings, overrides: dict[str, Any] | None = None) -> BaseScorer:
    """Create a scorer by ID, with settings from configs/models.yaml."""
    models = settings.models
    support = models.get("support", {})
    direct_tiers = settings.graph.targets.direct_support_tiers
    network = {"network": support.get("network", "string_physical"), "small_seed": _small_seed(settings)}
    extra = overrides or {}
    match name:
        case "A0":
            return Popularity(extra)
        case "A1":
            return TrialNetworkCF({**models.get("attention", {}).get("cf", {}), **extra})
        case "A2":
            return IndicationFlow({**models.get("attention", {}).get("flow", {}), **extra})
        case "A3":
            from repositioner.models.kge import TrialGraphEmbedding

            return TrialGraphEmbedding({**models.get("attention", {}).get("kge", {}), **extra})
        case "A4" | "A4E" | "A4S":
            from repositioner.models.text import TrialTextSimilarity

            variant = {
                "A4": {"backend": "tfidf"},
                "A4E": {"backend": "embedding"},
                "A4S": {"backend": "tfidf", "strict_unchanged": True},
            }[name]
            return TrialTextSimilarity(settings, {**variant, "name": name, **extra})
        case "A5" | "A5E":
            from repositioner.models.text import RankSumAttention

            text_scorer = "A4" if name == "A5" else "A4E"
            return RankSumAttention([make_scorer("A1", settings), make_scorer(text_scorer, settings)], {"name": name})
        case "S0":
            return DirectSupport({"direct_tiers": direct_tiers, **extra})
        case "S1":
            return DirectionGated({"direct_tiers": direct_tiers, **extra})
        case "S2":
            return NetworkProximity({**network, **support.get("proximity", {}), **extra})
        case "S3":
            return Propagation({**network, **support.get("propagation", {}), **extra})
        case "S4":
            from repositioner.models.kge import SupportGraphEmbedding

            return SupportGraphEmbedding({**network, **support.get("kge", {}), **extra})
        case "S5":
            from repositioner.models.gnn import RelationalGNN

            return RelationalGNN({**network, **support.get("gnn", {}), **extra})
        case "S6":
            from repositioner.models.fusion import SupportRanker

            ranker = {**support.get("ranker", {}), **extra}
            components = [make_scorer(component, settings) for component in ranker.pop("components", ["S0", "S3"])]
            return SupportRanker(components, ranker)
        case "pathway_overlap":
            return PathwayOverlap({"direct_tiers": direct_tiers, **extra})
        case "control_overall_with_clinical":
            return LeakyOverallControl(settings, extra)
    raise KeyError(f"unknown scorer: {name}")


def fit_scorer(
    name: str, graph: GraphBundle, settings: Settings, overrides: dict[str, Any] | None = None
) -> BaseScorer:
    scorer = make_scorer(name, settings, overrides)
    scorer.fit(graph)
    return scorer


def support_tier(
    has_target: bool,
    direct_score: float,
    direction: str,
    network_top: bool,
    ship_network_tier: bool,
) -> str:
    """A candidate's tier comes from the kind of evidence it has. Network models may not outrank direct evidence."""
    if not has_target:
        return TIER_NOT_ASSESSABLE
    if direction == DISCORDANT:
        return TIER_CAUTION
    if direct_score > 0:
        return TIER_S_A if direction == CONCORDANT else TIER_S_B
    if direction == MIXED_ACTION:
        return TIER_S_B
    if ship_network_tier and network_top:
        return TIER_S_C
    return TIER_LOW
