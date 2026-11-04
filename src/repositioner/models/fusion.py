"""S6: a LightGBM ranker that combines support features.

It fuses within the support axis only. Attention is never a feature, because blending the two axes lowered average
precision in the probe and because the point of the system is to keep them apart. Training pairs come from global
tested pairs, and NDD groups must be excluded by the caller so that evaluation stays honest.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from repositioner.models.base import BaseScorer, ScoreVector

FORBIDDEN_FEATURES = {"A0", "A1", "A2", "A3", "A4", "A4E", "A4S", "A5", "A5E"}


class SupportRanker(BaseScorer):
    name = "S6"
    axis = "support"

    def __init__(self, components: Sequence[BaseScorer], config: dict | None = None) -> None:
        super().__init__(config)
        names = {component.name for component in components}
        if names & FORBIDDEN_FEATURES:
            raise ValueError(f"S6 refuses attention features: {sorted(names & FORBIDDEN_FEATURES)}")
        self.components = list(components)
        self.model = None

    def _prepare(self) -> None:
        assert self.graph is not None
        for component in self.components:
            component.fit(self.graph)
        pairs = self.config.get("training_pairs")
        if pairs:
            self.train_pairs(pairs)

    def _features(self, disease: str) -> tuple[np.ndarray, np.ndarray]:
        assert self.graph is not None
        vectors = [component.vector(disease) for component in self.components]
        matrix = np.column_stack([np.where(vector.assessable, vector.scores, np.nan) for vector in vectors])
        has_target = np.diff(self.graph.relations["drug_gene_tier"].tocsr().indptr) > 0
        return matrix, has_target

    def train_pairs(self, pairs: Sequence[tuple[str, str, int]]) -> None:
        """Train on (drug, disease, label) pairs, grouped by disease."""
        import lightgbm as lgb

        assert self.graph is not None
        drug_index = self.graph.index("drug")
        by_disease: dict[str, list[tuple[int, int]]] = {}
        for drug, disease, label in pairs:
            position = drug_index.get(drug)
            if position is not None:
                by_disease.setdefault(disease, []).append((position, int(label)))
        rows, labels, group_sizes = [], [], []
        for disease in sorted(by_disease):
            features, _ = self._features(disease)
            entries = by_disease[disease]
            rows.append(features[[position for position, _ in entries]])
            labels.extend(label for _, label in entries)
            group_sizes.append(len(entries))
        if not rows or len(set(labels)) < 2:
            raise ValueError("S6 needs training pairs with both labels that exist in the graph")
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=int(self.config.get("n_estimators", 200)),
            learning_rate=float(self.config.get("learning_rate", 0.05)),
            num_leaves=int(self.config.get("num_leaves", 15)),
            min_child_samples=int(self.config.get("min_child_samples", 5)),
            random_state=int(self.config.get("seed", 17)),
            verbose=-1,
            n_jobs=int(self.config.get("n_jobs", 1)),
        )
        self.model.fit(np.vstack(rows), np.array(labels), group=group_sizes)

    def feature_importance(self) -> dict[str, float]:
        if self.model is None:
            return {}
        values = self.model.feature_importances_
        return {component.name: float(value) for component, value in zip(self.components, values, strict=True)}

    def vector(self, disease: str) -> ScoreVector:
        if self.model is None:
            raise RuntimeError("S6 must be trained with training_pairs before scoring")
        features, has_target = self._features(disease)
        return ScoreVector(self.model.predict(features).astype(np.float64), has_target)
