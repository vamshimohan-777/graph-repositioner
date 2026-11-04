"""Attention scorers: how likely is this pair to be tried, given where similar drugs and conditions have gone?

A0 is the floor. A1 is the best measured so far and stays simple and explainable. A2 adds the time order of a
drug's trials, which is the project's "cross-talk" contribution. A3 lives in models.kge.
"""

from __future__ import annotations

import numpy as np

from repositioner.models.base import BaseScorer, ScoreVector


class AttentionBase(BaseScorer):
    axis = "attention"

    def _prepare(self) -> None:
        assert self.graph is not None
        matrix = self.graph.relations["drug_disease"].tocsr().copy()
        self.weights = matrix.copy()
        matrix.data[:] = 1.0
        self.binary = matrix
        self.drug_counts = np.asarray(matrix.sum(axis=1)).ravel()
        self.disease_counts = np.asarray(matrix.sum(axis=0)).ravel()

    def group_drugs(self, disease: str) -> np.ndarray:
        """A boolean mask of drugs already trialled in this disease or group."""
        assert self.graph is not None
        members = self.graph.member_indices(disease)
        if len(members) == 0:
            return np.zeros(self.binary.shape[0], dtype=bool)
        return np.asarray(self.binary[:, members].sum(axis=1)).ravel() > 0


class Popularity(AttentionBase):
    """A0: the number of other diseases a drug has been tried in. Knows nothing about the target disease."""

    name = "A0"

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        members = self.graph.member_indices(disease)
        own = np.asarray(self.binary[:, members].sum(axis=1)).ravel() if len(members) else 0.0
        return ScoreVector(self.drug_counts - own, np.ones(self.binary.shape[0], dtype=bool))


class TrialNetworkCF(AttentionBase):
    """A1: item-based collaborative filtering over the drug-disease matrix.

    A disease is similar to the target if it has tested the same drugs (cosine similarity). A drug scores highly
    if it has been tried in diseases similar to the target. The target's own columns never contribute.
    """

    name = "A1"

    def _matrix(self):
        return self.weights if self.config.get("use_weights") else self.binary

    def similarities(self, disease: str) -> np.ndarray:
        assert self.graph is not None
        members = self.graph.member_indices(disease)
        target = self.group_drugs(disease).astype(np.float64)
        size = target.sum()
        if size == 0:
            return np.zeros(self.binary.shape[1], dtype=np.float64)
        overlap = np.asarray(self.binary.T @ target).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = overlap / np.sqrt(self.disease_counts * size)
        similarity = np.nan_to_num(similarity)
        if len(members):
            similarity[members] = 0.0
        return similarity

    def vector(self, disease: str) -> ScoreVector:
        similarity = self.similarities(disease)
        scores = np.asarray(self._matrix() @ similarity).ravel()
        return ScoreVector(scores, np.ones(self.binary.shape[0], dtype=bool))

    def routes(self, disease: str, drug: str, top: int = 5) -> list[dict]:
        """The diseases that contribute most to a drug's score, for evidence cards."""
        assert self.graph is not None
        index = self.graph.index("drug").get(drug)
        if index is None:
            return []
        similarity = self.similarities(disease)
        columns = self.binary[index].indices
        names = self.graph.nodes["disease"]
        ranked = sorted(((float(similarity[c]), names[c]) for c in columns if similarity[c] > 0), reverse=True)
        return [{"via": name, "weight": round(weight, 4)} for weight, name in ranked[:top]]


class IndicationFlow(AttentionBase):
    """A2: temporal indication flow, the routes drugs actually travel between diseases.

    For each earlier disease R, compare how often drugs tried in R later reach the target with how often any drug
    does. This respects time by construction, since only trials before the cutoff exist in the graph.
    """

    name = "A2"

    def _prepare(self) -> None:
        super()._prepare()
        assert self.graph is not None
        self.first_year = self.graph.relations["drug_disease_first_year"].tocsr()

    def route_weights(self, disease: str) -> np.ndarray:
        assert self.graph is not None
        members = self.graph.member_indices(disease)
        n_diseases = self.binary.shape[1]
        flows = np.zeros(n_diseases, dtype=np.float64)
        target_mask = self.group_drugs(disease)
        n_drugs = max(self.binary.shape[0], 1)
        rate = target_mask.sum() / n_drugs
        if rate == 0:
            return flows
        member_set = set(members.tolist())
        for drug in np.flatnonzero(target_mask):
            row = self.first_year[drug]
            years = dict(zip(row.indices.tolist(), row.data.tolist(), strict=True))
            entered = min(years[m] for m in member_set if m in years)
            for column, year in years.items():
                if column not in member_set and year < entered:
                    flows[column] += 1.0
        smoothing = float(self.config.get("smoothing", 1.0))
        expected = self.disease_counts * rate
        with np.errstate(divide="ignore", invalid="ignore"):
            lift = np.log((flows + smoothing) / (expected + smoothing))
        weights = np.clip(np.nan_to_num(lift), 0.0, None)
        weights[flows == 0] = 0.0
        if len(members):
            weights[members] = 0.0
        return weights

    def vector(self, disease: str) -> ScoreVector:
        scores = np.asarray(self.binary @ self.route_weights(disease)).ravel()
        return ScoreVector(scores, np.ones(self.binary.shape[0], dtype=bool))

    def routes(self, disease: str, drug: str, top: int = 5) -> list[dict]:
        assert self.graph is not None
        index = self.graph.index("drug").get(drug)
        if index is None:
            return []
        weights = self.route_weights(disease)
        names = self.graph.nodes["disease"]
        columns = self.binary[index].indices
        ranked = sorted(((float(weights[c]), names[c]) for c in columns if weights[c] > 0), reverse=True)
        return [{"via": name, "weight": round(weight, 4)} for weight, name in ranked[:top]]
