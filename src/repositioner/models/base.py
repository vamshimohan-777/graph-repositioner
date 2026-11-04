"""The scorer interface. Every scorer produces the same table, so the harness can compare any of them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import polars as pl

from repositioner.graph.bundle import GraphBundle


@dataclass
class ScoreVector:
    """Scores over a graph's drug index. A drug the scorer cannot judge has assessable False."""

    scores: np.ndarray
    assessable: np.ndarray
    extras: dict[str, list] = field(default_factory=dict)


class Scorer(Protocol):
    name: str
    axis: str

    def fit(self, graph: GraphBundle, config: dict[str, Any] | None = None) -> None: ...

    def score(self, diseases: Sequence[str], drugs: Sequence[str]) -> pl.DataFrame: ...


class BaseScorer:
    """Maps a per-disease vector over the graph's drugs onto any requested drug list."""

    name = "base"
    axis = "attention"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.graph: GraphBundle | None = None

    def fit(self, graph: GraphBundle, config: dict[str, Any] | None = None) -> None:
        if graph.axis != self.axis:
            raise ValueError(f"{self.name} needs a {self.axis} graph, got {graph.axis}")
        self.graph = graph
        if config:
            self.config = {**self.config, **config}
        self._prepare()

    def _prepare(self) -> None:
        return None

    def vector(self, disease: str) -> ScoreVector:
        raise NotImplementedError

    def score_arrays(self, disease: str, drugs: Sequence[str]) -> tuple[np.ndarray, np.ndarray, dict[str, list]]:
        """Scores for specific drugs, with NaN for any drug unknown to the graph."""
        assert self.graph is not None, "call fit first"
        vector = self.vector(disease)
        index = self.graph.index("drug")
        positions = np.array([index.get(drug, -1) for drug in drugs], dtype=np.int64)
        known = positions >= 0
        scores = np.full(len(drugs), np.nan, dtype=np.float64)
        assessable = np.zeros(len(drugs), dtype=bool)
        scores[known] = vector.scores[positions[known]]
        assessable[known] = vector.assessable[positions[known]]
        scores[~assessable] = np.nan
        extras: dict[str, list] = {}
        for key, values in vector.extras.items():
            extras[key] = [values[p] if p >= 0 else None for p in positions]
        return scores, assessable, extras

    def score(self, diseases: Sequence[str], drugs: Sequence[str]) -> pl.DataFrame:
        frames = []
        for disease in diseases:
            scores, assessable, extras = self.score_arrays(disease, drugs)
            frame = {
                "disease_id": [disease] * len(drugs),
                "drug_id": list(drugs),
                "score": scores,
                "assessable": assessable,
                "explanation_ref": [f"{self.name}:{disease}:{drug}" for drug in drugs],
            }
            frames.append(pl.DataFrame({**frame, **extras}, strict=False))
        return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


def max_by_row(matrix, values: np.ndarray, default: float = 0.0) -> np.ndarray:
    """For each row of a CSR matrix, the maximum of values over that row's columns."""
    matrix = matrix.tocsr()
    out = np.full(matrix.shape[0], default, dtype=np.float64)
    if matrix.nnz == 0:
        return out
    indptr = matrix.indptr
    non_empty = np.flatnonzero(np.diff(indptr))
    picked = values[matrix.indices]
    out[non_empty] = np.maximum.reduceat(picked, indptr[non_empty])
    return out
