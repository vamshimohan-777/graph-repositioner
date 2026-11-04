"""A4 and A5: attention scorers that read what trials say, not only which drug and disease they link.

A4 compares the words of a drug's earlier trials with the words of a disease's earlier trials. Two backends share one
scorer: TF-IDF with an IDF computed per fold, and precomputed sentence embeddings. A5 averages the ranks of A1 and A4.
These sit on the attention axis only, because registry text describes what people choose to try.

Only documents first posted by the cutoff are read, the same trial filters as the graph apply, and any document that
touches a held-out disease, drug or pair is dropped whole, since its words would describe what was hidden. Registry
text is the snapshot's wording rather than the wording at posting; the docstring of trials.text covers what that means.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.evaluate.metrics import percentile_ranks
from repositioner.graph.materialize import resolve_holdout, trial_filters
from repositioner.models.base import BaseScorer, ScoreVector
from repositioner.trials.text import text_paths


def _normalise_rows(matrix: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    return (sp.diags(np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)) @ matrix).tocsr()


class TrialTextSimilarity(BaseScorer):
    """Cosine similarity between a drug's trial text and a disease's trial text."""

    name = "A4"
    axis = "attention"

    def __init__(self, settings: Settings, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.settings = settings
        self.name = self.config.get("name", "A4")

    def _visible_documents(self) -> tuple[list[int], dict[str, int], dict]:
        """Documents this graph may read, then their links. Raises if a later document slipped through."""
        assert self.graph is not None
        settings = self.settings
        as_of = self.graph.as_of
        paths = text_paths(settings)
        if not paths["docs"].exists():
            raise FileNotFoundError(f"missing text index: {paths['docs']}. Run: gr evidence text")
        clauses = [f"first_posted <= DATE '{as_of.isoformat()}'"]
        if self.config.get("strict_unchanged"):
            clauses.append(f"last_update_posted <= DATE '{as_of.isoformat()}'")
        con = connect()
        rows = con.execute(
            f"SELECT doc, nct_id, first_posted FROM {read_parquet(paths['docs'])} WHERE {' AND '.join(clauses)} ORDER BY doc"
        ).fetchall()
        late = [row[1] for row in rows if row[2] > as_of]
        if late:
            raise AssertionError(f"A4 read documents posted after {as_of}: {late[:5]}")
        documents = [row[0] for row in rows]
        positions = {row[1]: i for i, row in enumerate(rows)}

        trial_edge_mode = self.graph.meta.get("trial_edge_mode", "role_filtered")
        filters = [f"first_posted <= DATE '{as_of.isoformat()}'", *trial_filters(settings, trial_edge_mode)]
        links = con.execute(
            f"""SELECT DISTINCT nct_id, pharm_entity, disease_id
                FROM {read_parquet(settings.paths.trials / "trial_evidence.parquet")}
                WHERE {" AND ".join(filters)}"""
        ).fetchall()
        from repositioner.resolve.scope import load_scope

        hidden_diseases, hidden_drugs, hidden_pairs = resolve_holdout(
            self.graph.holdout, self.config.get("scope") or load_scope(settings), settings
        )
        blocked = set()
        if hidden_diseases or hidden_drugs or hidden_pairs:
            for nct, drug, disease in links:
                if disease in hidden_diseases or drug in hidden_drugs or (drug, disease) in hidden_pairs:
                    blocked.add(nct)
        drug_index = self.graph.index("drug")
        disease_index = self.graph.index("disease")
        drug_rows, drug_columns, disease_rows, disease_columns = [], [], [], []
        for nct, drug, disease in links:
            position = positions.get(nct)
            if position is None or nct in blocked:
                continue
            i = drug_index.get(drug)
            j = disease_index.get(disease)
            if i is not None:
                drug_rows.append(i)
                drug_columns.append(position)
            if j is not None:
                disease_rows.append(position)
                disease_columns.append(j)

        def incidence(row_ids: list[int], column_ids: list[int], shape: tuple[int, int]) -> sp.csr_matrix:
            matrix = sp.csr_matrix((np.ones(len(row_ids), dtype=np.float32), (row_ids, column_ids)), shape=shape)
            matrix.data[:] = 1.0
            return matrix

        n_docs = len(documents)
        n_drugs, n_diseases = len(self.graph.nodes["drug"]), len(self.graph.nodes["disease"])
        links_out = {
            "drug_docs": incidence(drug_rows, drug_columns, (n_drugs, n_docs)),
            "doc_diseases": incidence(disease_rows, disease_columns, (n_docs, n_diseases)).tocsc(),
        }
        return documents, positions, links_out

    def _prepare(self) -> None:
        assert self.graph is not None
        documents, _, links = self._visible_documents()
        self.drug_docs = links["drug_docs"]
        self.doc_diseases = links["doc_diseases"]
        self.has_documents = np.diff(self.drug_docs.tocsr().indptr) > 0
        self.backend = self.config.get("backend", "tfidf")
        paths = text_paths(self.settings)
        if self.backend == "tfidf":
            counts = sp.load_npz(paths["counts"]).tocsr()[documents]
            frequency = np.asarray((counts > 0).sum(axis=0)).ravel()
            n = max(counts.shape[0], 1)
            idf = np.log((1.0 + n) / (1.0 + frequency)) + 1.0
            weighted = counts.astype(np.float64).copy()
            weighted.data = 1.0 + np.log(weighted.data)
            weighted = (weighted @ sp.diags(idf)).tocsr()
            self.doc_vectors = _normalise_rows(weighted)
            self.drug_vectors = _normalise_rows((self.drug_docs @ self.doc_vectors).tocsr())
        elif self.backend == "embedding":
            if not paths["embeddings"].exists():
                raise FileNotFoundError(f"missing embeddings: {paths['embeddings']}. Run: gr evidence embed")
            vectors = np.load(paths["embeddings"], mmap_mode="r")
            self.doc_vectors = np.asarray(vectors[documents], dtype=np.float32)
            summed = self.drug_docs @ self.doc_vectors
            norms = np.linalg.norm(summed, axis=1, keepdims=True)
            self.drug_vectors = np.divide(summed, norms, out=np.zeros_like(summed), where=norms > 0)
        else:
            raise ValueError(f"unknown text backend: {self.backend}")

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        n_drugs = len(self.graph.nodes["drug"])
        members = self.graph.member_indices(disease)
        selected = (
            np.flatnonzero(np.asarray(self.doc_diseases[:, members].sum(axis=1)).ravel() > 0)
            if len(members)
            else np.zeros(0, dtype=np.int64)
        )
        if len(selected) == 0:
            return ScoreVector(np.zeros(n_drugs, dtype=np.float64), np.zeros(n_drugs, dtype=bool))
        if self.backend == "tfidf":
            profile = np.asarray(self.doc_vectors[selected].sum(axis=0)).ravel()
            norm = np.linalg.norm(profile)
            profile = profile / norm if norm else profile
            scores = np.asarray(self.drug_vectors @ profile).ravel()
        else:
            profile = self.doc_vectors[selected].sum(axis=0)
            norm = np.linalg.norm(profile)
            profile = profile / norm if norm else profile
            scores = self.drug_vectors @ profile
        return ScoreVector(np.asarray(scores, dtype=np.float64), self.has_documents.copy())


class RankSumAttention(BaseScorer):
    """A5: the mean within-disease percentile of several attention scorers. It refuses support scorers."""

    name = "A5"
    axis = "attention"

    def __init__(self, components: Sequence[BaseScorer], config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.name = self.config.get("name", "A5")
        wrong = [component.name for component in components if component.axis != "attention"]
        if wrong:
            raise ValueError(f"rank sum stays on the attention axis, and refuses: {wrong}")
        self.components = list(components)

    def _prepare(self) -> None:
        assert self.graph is not None
        for component in self.components:
            component.fit(self.graph)

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        n_drugs = len(self.graph.nodes["drug"])
        total = np.zeros(n_drugs, dtype=np.float64)
        for component in self.components:
            vector = component.vector(disease)
            values = np.where(vector.assessable, vector.scores, np.nan)
            total += percentile_ranks(values)
        return ScoreVector(total / max(len(self.components), 1), np.ones(n_drugs, dtype=bool))
