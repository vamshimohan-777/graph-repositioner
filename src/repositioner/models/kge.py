"""Knowledge-graph embedding scorers, through PyKEEN.

A3 embeds the trial graph and scores (drug, tested_for, disease) directly.

S4 embeds the trial-free graph. That graph deliberately has no drug-disease relation, so a score comes from a path
query: under TransE, a drug's embedding plus the "acts on" and "associated with" relation vectors should land near
the disease. Because no label or trial edge is ever in the graph, this keeps the support axis clean.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from repositioner.models.base import BaseScorer, ScoreVector

ACTS_ON = "drug_acts_on_gene"
ASSOCIATED = "gene_associated_with_disease"
INTERACTS = "gene_interacts_with_gene"
TESTED_FOR = "tested_for"


def _train(triples: np.ndarray, config: dict[str, Any]):
    """Train one PyKEEN model on labelled triples. Returns the model and its factory."""
    import torch
    from pykeen.models import model_resolver
    from pykeen.training import SLCWATrainingLoop
    from pykeen.triples import TriplesFactory

    factory = TriplesFactory.from_labeled_triples(triples, create_inverse_triples=False)
    device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model_resolver.make(
        config.get("model", "TransE"),
        triples_factory=factory,
        embedding_dim=int(config.get("embedding_dim", 128)),
        random_seed=int(config.get("seed", 17)),
    ).to(device)
    optimizer = torch.optim.Adam(params=model.get_grad_params(), lr=float(config.get("learning_rate", 0.001)))
    loop = SLCWATrainingLoop(model=model, triples_factory=factory, optimizer=optimizer)
    loop.train(
        triples_factory=factory,
        num_epochs=int(config.get("epochs", 100)),
        batch_size=int(config.get("batch_size", 2048)),
        use_tqdm=False,
        use_tqdm_batch=False,
    )
    model.eval()
    return model, factory, device


class TrialGraphEmbedding(BaseScorer):
    """A3: embeddings of the drug-disease trial graph."""

    name = "A3"
    axis = "attention"

    def _prepare(self) -> None:
        assert self.graph is not None
        matrix = self.graph.relations["drug_disease"].tocoo()
        drugs, diseases = self.graph.nodes["drug"], self.graph.nodes["disease"]
        triples = np.array(
            [[drugs[i], TESTED_FOR, diseases[j]] for i, j in zip(matrix.row, matrix.col, strict=True)], dtype=str
        )
        self.model, self.factory, self.device = _train(triples, self.config)

    def vector(self, disease: str) -> ScoreVector:
        import torch

        assert self.graph is not None
        drugs = self.graph.nodes["drug"]
        n = len(drugs)
        scores = np.full(n, -np.inf, dtype=np.float64)
        entity = self.factory.entity_to_id
        relation = self.factory.relation_to_id[TESTED_FOR]
        heads = np.array([entity.get(drug, -1) for drug in drugs], dtype=np.int64)
        known = heads >= 0
        members = [entity[d] for d in self.graph.members(disease) if d in entity]
        assessable = known if members else np.zeros(n, dtype=bool)
        with torch.no_grad():
            for tail in members:
                batch = np.stack([heads[known], np.full(known.sum(), relation), np.full(known.sum(), tail)], axis=1)
                hrt = torch.as_tensor(batch, dtype=torch.long, device=self.device)
                values = self.model.score_hrt(hrt).squeeze(-1).cpu().numpy()
                scores[known] = np.maximum(scores[known], values)
        scores[~np.isfinite(scores)] = 0.0
        return ScoreVector(scores, assessable.copy())


class SupportGraphEmbedding(BaseScorer):
    """S4: TransE on the trial-free graph, scored by a two-hop path query."""

    name = "S4"
    axis = "support"

    def _prepare(self) -> None:
        assert self.graph is not None
        if self.config.get("model", "TransE") != "TransE":
            raise ValueError("S4 scores by adding relation vectors, which is only meaningful for TransE")
        drugs, genes, diseases = (self.graph.nodes[key] for key in ("drug", "gene", "disease"))
        rows: list[list[str]] = []
        tier = self.graph.relations["drug_gene_tier"].tocoo()
        rows += [[drugs[i], ACTS_ON, genes[j]] for i, j in zip(tier.row, tier.col, strict=True)]
        threshold = float(self.graph.meta.get("seed_threshold", 0.5))
        associations = self.graph.relations["gene_disease"].tocoo()
        rows += [
            [genes[i], ASSOCIATED, diseases[j]]
            for i, j, value in zip(associations.row, associations.col, associations.data, strict=True)
            if value >= threshold
        ]
        network = f"gene_gene:{self.config.get('network') or 'string_physical'}"
        if network in self.graph.relations:
            links = self.graph.relations[network].tocoo()
            rows += [[genes[i], INTERACTS, genes[j]] for i, j in zip(links.row, links.col, strict=True) if i < j]
        self.model, self.factory, self.device = _train(np.array(rows, dtype=str), self.config)
        entity = self.model.entity_representations[0](indices=None).detach().cpu().numpy()
        relation = self.model.relation_representations[0](indices=None).detach().cpu().numpy()
        self.entities = entity
        self.path = relation[self.factory.relation_to_id[ACTS_ON]] + relation[self.factory.relation_to_id[ASSOCIATED]]
        self.heads = np.array([self.factory.entity_to_id.get(drug, -1) for drug in drugs], dtype=np.int64)

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        n = len(self.heads)
        known = self.heads >= 0
        tails = [self.factory.entity_to_id[d] for d in self.graph.members(disease) if d in self.factory.entity_to_id]
        scores = np.zeros(n, dtype=np.float64)
        if not tails:
            return ScoreVector(scores, np.zeros(n, dtype=bool))
        moved = self.entities[self.heads[known]] + self.path
        best = np.full(known.sum(), -np.inf)
        for tail in tails:
            best = np.maximum(best, -np.linalg.norm(moved - self.entities[tail], axis=1))
        scores[known] = best
        return ScoreVector(scores, known.copy())
