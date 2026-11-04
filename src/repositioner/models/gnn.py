"""S5: a relational graph network over the trial-free graph. Gated: only worth running if Gate 3 passes.

The graph carries no labels. Approval labels appear only as training targets for the link decoder, drawn from earlier
global tested pairs with the evaluated NDD groups excluded by the caller. Those labels come from the current release,
because most approval reports have no year; evaluate.tasks.training_pairs explains what this does and does not leak.

Training draws a small neighbourhood around each batch, so memory stays flat as the graph grows. The sampler is plain
NumPy, because PyG's own needs pyg-lib or torch-sparse, which have no Windows builds for current torch. Scoring then
runs one full pass over the graph without gradients, which fits in CPU memory.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from repositioner.models.base import BaseScorer, ScoreVector


class RelationalGNN(BaseScorer):
    name = "S5"
    axis = "support"

    def _prepare(self) -> None:
        import torch
        from torch_geometric.nn import RGCNConv

        assert self.graph is not None
        torch.manual_seed(int(self.config.get("seed", 17)))
        self.device = self.config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        counts = {key: len(self.graph.nodes[key]) for key in ("drug", "gene", "disease")}
        self.offset = {"drug": 0, "gene": counts["drug"], "disease": counts["drug"] + counts["gene"]}
        self.n_nodes = sum(counts.values())
        sources, targets, kinds = [], [], []

        def add(matrix, kind_from: str, kind_to: str, relation: int, minimum: float | None = None) -> None:
            coo = matrix.tocoo()
            keep = np.ones(len(coo.data), dtype=bool) if minimum is None else coo.data >= minimum
            row = coo.row[keep] + self.offset[kind_from]
            col = coo.col[keep] + self.offset[kind_to]
            # Each direction gets its own relation type, so messages flow both ways.
            sources.extend([row, col])
            targets.extend([col, row])
            kinds.extend([np.full(len(row), relation), np.full(len(row), relation + 1)])

        threshold = float(self.graph.meta.get("seed_threshold", 0.5))
        add(self.graph.relations["drug_gene_tier"], "drug", "gene", 0)
        add(self.graph.relations["gene_disease"], "gene", "disease", 2, threshold)
        network = f"gene_gene:{self.config.get('network') or 'string_physical'}"
        relation_count = 4
        if network in self.graph.relations:
            add(self.graph.relations[network], "gene", "gene", 4)
            relation_count = 6
        source_array = np.concatenate(sources) if sources else np.zeros(0, dtype=np.int64)
        target_array = np.concatenate(targets) if targets else np.zeros(0, dtype=np.int64)
        kind_array = np.concatenate(kinds) if kinds else np.zeros(0, dtype=np.int64)
        # Incoming edges per node, so a batch can walk backwards from the nodes it needs to encode. This is built by
        # hand because a sparse matrix would add together two relation types between the same pair of nodes.
        order = np.lexsort((source_array, target_array))
        self.in_ptr = np.searchsorted(target_array[order], np.arange(self.n_nodes + 1))
        self.in_nodes = source_array[order]
        self.in_kinds = kind_array[order]
        self.edge_index = torch.as_tensor(np.stack([source_array, target_array]), dtype=torch.long)
        self.edge_type = torch.as_tensor(kind_array, dtype=torch.long)
        hidden = int(self.config.get("hidden_dim", 64))
        self.embedding = torch.nn.Embedding(self.n_nodes, hidden).to(self.device)
        self.convs = torch.nn.ModuleList(
            [RGCNConv(hidden, hidden, relation_count) for _ in range(int(self.config.get("layers", 2)))]
        ).to(self.device)
        self.decoder = torch.nn.Parameter(torch.ones(hidden, device=self.device))
        self.encoded: np.ndarray | None = None
        pairs = self.config.get("training_pairs")
        if pairs:
            self.train_pairs(pairs)

    def _sample_subgraph(
        self, seeds: np.ndarray, fanouts: Sequence[int], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Walk backwards from the seeds, taking up to fanout incoming edges per node at each layer.

        Returns the nodes in the sample, the edges among them in sample positions, and where the seeds ended up.
        Edge lists are deduplicated, so a node reached twice does not count its edges twice.
        """
        frontier = np.unique(seeds)
        known = [frontier]
        edge_from, edge_to, edge_kind = [], [], []
        for fanout in fanouts:
            starts, stops = self.in_ptr[frontier], self.in_ptr[frontier + 1]
            sizes = stops - starts
            take = np.minimum(sizes, fanout)
            total = int(take.sum())
            if total == 0:
                break
            owners = np.repeat(frontier, take)
            # Random positions within each node's edge list. Nodes under the fanout take all of their edges.
            offsets = np.concatenate(
                [
                    np.arange(size) if size <= fanout else rng.choice(size, fanout, replace=False)
                    for size in sizes[take > 0]
                ]
            )
            picked = np.repeat(starts[take > 0], take[take > 0]) + offsets
            edge_from.append(self.in_nodes[picked])
            edge_to.append(owners)
            edge_kind.append(self.in_kinds[picked])
            frontier = np.unique(self.in_nodes[picked])
            known.append(frontier)
        nodes = np.unique(np.concatenate(known))
        if edge_from:
            triples = np.unique(
                np.stack([np.concatenate(edge_from), np.concatenate(edge_to), np.concatenate(edge_kind)]), axis=1
            )
            source, target, kind = triples
        else:
            source = target = kind = np.zeros(0, dtype=np.int64)
        return (
            nodes,
            np.searchsorted(nodes, source),
            np.searchsorted(nodes, target),
            kind,
            np.searchsorted(nodes, seeds),
        )

    def _forward(self, x, edge_index, edge_type):
        import torch

        for position, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if position < len(self.convs) - 1:
                x = torch.relu(x)
        return x

    def _encode_all(self) -> np.ndarray:
        """Encode every node once, without gradients. Runs on the CPU, where the whole graph fits."""
        import torch

        with torch.no_grad():
            embedding = self.embedding.weight.detach().cpu()
            convs = [conv.to("cpu") for conv in self.convs]
            x = embedding
            for position, conv in enumerate(convs):
                x = conv(x, self.edge_index, self.edge_type)
                if position < len(convs) - 1:
                    x = torch.relu(x)
            result = x.numpy()
            for conv in convs:
                conv.to(self.device)
        return result

    def train_pairs(self, pairs: Sequence[tuple[str, str, int]]) -> None:
        """Train the link decoder on (drug, disease, label) pairs, in sampled batches."""
        import torch

        assert self.graph is not None
        drug_index, disease_index = self.graph.index("drug"), self.graph.index("disease")
        usable = [(drug_index[d], disease_index[x], y) for d, x, y in pairs if d in drug_index and x in disease_index]
        if not usable or len({y for _, _, y in usable}) < 2:
            raise ValueError("S5 needs training pairs with both labels that exist in the graph")
        drugs = np.array([u[0] + self.offset["drug"] for u in usable], dtype=np.int64)
        diseases = np.array([u[1] + self.offset["disease"] for u in usable], dtype=np.int64)
        labels = np.array([float(u[2]) for u in usable], dtype=np.float32)
        parameters = [*self.embedding.parameters(), *self.convs.parameters(), self.decoder]
        optimizer = torch.optim.Adam(parameters, lr=float(self.config.get("learning_rate", 0.01)))
        positive_weight = torch.as_tensor(
            float((labels == 0).sum()) / max(float((labels == 1).sum()), 1.0), device=self.device
        )
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
        fanouts = list(self.config.get("fanouts", [10, 10]))[: len(self.convs)]
        batch_size = int(self.config.get("batch_size", 512))
        rng = np.random.default_rng(int(self.config.get("seed", 17)))
        for _ in range(int(self.config.get("epochs", 12))):
            order = rng.permutation(len(labels))
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                seeds = np.concatenate([drugs[batch], diseases[batch]])
                nodes, source, target, kind, positions = self._sample_subgraph(seeds, fanouts, rng)
                edge_index = torch.as_tensor(np.stack([source, target]), dtype=torch.long, device=self.device)
                edge_type = torch.as_tensor(kind, dtype=torch.long, device=self.device)
                x = self.embedding(torch.as_tensor(nodes, dtype=torch.long, device=self.device))
                encoded = self._forward(x, edge_index, edge_type)
                drug_positions = torch.as_tensor(positions[: len(batch)], device=self.device)
                disease_positions = torch.as_tensor(positions[len(batch) :], device=self.device)
                logits = (encoded[drug_positions] * self.decoder * encoded[disease_positions]).sum(dim=1)
                loss = loss_fn(logits, torch.as_tensor(labels[batch], device=self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.encoded = self._encode_all()
        self.relation_vector = self.decoder.detach().cpu().numpy()

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        n = len(self.graph.nodes["drug"])
        if self.encoded is None:
            raise RuntimeError("S5 must be trained with training_pairs before scoring")
        members = self.graph.member_indices(disease)
        scores = np.zeros(n, dtype=np.float64)
        if len(members) == 0:
            return ScoreVector(scores, np.zeros(n, dtype=bool))
        drug_vectors = self.encoded[:n] * self.relation_vector
        disease_vectors = self.encoded[members + self.offset["disease"]]
        scores = (drug_vectors @ disease_vectors.T).max(axis=1)
        has_target = np.diff(self.graph.relations["drug_gene_tier"].tocsr().indptr) > 0
        return ScoreVector(scores.astype(np.float64), has_target)
