"""Support scorers: is there evidence, independent of trial activity, that this pair could work?

S0 is the floor, and the probe found approval about 3 to 4 times more likely with direct genetic support.
S1 adds the direction gate. S2 and S3 reach beyond direct targets through a network, and their value is unproven:
Gate 3 decides whether that tier ships. Later models live in models.kge, models.gnn and models.fusion.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from repositioner.biology.direction import CONCORDANT, DISCORDANT, GENERIC_SCOPE, GOF, LOF, UNKNOWN
from repositioner.models.base import BaseScorer, ScoreVector, max_by_row

MIXED_ACTION = "mixed"


class SupportBase(BaseScorer):
    axis = "support"

    def _prepare(self) -> None:
        assert self.graph is not None
        self.tier = self.graph.relations["drug_gene_tier"].tocsr()
        self.sign = self.graph.relations["drug_gene_sign"].tocsr()
        self.gene_disease = self.graph.relations["gene_disease"].tocsc()
        self.threshold = float(self.graph.meta.get("seed_threshold", 0.5))
        self.has_target = np.diff(self.tier.indptr) > 0
        direct = self.config.get("direct_tiers", [1])
        mask = self.tier.copy()
        mask.data = np.isin(mask.data, direct).astype(np.float64)
        mask.eliminate_zeros()
        self.direct = mask

    def seed_scores(self, disease: str) -> np.ndarray:
        """Best seed score per gene across a disease or group. Below the threshold counts as no seed."""
        assert self.graph is not None
        members = self.graph.member_indices(disease)
        n_genes = self.gene_disease.shape[0]
        if len(members) == 0:
            return np.zeros(n_genes, dtype=np.float64)
        scores = np.asarray(self.gene_disease[:, members].max(axis=1).todense()).ravel()
        scores[scores < self.threshold] = 0.0
        return scores

    def effective_seeds(self, disease: str) -> tuple[np.ndarray, bool]:
        """Seeds for network methods. Small sets borrow from similar diseases, and the result is flagged.

        Fragile X has 5 curated genes and Phelan-McDermid has 1. Network statistics are unstable at that size, so
        seeds are borrowed through phenotype similarity and ontology parents, at a reduced weight.
        """
        assert self.graph is not None
        base = self.seed_scores(disease)
        cfg = self.config.get("small_seed", {})
        minimum = int(cfg.get("min_seeds", 5))
        if np.count_nonzero(base) >= minimum:
            return base, False
        weight = float(cfg.get("borrow_weight", 0.5))
        top_k = int(cfg.get("borrow_top_k", 5))
        min_similarity = float(cfg.get("min_phenotype_similarity", 0.2))
        members = self.graph.member_indices(disease)
        if len(members) == 0:
            return base, True
        borrowed: dict[int, float] = {}
        parents = self.graph.relations["disease_parent"].tocsr()
        for parent in parents[members].indices:
            borrowed[int(parent)] = max(borrowed.get(int(parent), 0.0), 0.5)
        phenotype = self.graph.relations["disease_phenotype"].tocsr()
        if phenotype.nnz:
            query = (np.asarray(phenotype[members].sum(axis=0)).ravel() > 0).astype(np.float64)
            query_size = query.sum()
            if query_size:
                overlap = np.asarray(phenotype @ query).ravel()
                sizes = np.asarray(phenotype.sum(axis=1)).ravel()
                with np.errstate(divide="ignore", invalid="ignore"):
                    jaccard = np.nan_to_num(overlap / (sizes + query_size - overlap))
                jaccard[members] = 0.0
                for column in np.argsort(-jaccard)[:top_k]:
                    if jaccard[column] >= min_similarity:
                        borrowed[int(column)] = max(borrowed.get(int(column), 0.0), float(jaccard[column]))
        seeds = base.copy()
        for column, similarity in borrowed.items():
            values = np.asarray(self.gene_disease[:, column].todense()).ravel()
            values[values < self.threshold] = 0.0
            seeds = np.maximum(seeds, weight * similarity * values)
        return seeds, True


class DirectSupport(SupportBase):
    """S0: the best curated seed gene among the drug's curated mechanism targets."""

    name = "S0"

    def vector(self, disease: str) -> ScoreVector:
        seeds = self.seed_scores(disease)
        return ScoreVector(max_by_row(self.direct, seeds), self.has_target.copy())


class DirectionGated(SupportBase):
    """S1: S0 with the direction gate.

    A drug whose only direct evidence points the wrong way scores zero and is marked discordant, so that it can go on
    the caution list. MAO inhibitors where MAOA loss of function causes the disease are the textbook case.
    """

    name = "S1"

    def _prepare(self) -> None:
        super()._prepare()
        assert self.graph is not None
        gene_index = self.graph.index("gene")
        self.mechanisms: dict[str, dict[int, str]] = defaultdict(dict)
        self.mechanism_sources: dict[str, dict[int, str]] = defaultdict(dict)
        best_rank: dict[tuple[str, int], int] = {}
        for row in self.graph.tables.get("direction", []):
            gene = gene_index.get(row["gene_id"])
            if gene is None:
                continue
            key = (row["scope"], gene)
            rank = 2 if row["source"] == "curated" else 1
            if rank >= best_rank.get(key, 0):
                best_rank[key] = rank
                self.mechanisms[row["scope"]][gene] = row["mechanism"]
                self.mechanism_sources[row["scope"]][gene] = row["source"]

    def mechanism_of(self, disease: str, gene: int) -> str | None:
        same = self.mechanisms.get(disease, {}).get(gene)
        if same in (LOF, GOF):
            return same
        generic = self.mechanisms.get(GENERIC_SCOPE, {}).get(gene)
        return generic if generic in (LOF, GOF) else None

    def source_of(self, disease: str, gene: int) -> str | None:
        """Where the mechanism came from, so a reader can tell a curator's decision from a computed one."""
        same = self.mechanisms.get(disease, {}).get(gene)
        scope = disease if same in (LOF, GOF) else GENERIC_SCOPE
        return self.mechanism_sources.get(scope, {}).get(gene)

    def classify(self, disease: str) -> tuple[list[str], np.ndarray, list[list[dict]]]:
        """Direction per drug, the gated score, and which genes justify it."""
        assert self.graph is not None
        seeds = self.seed_scores(disease)
        gene_names = self.graph.nodes["gene"]
        n_drugs = self.direct.shape[0]
        direction = [UNKNOWN] * n_drugs
        scores = np.zeros(n_drugs, dtype=np.float64)
        paths: list[list[dict]] = [[] for _ in range(n_drugs)]
        seed_genes = set(np.flatnonzero(seeds).tolist())
        direct = self.direct
        sign = self.sign
        touched = np.flatnonzero(np.asarray(direct @ (seeds > 0).astype(np.float64)).ravel() > 0)
        for drug in touched:
            genes = direct.indices[direct.indptr[drug] : direct.indptr[drug + 1]]
            hits = [int(g) for g in genes if int(g) in seed_genes]
            statuses = []
            best = 0.0
            for gene in hits:
                action = float(sign[drug, gene])
                mechanism = self.mechanism_of(disease, gene)
                if not action or mechanism is None:
                    status = UNKNOWN
                else:
                    needed = 1.0 if mechanism == LOF else -1.0
                    status = CONCORDANT if action == needed else DISCORDANT
                statuses.append(status)
                paths[drug].append(
                    {
                        "gene": gene_names[gene],
                        "seed_score": round(float(seeds[gene]), 4),
                        "action_sign": int(action),
                        "disease_mechanism": mechanism,
                        "mechanism_source": self.source_of(disease, gene) if mechanism else None,
                        "direction": status,
                    }
                )
                if status != DISCORDANT:
                    best = max(best, float(seeds[gene]))
            if CONCORDANT in statuses and DISCORDANT in statuses:
                direction[drug] = MIXED_ACTION
            elif CONCORDANT in statuses:
                direction[drug] = CONCORDANT
            elif DISCORDANT in statuses and UNKNOWN not in statuses:
                direction[drug] = DISCORDANT
            elif DISCORDANT in statuses:
                direction[drug] = MIXED_ACTION
            scores[drug] = best
        return direction, scores, paths

    def vector(self, disease: str) -> ScoreVector:
        direction, scores, paths = self.classify(disease)
        return ScoreVector(scores, self.has_target.copy(), {"direction": direction, "paths": paths})


class NetworkScorer(SupportBase):
    """Shared set-up for scorers that walk a gene network."""

    def _prepare(self) -> None:
        super()._prepare()
        assert self.graph is not None
        self.network_name = self.config.get("network") or "string_physical"
        key = f"gene_gene:{self.network_name}"
        if key not in self.graph.relations:
            n = self.tier.shape[1]
            self.adjacency = sp.csr_matrix((n, n), dtype=np.float64)
        else:
            self.adjacency = self.graph.relations[key].tocsr().copy()
            self.adjacency.data[:] = 1.0
        self.degree = np.asarray(self.adjacency.sum(axis=0)).ravel()
        self.in_network = self.degree > 0
        # Each drug's targets, row-normalised over targets that are in the network.
        targets = self.tier.copy()
        targets.data[:] = 1.0
        keep = sp.diags(self.in_network.astype(np.float64))
        targets = (targets @ keep).tocsr()
        targets.eliminate_zeros()
        self.targets = targets
        self.network_assessable = np.diff(targets.indptr) > 0


class NetworkProximity(NetworkScorer):
    """S2: closest-distance proximity z-score with a degree-matched null (Guney et al. 2016).

    Each null draw swaps both seeds and targets for random genes of similar degree. Lower distance than chance gives
    a higher score, reported as the negated z-score.
    """

    name = "S2"

    def _prepare(self) -> None:
        super()._prepare()
        n_bins = int(self.config.get("degree_bins", 10))
        connected = np.flatnonzero(self.in_network)
        self.bin_of = np.full(self.tier.shape[1], -1, dtype=np.int64)
        self.bin_members: list[np.ndarray] = []
        if len(connected):
            order = connected[np.argsort(self.degree[connected], kind="stable")]
            for number, members in enumerate(np.array_split(order, min(n_bins, len(order)))):
                self.bin_of[members] = number
                self.bin_members.append(np.sort(members))

    def _distance_to(self, seeds: np.ndarray) -> np.ndarray:
        distances = dijkstra(self.adjacency, directed=False, unweighted=True, indices=seeds, min_only=True)
        finite = distances[np.isfinite(distances)]
        ceiling = (finite.max() if len(finite) else 0.0) + 1.0
        distances[~np.isfinite(distances)] = ceiling
        return distances

    def _swap(self, genes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Replace each gene with a random gene of similar degree."""
        swapped = genes.copy()
        for position, gene in enumerate(genes):
            members = self.bin_members[self.bin_of[gene]]
            swapped[position] = members[rng.integers(len(members))]
        return swapped

    def vector(self, disease: str) -> ScoreVector:
        n_drugs = self.tier.shape[0]
        scores = np.zeros(n_drugs, dtype=np.float64)
        seeds, _ = self.effective_seeds(disease)
        seed_genes = np.flatnonzero((seeds > 0) & self.in_network)
        if len(seed_genes) == 0:
            return ScoreVector(scores, np.zeros(n_drugs, dtype=bool))
        counts = np.diff(self.targets.indptr).astype(np.float64)
        normaliser = sp.diags(np.divide(1.0, counts, out=np.zeros_like(counts), where=counts > 0))
        mean_over_targets = (normaliser @ self.targets).tocsr()
        observed = np.asarray(mean_over_targets @ self._distance_to(seed_genes)).ravel()
        samples = int(self.config.get("null_samples", 100))
        seed_value = int(self.config.get("seed", 17))
        rng = np.random.default_rng(seed_value)
        null = np.zeros((samples, n_drugs), dtype=np.float64)
        connected = np.flatnonzero(self.in_network)
        for draw in range(samples):
            distances = self._distance_to(self._swap(seed_genes, rng))
            # One random degree-matched mapping per draw is shared across drugs, which keeps this linear in edges.
            mapping = np.arange(self.tier.shape[1])
            mapping[connected] = self._swap(connected, rng)
            null[draw] = np.asarray(mean_over_targets @ distances[mapping]).ravel()
        mean, std = null.mean(axis=0), null.std(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(std > 0, (observed - mean) / std, 0.0)
        return ScoreVector(-np.nan_to_num(z), self.network_assessable.copy())


class Propagation(NetworkScorer):
    """S3: random walk with restart from disease genes, with hub correction.

    A plain walk favours well-connected genes, so scores are compared with a walk from a uniform start. A drug takes
    the score of its best target. This is the method the original brief names.
    """

    name = "S3"

    def _prepare(self) -> None:
        super()._prepare()
        degree = np.maximum(self.degree, 1.0)
        self.transition = (self.adjacency @ sp.diags(1.0 / degree)).tocsr()
        self.restart = float(self.config.get("restart", 0.5))
        self.iterations = int(self.config.get("iterations", 40))
        n = self.transition.shape[0]
        self.baseline = self._walk(np.full(n, 1.0 / max(n, 1))) if n else np.zeros(0)

    def _walk(self, start: np.ndarray) -> np.ndarray:
        walk = start.copy()
        for _ in range(self.iterations):
            walk = self.restart * start + (1.0 - self.restart) * (self.transition @ walk)
        return walk

    def gene_scores(self, disease: str) -> np.ndarray | None:
        seeds, _ = self.effective_seeds(disease)
        seeds = np.where(self.in_network, seeds, 0.0)
        if seeds.sum() == 0:
            return None
        walk = self._walk(seeds / seeds.sum())
        return np.log((walk + 1e-9) / (self.baseline + 1e-9))

    def vector(self, disease: str) -> ScoreVector:
        n_drugs = self.tier.shape[0]
        hub = self.gene_scores(disease)
        if hub is None:
            return ScoreVector(np.zeros(n_drugs, dtype=np.float64), np.zeros(n_drugs, dtype=bool))
        floor = float(hub.min()) - 1.0
        return ScoreVector(max_by_row(self.targets, hub, floor), self.network_assessable.copy())


class PathwayOverlap(SupportBase):
    """Reactome pathways shared by a drug's targets and a disease's seeds. Used for explanation, as the brief asks."""

    name = "pathway_overlap"

    def _prepare(self) -> None:
        super()._prepare()
        assert self.graph is not None
        self.gene_pathway = self.graph.relations["gene_pathway"].tocsr()

    def shared(self, disease: str, drug: str, top: int = 5) -> list[str]:
        assert self.graph is not None
        index = self.graph.index("drug").get(drug)
        if index is None or self.gene_pathway.nnz == 0:
            return []
        seeds = np.flatnonzero(self.seed_scores(disease))
        if len(seeds) == 0:
            return []
        targets = self.tier[index].indices
        target_paths = set(self.gene_pathway[targets].indices.tolist())
        seed_paths = self.gene_pathway[seeds].sum(axis=0)
        counts = np.asarray(seed_paths).ravel()
        names = self.graph.nodes["pathway"]
        shared = sorted(((counts[p], names[p]) for p in target_paths if counts[p] > 0), key=lambda x: (-x[0], x[1]))
        return [name for _, name in shared[:top]]

    def vector(self, disease: str) -> ScoreVector:
        assert self.graph is not None
        seeds = np.flatnonzero(self.seed_scores(disease))
        n_drugs = self.tier.shape[0]
        if len(seeds) == 0 or self.gene_pathway.nnz == 0:
            return ScoreVector(np.zeros(n_drugs), self.has_target.copy())
        seed_paths = (np.asarray(self.gene_pathway[seeds].sum(axis=0)).ravel() > 0).astype(np.float64)
        per_gene = np.asarray(self.gene_pathway @ seed_paths).ravel()
        targets = self.tier.copy()
        targets.data[:] = 1.0
        return ScoreVector(np.asarray(targets @ per_gene).ravel(), self.has_target.copy())
