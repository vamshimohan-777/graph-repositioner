"""The in-memory result of materialising a graph."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Holdout:
    """What to hide from trial-derived edges. Groups close over their whole disease set."""

    groups: frozenset[str] = frozenset()
    diseases: frozenset[str] = frozenset()
    drugs: frozenset[str] = frozenset()
    pairs: frozenset[tuple[str, str]] = frozenset()

    def describe(self) -> dict[str, list]:
        return {
            "groups": sorted(self.groups),
            "diseases": sorted(self.diseases),
            "drugs": sorted(self.drugs),
            "pairs": sorted(list(pair) for pair in self.pairs),
        }


@dataclass
class ProvenanceEntry:
    relation: str
    source: str
    source_version: str
    leakage_class: str
    licence_tag: str
    n_edges: int
    max_valid_from: str | None
    n_undated: int = 0
    version_fallback: bool = False


@dataclass
class GraphBundle:
    as_of: date
    axis: str
    profile: str
    mode: str
    holdout: Holdout
    nodes: dict[str, list[str]]
    relations: dict[str, sp.csr_matrix]
    groups: dict[str, frozenset[str]]
    provenance: list[ProvenanceEntry] = field(default_factory=list)
    tables: dict[str, list[dict]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    _index: dict[str, dict[str, int]] = field(default_factory=dict, repr=False)

    def index(self, node_type: str) -> dict[str, int]:
        if node_type not in self._index:
            self._index[node_type] = {name: i for i, name in enumerate(self.nodes.get(node_type, []))}
        return self._index[node_type]

    def members(self, disease_or_group: str) -> frozenset[str]:
        """The disease IDs behind a group, or the disease itself."""
        return self.groups.get(disease_or_group, frozenset({disease_or_group}))

    def member_indices(self, disease_or_group: str) -> np.ndarray:
        index = self.index("disease")
        return np.array(sorted(index[d] for d in self.members(disease_or_group) if d in index), dtype=np.int64)

    def compute_hash(self) -> str:
        """A deterministic content hash: same inputs give the same hash."""
        digest = hashlib.sha256()
        header = {
            "as_of": self.as_of.isoformat(),
            "axis": self.axis,
            "profile": self.profile,
            "mode": self.mode,
            "holdout": self.holdout.describe(),
            "trial_edge_mode": self.meta.get("trial_edge_mode"),
        }
        digest.update(json.dumps(header, sort_keys=True).encode())
        for node_type in sorted(self.nodes):
            digest.update(node_type.encode())
            digest.update("\n".join(self.nodes[node_type]).encode())
        for name in sorted(self.relations):
            matrix = self.relations[name].tocsr().copy()
            matrix.sort_indices()
            digest.update(name.encode())
            digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
            digest.update(matrix.indptr.astype(np.int64).tobytes())
            digest.update(matrix.indices.astype(np.int64).tobytes())
            digest.update(matrix.data.astype(np.float64).tobytes())
        self.content_hash = digest.hexdigest()
        return self.content_hash

    def save(self, root: Path) -> Path:
        """Write to root/<hash>/ as sparse matrices plus JSON."""
        target = root / (self.content_hash or self.compute_hash())
        target.mkdir(parents=True, exist_ok=True)
        for name, matrix in self.relations.items():
            sp.save_npz(target / f"{name.replace(':', '__')}.npz", matrix.tocsr())
        payload = {
            "as_of": self.as_of.isoformat(),
            "axis": self.axis,
            "profile": self.profile,
            "mode": self.mode,
            "holdout": self.holdout.describe(),
            "nodes": self.nodes,
            "relations": sorted(self.relations),
            "groups": {key: sorted(value) for key, value in self.groups.items()},
            "provenance": [vars(entry) for entry in self.provenance],
            "tables": self.tables,
            "meta": self.meta,
            "content_hash": self.content_hash,
        }
        (target / "bundle.json").write_text(json.dumps(payload, default=str), encoding="utf8")
        return target

    @classmethod
    def load(cls, directory: Path) -> GraphBundle:
        payload = json.loads((directory / "bundle.json").read_text(encoding="utf8"))
        holdout = payload["holdout"]
        relations = {
            name: sp.load_npz(directory / f"{name.replace(':', '__')}.npz").tocsr() for name in payload["relations"]
        }
        return cls(
            as_of=date.fromisoformat(payload["as_of"]),
            axis=payload["axis"],
            profile=payload["profile"],
            mode=payload["mode"],
            holdout=Holdout(
                frozenset(holdout["groups"]),
                frozenset(holdout["diseases"]),
                frozenset(holdout["drugs"]),
                frozenset(tuple(p) for p in holdout["pairs"]),
            ),
            nodes=payload["nodes"],
            relations=relations,
            groups={key: frozenset(value) for key, value in payload["groups"].items()},
            provenance=[ProvenanceEntry(**entry) for entry in payload["provenance"]],
            tables=payload["tables"],
            meta=payload["meta"],
            content_hash=payload["content_hash"],
        )


def sparse_from_rows(
    rows: list[tuple[int, int, float]], shape: tuple[int, int], aggregate: str = "max"
) -> sp.csr_matrix:
    """Build a CSR matrix from (row, column, value), resolving duplicates with max rather than sum."""
    if not rows:
        return sp.csr_matrix(shape, dtype=np.float64)
    best: dict[tuple[int, int], float] = {}
    for i, j, value in rows:
        key = (i, j)
        if key not in best or (aggregate == "max" and value > best[key]) or (aggregate == "min" and value < best[key]):
            best[key] = value
    ordered = sorted(best.items())
    data = np.array([value for _, value in ordered], dtype=np.float64)
    row = np.array([key[0] for key, _ in ordered], dtype=np.int64)
    col = np.array([key[1] for key, _ in ordered], dtype=np.int64)
    return sp.csr_matrix((data, (row, col)), shape=shape)
