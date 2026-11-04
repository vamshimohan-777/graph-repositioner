"""Gene networks: STRING experimental and database channels, and a curated network.

STRING's combined score includes text mining, which can leak literature into the graph, so only the configured
channels are ever staged. The choice between networks is itself tested at Gate 3.
"""

from __future__ import annotations

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, read_parquet

LINK_SCHEMA = pa.schema(
    [
        ("gene_a", pa.string()),
        ("gene_b", pa.string()),
        ("network", pa.string()),
        ("source", pa.string()),
        ("licence_tag", pa.string()),
        ("source_version", pa.string()),
        ("score", pa.float64()),
        ("release_date", pa.date32()),
    ]
)


def build_gene_links(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    cfg = settings.graph.networks
    con = connect()
    protein_to_gene: dict[str, str] = {}
    for gene, proteins in con.execute(
        f"SELECT gene_id, ensembl_proteins FROM {read_parquet(staged / 'genes.parquet')}"
    ).fetchall():
        for protein in proteins or []:
            protein_to_gene.setdefault(protein, gene)
    counts: dict[str, int] = {}
    path = settings.paths.biology / "gene_links.parquet"
    with BatchWriter(path, LINK_SCHEMA) as writer:
        for version, spec in settings.sources.sources["string"].versions.items():
            links = settings.paths.staged("string", version) / "links.parquet"
            if not links.exists():
                continue
            written: set[tuple[str, str]] = set()
            for ensp_a, ensp_b, score in con.execute(
                f"SELECT ensp_a, ensp_b, score FROM {read_parquet(links)}"
            ).fetchall():
                gene_a = protein_to_gene.get(ensp_a.split(".", 1)[-1])
                gene_b = protein_to_gene.get(ensp_b.split(".", 1)[-1])
                if not gene_a or not gene_b or gene_a == gene_b:
                    continue
                pair = (min(gene_a, gene_b), max(gene_a, gene_b))
                if pair in written:
                    continue
                written.add(pair)
                writer.write(
                    {
                        "gene_a": pair[0],
                        "gene_b": pair[1],
                        "network": "string_physical",
                        "source": "string",
                        "licence_tag": "string",
                        "source_version": version,
                        "score": score,
                        "release_date": spec.release_date,
                    }
                )
            counts[f"string_{version}"] = len(written)
        interactions = staged / "interactions.parquet"
        if interactions.exists():
            released = settings.sources.sources["opentargets"].versions[ot].release_date
            for gene_a, gene_b, source, score in con.execute(
                f"SELECT gene_a, gene_b, source, score FROM {read_parquet(interactions)}"
            ).fetchall():
                if source not in cfg.curated_sources:
                    continue
                if source == "intact" and (score is None or score < cfg.intact_min_score):
                    continue
                writer.write(
                    {
                        "gene_a": gene_a,
                        "gene_b": gene_b,
                        "network": "curated",
                        "source": source,
                        "licence_tag": "opentargets",
                        "source_version": ot,
                        "score": score,
                        "release_date": released,
                    }
                )
                counts[source] = counts.get(source, 0) + 1
    return counts
