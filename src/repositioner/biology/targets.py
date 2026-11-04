"""Drug targets in explicit trust tiers, with the sign of each drug's action.

Tier 1 is the curated ChEMBL mechanism. Tiers 2 (DrugCentral) and 3 (potent ChEMBL activity) add coverage but
not certainty, so they feed lower support tiers only. A drug with no target at any tier is not assessable, which
is different from low support: trofinetide, the only drug approved for Rett, is in that state.
"""

from __future__ import annotations

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet, write_rows
from repositioner.resolve.dictionary import load_dictionary
from repositioner.resolve.normalize import norm_basic

NEGATIVE_ACTIONS = {
    "INHIBITOR",
    "ANTAGONIST",
    "BLOCKER",
    "NEGATIVE ALLOSTERIC MODULATOR",
    "NEGATIVE MODULATOR",
    "INVERSE AGONIST",
    "ANTISENSE INHIBITOR",
    "RNAI INHIBITOR",
    "DEGRADER",
    "ALLOSTERIC ANTAGONIST",
    "DISRUPTING AGENT",
    "GENE EDITING NEGATIVE MODULATOR",
}
POSITIVE_ACTIONS = {
    "AGONIST",
    "PARTIAL AGONIST",
    "ACTIVATOR",
    "OPENER",
    "POSITIVE ALLOSTERIC MODULATOR",
    "POSITIVE MODULATOR",
    "STABILISER",
    "EXOGENOUS PROTEIN",
    "EXOGENOUS GENE",
    "RELEASING AGENT",
}
TARGET_SCHEMA = pa.schema(
    [
        ("pharm_entity", pa.string()),
        ("parent_id", pa.string()),
        ("gene_id", pa.string()),
        ("tier", pa.int32()),
        ("action_type", pa.string()),
        ("sign", pa.int32()),
        ("potency", pa.float64()),
        ("source", pa.string()),
        ("licence_tag", pa.string()),
        ("source_version", pa.string()),
        ("release_date", pa.date32()),
    ]
)


def action_sign(action: str | None) -> int:
    """Map an action type to -1 (reduces target function), +1 (increases it) or 0 (unknown)."""
    if not action:
        return 0
    value = action.strip().upper()
    if value in NEGATIVE_ACTIONS:
        return -1
    if value in POSITIVE_ACTIONS:
        return 1
    if "INHIBIT" in value or "ANTAGON" in value or "BLOCK" in value:
        return -1
    if "AGONIST" in value or "ACTIVAT" in value:
        return 1
    return 0


def build_drug_targets(settings: Settings, ot_version: str | None = None) -> dict[str, int]:
    """Combine all tiers and versions. Graph building chooses the right version for each cutoff."""
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    dictionary = load_dictionary(settings, ot)
    con = connect()
    rows: list[dict] = []
    counts: dict[str, int] = {}

    # Older releases can name Ensembl IDs that have since been retired. They can link to no disease, so they go, counted.
    known_genes = {
        row[0] for row in con.execute(f"SELECT gene_id FROM {read_parquet(staged / 'genes.parquet')}").fetchall()
    }
    retired = 0
    mechanism_tables = [("opentargets", ot, staged / "mechanisms.parquet")]
    for version in settings.sources.sources["opentargets_mechanism"].versions:
        mechanism_tables.append(
            (
                "opentargets_mechanism",
                version,
                settings.paths.staged("opentargets_mechanism", version) / "mechanisms.parquet",
            )
        )
    for licence, version, path in mechanism_tables:
        if not path.exists():
            continue
        released = settings.sources.sources[licence].versions[version].release_date
        for chembl_id, gene, action in con.execute(
            f"SELECT chembl_id, gene_id, action_type FROM {read_parquet(path)}"
        ).fetchall():
            hit = dictionary.entity_of(chembl_id)
            if not hit:
                continue
            if gene not in known_genes:
                retired += 1
                continue
            rows.append(
                {
                    "pharm_entity": hit[1],
                    "parent_id": hit[0],
                    "gene_id": gene,
                    "tier": 1,
                    "action_type": action,
                    "sign": action_sign(action),
                    "potency": None,
                    "source": "chembl_mechanism",
                    "licence_tag": licence,
                    "source_version": version,
                    "release_date": released,
                }
            )
    counts["tier1"] = len(rows)
    counts["tier1_retired_genes_dropped"] = retired

    genes_table = read_parquet(staged / "genes.parquet")
    symbol_to_gene = dict(con.execute(f"SELECT symbol, gene_id FROM {genes_table} WHERE symbol IS NOT NULL").fetchall())
    drugcentral_version = settings.current_version("drugcentral")
    drugcentral = settings.paths.staged("drugcentral", drugcentral_version) / "targets.parquet"
    if drugcentral.exists():
        released = settings.sources.sources["drugcentral"].versions[drugcentral_version].release_date
        before = len(rows)
        for name, symbol, action in con.execute(
            f"SELECT DISTINCT drug_name, gene_symbol, action_type FROM {read_parquet(drugcentral)}"
        ).fetchall():
            hit = dictionary.lookup(norm_basic(name))
            gene = symbol_to_gene.get(symbol)
            if not hit or not gene:
                continue
            rows.append(
                {
                    "pharm_entity": hit[1],
                    "parent_id": hit[0],
                    "gene_id": gene,
                    "tier": 2,
                    "action_type": action,
                    "sign": action_sign(action),
                    "potency": None,
                    "source": "drugcentral",
                    "licence_tag": "drugcentral",
                    "source_version": drugcentral_version,
                    "release_date": released,
                }
            )
        counts["tier2"] = len(rows) - before

    chembl_version = settings.current_version("chembl")
    potent = settings.paths.staged("chembl", chembl_version) / "potent_activity.parquet"
    if potent.exists():
        released = settings.sources.sources["chembl"].versions[chembl_version].release_date
        accession_to_gene: dict[str, str] = {}
        for gene, accessions in con.execute(f"SELECT gene_id, uniprot_ids FROM {genes_table}").fetchall():
            for accession in accessions or []:
                accession_to_gene.setdefault(accession, gene)
        before = len(rows)
        for chembl_id, accession, value in con.execute(
            f"SELECT parent_chembl_id, accession, max_pchembl FROM {read_parquet(potent)}"
        ).fetchall():
            hit = dictionary.entity_of(chembl_id)
            gene = accession_to_gene.get(accession)
            if not hit or not gene:
                continue
            rows.append(
                {
                    "pharm_entity": hit[1],
                    "parent_id": hit[0],
                    "gene_id": gene,
                    "tier": 3,
                    "action_type": None,
                    "sign": 0,
                    "potency": value,
                    "source": "chembl_activity",
                    "licence_tag": "chembl",
                    "source_version": chembl_version,
                    "release_date": released,
                }
            )
        counts["tier3"] = len(rows) - before
    write_rows(settings.paths.biology / "drug_targets.parquet", rows, TARGET_SCHEMA)
    return counts


def build_drug_entities(settings: Settings, ot_version: str | None = None) -> int:
    """One row per pharm_entity, with a display name and properties. The self-parent record supplies the name."""
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("opentargets", ot)
    target = (settings.paths.biology / "drug_entities.parquet").as_posix()
    settings.paths.biology.mkdir(parents=True, exist_ok=True)
    con = connect()
    con.execute(
        f"""
        COPY (
            SELECT pharm_entity,
                   arg_min(name, CASE WHEN drug_id = parent_id THEN 0 ELSE 1 END || lpad(length(name)::VARCHAR, 4, '0')) AS name,
                   list(DISTINCT parent_id ORDER BY parent_id) AS parent_ids,
                   list(DISTINCT drug_id ORDER BY drug_id) AS drug_ids,
                   any_value(drug_type) AS drug_type,
                   any_value(smiles) AS smiles,
                   any_value(max_stage) AS max_stage
            FROM {read_parquet(staged / "drugs.parquet")}
            WHERE name IS NOT NULL
            GROUP BY pharm_entity ORDER BY pharm_entity
        ) TO '{target}' (FORMAT parquet)
        """
    )
    return con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
