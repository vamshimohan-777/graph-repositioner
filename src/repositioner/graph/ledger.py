"""The evidence ledger: one provenance-carrying edge table per predicate.

Scores are never overwritten or merged here, so a fold can always be rebuilt and every number traced to its source.
Each edge has a leakage_class, and the materialiser refuses to put the wrong class into a graph.
"""

from __future__ import annotations

from pathlib import Path

from repositioner.config import Settings
from repositioner.dbutil import connect, posix, read_parquet

INDEPENDENT = "independent"
TRIAL_DERIVED = "trial_derived"
STRUCTURE = "structure"
LABEL = "label"
PREDICATES = (
    "trial_tests_drug",
    "trial_studies_disease",
    "drug_acts_on_gene",
    "gene_associated_with_disease",
    "gene_interacts_with_gene",
    "gene_member_of_pathway",
    "disease_has_phenotype",
    "disease_is_a_disease",
    "drug_similar_to_drug",
    "drug_truth_for_disease",
)
_COLUMNS = """
    md5(concat_ws('|', subject_id, predicate, object_id, source, source_version,
                  coalesce(evidence_id, ''), coalesce(valid_from::VARCHAR, ''))) AS edge_id,
    subject_id, predicate, object_id, sign, weight, attrs, source, source_version, evidence_id,
    valid_from, valid_from_basis, leakage_class, licence_tag
"""


def ledger_file(settings: Settings, predicate: str) -> Path:
    return settings.paths.ledger / f"{predicate}.parquet"


def _write(con, settings: Settings, predicate: str, select_sql: str) -> int:
    settings.paths.ledger.mkdir(parents=True, exist_ok=True)
    target = posix(ledger_file(settings, predicate))
    con.execute(
        f"""
        COPY (
            WITH e AS ({select_sql})
            SELECT {_COLUMNS} FROM e
            ORDER BY subject_id, object_id, source, source_version
        ) TO '{target}' (FORMAT parquet)
        """
    )
    return con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]


def build_ledger(settings: Settings, ctgov_version: str | None = None, ot_version: str | None = None) -> dict[str, int]:
    """Assemble the ledger from staged evidence. Missing optional inputs simply produce no edges."""
    version = ctgov_version or settings.current_version("ctgov")
    ot = ot_version or settings.current_version("opentargets")
    ot_release = settings.sources.sources["opentargets"].versions[ot].release_date.isoformat()
    ctgov = settings.paths.staged("ctgov", version)
    staged_ot = settings.paths.staged("opentargets", ot)
    biology = settings.paths.biology
    resolved = settings.paths.resolved
    labels = settings.paths.labels
    con = connect()
    counts: dict[str, int] = {}
    cfg = settings.graph.association

    counts["trial_tests_drug"] = _write(
        con,
        settings,
        "trial_tests_drug",
        f"""
        SELECT m.nct_id AS subject_id, 'trial_tests_drug' AS predicate, m.pharm_entity AS object_id,
               NULL::INTEGER AS sign, m.confidence AS weight,
               to_json(struct_pack(role := m.role, tier := m.tier, parent_id := m.parent_id))::VARCHAR AS attrs,
               'ctgov' AS source, '{version}' AS source_version, m.nct_id AS evidence_id,
               t.first_posted AS valid_from, 'first_posted' AS valid_from_basis,
               '{TRIAL_DERIVED}' AS leakage_class, 'ctgov' AS licence_tag
        FROM {read_parquet(resolved / "drug_mentions.parquet")} m
        JOIN {read_parquet(ctgov / "trials.parquet")} t USING (nct_id)
        WHERE m.pharm_entity IS NOT NULL
        """,
    )
    counts["trial_studies_disease"] = _write(
        con,
        settings,
        "trial_studies_disease",
        f"""
        SELECT l.nct_id AS subject_id, 'trial_studies_disease' AS predicate, l.disease_id AS object_id,
               NULL::INTEGER AS sign, l.confidence AS weight,
               to_json(struct_pack(method := l.method, condition := l.condition))::VARCHAR AS attrs,
               'ctgov' AS source, '{version}' AS source_version, l.nct_id AS evidence_id,
               t.first_posted AS valid_from, 'first_posted' AS valid_from_basis,
               '{TRIAL_DERIVED}' AS leakage_class, 'ctgov' AS licence_tag
        FROM {read_parquet(resolved / "condition_links.parquet")} l
        JOIN {read_parquet(ctgov / "trials.parquet")} t USING (nct_id)
        """,
    )

    targets = biology / "drug_targets.parquet"
    if targets.exists():
        counts["drug_acts_on_gene"] = _write(
            con,
            settings,
            "drug_acts_on_gene",
            f"""
            SELECT pharm_entity AS subject_id, 'drug_acts_on_gene' AS predicate, gene_id AS object_id,
                   sign, coalesce(potency, 1.0) AS weight,
                   to_json(struct_pack(tier := tier, action_type := action_type, parent_id := parent_id))::VARCHAR AS attrs,
                   source, source_version, NULL::VARCHAR AS evidence_id,
                   release_date AS valid_from, 'release_date' AS valid_from_basis,
                   '{INDEPENDENT}' AS leakage_class, licence_tag
            FROM {read_parquet(targets)}
            """,
        )

    trial_derived = "('" + "','".join(cfg.trial_derived_sources) + "')"
    association_parts = []
    open_targets = biology / "gene_disease_open_targets.parquet"
    if open_targets.exists():
        association_parts.append(
            f"SELECT *, 'opentargets' AS licence_tag, '{ot}' AS source_version FROM {read_parquet(open_targets)}"
        )
    curated = biology / "gene_disease_curated.parquet"
    if curated.exists():
        association_parts.append(
            f"""SELECT *, source AS licence_tag,
                       CASE WHEN source = 'gencc' THEN '{settings.current_version("gencc")}'
                            ELSE '{settings.current_version("sysndd")}' END AS source_version
                FROM {read_parquet(curated)}"""
        )
    sensitivity = biology / "gene_disease_sensitivity.parquet"
    if sensitivity.exists():
        # Kept apart by source and licence tag. Primary runs never select these as seeds.
        association_parts.append(
            f"""SELECT gene_id, disease_id, source, year, score, licence_tag, source_version
                FROM {read_parquet(sensitivity)}"""
        )
    if association_parts:
        union = " UNION ALL ".join(association_parts)
        # A score for year Y is cumulative through Y, so it counts as public at the end of that year.
        counts["gene_associated_with_disease"] = _write(
            con,
            settings,
            "gene_associated_with_disease",
            f"""
            SELECT gene_id AS subject_id, 'gene_associated_with_disease' AS predicate, disease_id AS object_id,
                   NULL::INTEGER AS sign, score AS weight, NULL::VARCHAR AS attrs,
                   source, source_version, NULL::VARCHAR AS evidence_id,
                   CASE WHEN year IS NULL THEN NULL ELSE make_date(year, 12, 31) END AS valid_from,
                   CASE WHEN year IS NULL THEN 'undated' ELSE 'publication_year' END AS valid_from_basis,
                   CASE WHEN source IN {trial_derived} THEN '{TRIAL_DERIVED}' ELSE '{INDEPENDENT}' END AS leakage_class,
                   licence_tag
            FROM ({union})
            """,
        )

    links = biology / "gene_links.parquet"
    if links.exists():
        counts["gene_interacts_with_gene"] = _write(
            con,
            settings,
            "gene_interacts_with_gene",
            f"""
            SELECT gene_a AS subject_id, 'gene_interacts_with_gene' AS predicate, gene_b AS object_id,
                   NULL::INTEGER AS sign, score AS weight,
                   to_json(struct_pack(network := network))::VARCHAR AS attrs,
                   source, source_version, NULL::VARCHAR AS evidence_id,
                   release_date AS valid_from, 'release_date' AS valid_from_basis,
                   '{INDEPENDENT}' AS leakage_class, licence_tag
            FROM {read_parquet(links)}
            """,
        )

    pathways = staged_ot / "gene_pathways.parquet"
    if pathways.exists():
        counts["gene_member_of_pathway"] = _write(
            con,
            settings,
            "gene_member_of_pathway",
            f"""
            SELECT gene_id AS subject_id, 'gene_member_of_pathway' AS predicate, pathway_id AS object_id,
                   NULL::INTEGER AS sign, 1.0 AS weight,
                   to_json(struct_pack(name := pathway_name, top := top_level_term))::VARCHAR AS attrs,
                   'reactome' AS source, '{ot}' AS source_version, NULL::VARCHAR AS evidence_id,
                   DATE '{ot_release}' AS valid_from, 'release_date' AS valid_from_basis,
                   '{INDEPENDENT}' AS leakage_class, 'opentargets' AS licence_tag
            FROM {read_parquet(pathways)}
            """,
        )

    phenotypes = staged_ot / "disease_phenotypes.parquet"
    if phenotypes.exists():
        counts["disease_has_phenotype"] = _write(
            con,
            settings,
            "disease_has_phenotype",
            f"""
            SELECT disease_id AS subject_id, 'disease_has_phenotype' AS predicate, phenotype_id AS object_id,
                   NULL::INTEGER AS sign, 1.0 AS weight, NULL::VARCHAR AS attrs,
                   'hpo' AS source, '{ot}' AS source_version, NULL::VARCHAR AS evidence_id,
                   DATE '{ot_release}' AS valid_from, 'release_date' AS valid_from_basis,
                   '{INDEPENDENT}' AS leakage_class, 'opentargets' AS licence_tag
            FROM {read_parquet(phenotypes)}
            """,
        )

    counts["disease_is_a_disease"] = _write(
        con,
        settings,
        "disease_is_a_disease",
        f"""
        SELECT disease_id AS subject_id, 'disease_is_a_disease' AS predicate, parent AS object_id,
               NULL::INTEGER AS sign, 1.0 AS weight, NULL::VARCHAR AS attrs,
               'open_targets_disease' AS source, '{ot}' AS source_version, NULL::VARCHAR AS evidence_id,
               DATE '{ot_release}' AS valid_from, 'release_date' AS valid_from_basis,
               '{STRUCTURE}' AS leakage_class, 'opentargets' AS licence_tag
        FROM (SELECT disease_id, unnest(parents) AS parent FROM {read_parquet(staged_ot / "diseases.parquet")})
        """,
    )

    truth = labels / "ndd_truth.parquet"
    if truth.exists():
        counts["drug_truth_for_disease"] = _write(
            con,
            settings,
            "drug_truth_for_disease",
            f"""
            SELECT pharm_entity AS subject_id, 'drug_truth_for_disease' AS predicate, "group" AS object_id,
                   NULL::INTEGER AS sign, 1.0 AS weight,
                   to_json(struct_pack(tier := tier, domain := symptom_domain, status := status))::VARCHAR AS attrs,
                   'curation' AS source, 'working' AS source_version, citation AS evidence_id,
                   date_first_known AS valid_from,
                   CASE WHEN date_first_known IS NULL THEN 'undated' ELSE 'publication_year' END AS valid_from_basis,
                   '{LABEL}' AS leakage_class, 'curation' AS licence_tag
            FROM {read_parquet(truth)}
            """,
        )
    return counts


def build_drug_similarity(settings: Settings, threshold: float = 0.7) -> int:
    """Optional: edges between structurally similar drugs. Needs RDKit."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    entities = settings.paths.biology / "drug_entities.parquet"
    ot = settings.current_version("opentargets")
    release = settings.sources.sources["opentargets"].versions[ot].release_date.isoformat()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    keys, fingerprints = [], []
    con = connect()
    for entity, smiles in con.execute(
        f"SELECT pharm_entity, smiles FROM {read_parquet(entities)} WHERE smiles IS NOT NULL ORDER BY pharm_entity"
    ).fetchall():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            keys.append(entity)
            fingerprints.append(generator.GetFingerprint(molecule))
    rows = []
    for i in range(1, len(fingerprints)):
        for j, similarity in enumerate(DataStructs.BulkTanimotoSimilarity(fingerprints[i], fingerprints[:i])):
            if similarity >= threshold:
                rows.append((keys[j], keys[i], float(similarity)))
    con.execute("CREATE TEMP TABLE sim(a VARCHAR, b VARCHAR, s DOUBLE)")
    if rows:
        con.executemany("INSERT INTO sim VALUES (?, ?, ?)", rows)
    return _write(
        con,
        settings,
        "drug_similar_to_drug",
        f"""
        SELECT a AS subject_id, 'drug_similar_to_drug' AS predicate, b AS object_id,
               NULL::INTEGER AS sign, s AS weight, NULL::VARCHAR AS attrs,
               'rdkit_morgan' AS source, '{ot}' AS source_version, NULL::VARCHAR AS evidence_id,
               DATE '{release}' AS valid_from, 'release_date' AS valid_from_basis,
               '{INDEPENDENT}' AS leakage_class, 'opentargets' AS licence_tag
        FROM sim
        """,
    )
