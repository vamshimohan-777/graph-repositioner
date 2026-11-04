"""Stage Open Targets tables into flat, typed Parquet.

Layouts and field names were checked against release 26.09. Historical mechanism tables (22.11 to 24.09)
use a camelCase directory name but the same columns.
"""

from __future__ import annotations

from pathlib import Path

from repositioner.config import Settings
from repositioner.dbutil import connect, glob_parquet, posix

# Genetic evidence tables that may state whether a disease arises from loss or gain of function.
DIRECTION_DATASETS = {
    "evidence_gene2phenotype": "gene2phenotype",
    "evidence_orphanet": "orphanet",
    "evidence_gene_burden": "gene_burden",
    "evidence_uniprot_variants": "uniprot_variants",
    "evidence_eva": "eva",
}


def _raw(settings: Settings, version: str, dataset: str) -> Path:
    return settings.paths.raw("opentargets", version) / dataset


def _has(directory: Path) -> bool:
    return directory.exists() and any(directory.glob("*.parquet"))


def stage_opentargets(settings: Settings, version: str | None = None) -> dict[str, int]:
    """Stage every dataset that has been downloaded. Required datasets raise if missing."""
    chosen = version or settings.current_version("opentargets")
    out = settings.paths.staged("opentargets", chosen)
    out.mkdir(parents=True, exist_ok=True)
    con = connect()
    counts: dict[str, int] = {}

    def copy(name: str, sql: str) -> None:
        target = posix(out / f"{name}.parquet")
        con.execute(f"COPY ({sql}) TO '{target}' (FORMAT parquet)")
        counts[name] = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]

    def require(dataset: str) -> str:
        directory = _raw(settings, chosen, dataset)
        if not _has(directory):
            raise FileNotFoundError(f"missing Open Targets dataset {dataset} under {directory}")
        return glob_parquet(directory)

    molecule = require("drug_molecule")
    copy(
        "drugs",
        f"""
        WITH m AS (SELECT * FROM {molecule})
        SELECT m.id AS drug_id,
               m.name AS name,
               coalesce(m.parentId, m.id) AS parent_id,
               m.inchiKey AS inchi_key,
               coalesce(substr(coalesce(p.inchiKey, CASE WHEN m.parentId IS NULL THEN m.inchiKey END), 1, 14),
                        coalesce(m.parentId, m.id)) AS pharm_entity,
               m.drugType AS drug_type,
               m.maximumClinicalStage AS max_stage,
               coalesce(p.canonicalSmiles, m.canonicalSmiles) AS smiles,
               list_transform(coalesce(m.synonyms, []), lambda x: x.label) AS synonyms,
               list_transform(coalesce(m.tradeNames, []), lambda x: x.label) AS trade_names
        FROM m LEFT JOIN m AS p ON m.parentId = p.id
        ORDER BY drug_id
        """,
    )

    disease = require("disease")
    copy(
        "diseases",
        f"""
        WITH d AS (SELECT * FROM {disease})
        SELECT d.id AS disease_id,
               d.name AS name,
               coalesce(d.parents, []) AS parents,
               coalesce(d.ancestors, []) AS ancestors,
               coalesce(d.descendants, []) AS descendants,
               coalesce(d.therapeuticAreas, []) AS therapeutic_area_ids,
               coalesce(d.exactSynonyms, []) AS exact_synonyms,
               list_concat(coalesce(d.relatedSynonyms, []), coalesce(d.narrowSynonyms, []),
                           coalesce(d.broadSynonyms, [])) AS other_synonyms,
               list_transform(
                   list_filter(coalesce(d.dbXRefs, []), lambda x: starts_with(x, 'MESH:')),
                   lambda x: replace(x, 'MESH:', '')) AS mesh_ids,
               list_transform(
                   list_filter(coalesce(d.dbXRefs, []), lambda x: starts_with(x, 'OMIM:')),
                   lambda x: replace(x, 'OMIM:', 'OMIM_')) AS omim_ids
        FROM d ORDER BY disease_id
        """,
    )

    target = require("target")
    copy(
        "genes",
        f"""
        SELECT id AS gene_id,
               approvedSymbol AS symbol,
               biotype,
               list_transform(
                   list_filter(coalesce(proteinIds, []), lambda x: starts_with(x.id, 'ENSP')),
                   lambda x: x.id) AS ensembl_proteins,
               list_transform(
                   list_filter(coalesce(proteinIds, []), lambda x: starts_with(x.source, 'uniprot')),
                   lambda x: x.id) AS uniprot_ids
        FROM {target} ORDER BY gene_id
        """,
    )
    copy(
        "gene_pathways",
        f"""
        SELECT DISTINCT id AS gene_id, p.pathwayId AS pathway_id, p.pathway AS pathway_name,
               p.topLevelTerm AS top_level_term
        FROM (SELECT id, unnest(pathways) AS p FROM {target})
        WHERE p.pathwayId IS NOT NULL
        ORDER BY gene_id, pathway_id
        """,
    )

    report = require("clinical_report")
    copy(
        "reports",
        f"""
        SELECT CASE WHEN origin = 'CLINICAL_TRIAL' THEN upper(id) ELSE id END AS report_id,
               origin, source, type AS report_type, clinicalStage AS stage,
               trialPhase AS trial_phase, trialOverallStatus AS trial_status,
               trialWhyStopped AS why_stopped,
               coalesce(trialStopReasonCategories, []) AS stop_categories,
               trialStudyType AS study_type, trialPrimaryPurpose AS purpose,
               trialStartDate AS start_date,
               coalesce(qualityControls, []) AS quality_controls
        FROM {report}
        """,
    )
    copy(
        "report_drugs",
        f"""
        SELECT report_id, d.drugId AS drug_id, d.drugFromSource AS drug_text
        FROM (SELECT CASE WHEN origin = 'CLINICAL_TRIAL' THEN upper(id) ELSE id END AS report_id,
                     unnest(drugs) AS d FROM {report})
        """,
    )
    copy(
        "report_diseases",
        f"""
        SELECT report_id, d.diseaseId AS disease_id, d.diseaseFromSource AS disease_text
        FROM (SELECT CASE WHEN origin = 'CLINICAL_TRIAL' THEN upper(id) ELSE id END AS report_id,
                     unnest(diseases) AS d FROM {report})
        """,
    )

    indication = require("clinical_indication")
    copy(
        "indications",
        f"""
        SELECT drugId AS drug_id, diseaseId AS disease_id, maxClinicalStage AS max_stage,
               list_transform(coalesce(clinicalReportIds, []),
                              lambda x: CASE WHEN starts_with(x, 'nct') THEN upper(x) ELSE x END) AS report_ids
        FROM {indication}
        """,
    )

    mechanism = require("drug_mechanism_of_action")
    copy("mechanisms", _mechanism_sql(mechanism))

    interaction = require("interaction")
    copy(
        "interactions",
        f"""
        SELECT DISTINCT least(targetA, targetB) AS gene_a, greatest(targetA, targetB) AS gene_b,
               sourceDatabase AS source, scoring AS score
        FROM {interaction}
        WHERE targetA LIKE 'ENSG%' AND targetB LIKE 'ENSG%' AND targetA <> targetB
          AND sourceDatabase <> 'string'
        """,
    )

    optional = {
        "disease_phenotype": (
            "disease_phenotypes",
            "SELECT DISTINCT disease AS disease_id, phenotype AS phenotype_id FROM {src}",
        ),
        "drug_warning": (
            "drug_warnings",
            """
            SELECT DISTINCT c AS chembl_id, warningType AS warning_type, toxicityClass AS toxicity_class,
                   year, country
            FROM (SELECT unnest(chemblIds) AS c, warningType, toxicityClass, year, country FROM {src})
            """,
        ),
        "target_safety_event": (
            "target_safety",
            "SELECT DISTINCT targetId AS gene_id, event, datasource FROM {src} WHERE event IS NOT NULL",
        ),
        "openfda_significant_adverse_drug_reactions": (
            "adverse_reactions",
            "SELECT chembl_id, event, count, llr FROM {src}",
        ),
        "evidence_gene2phenotype": (
            "gene2phenotype",
            """
            SELECT targetId AS gene_id, diseaseId AS disease_id, directionOnTarget AS direction_on_target,
                   directionOnTrait AS direction_on_trait, allelicRequirements AS allelic_requirements,
                   variantFunctionalConsequenceId AS consequence, confidence, literature
            FROM {src}
            """,
        ),
    }
    for dataset, (name, template) in optional.items():
        directory = _raw(settings, chosen, dataset)
        if _has(directory):
            copy(name, template.format(src=glob_parquet(directory)))

    # Direction on target from every genetic evidence table that records it. A table without the column adds nothing.
    direction_parts = []
    for dataset, label in DIRECTION_DATASETS.items():
        directory = _raw(settings, chosen, dataset)
        if not _has(directory):
            continue
        source = glob_parquet(directory)
        columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
        if {"targetId", "diseaseId", "directionOnTarget"} <= columns:
            direction_parts.append(
                f"""SELECT targetId AS gene_id, diseaseId AS disease_id, directionOnTarget AS direction_on_target,
                          '{label}' AS source
                   FROM {source} WHERE directionOnTarget IS NOT NULL"""
            )
    if direction_parts:
        copy("direction_evidence", " UNION ALL ".join(direction_parts))
    return counts


def _mechanism_sql(source: str) -> str:
    return f"""
        SELECT DISTINCT chembl_id, gene_id, action_type, mechanism
        FROM (
            SELECT chembl_id, unnest(targets) AS gene_id, action_type, mechanism
            FROM (
                SELECT unnest(chemblIds) AS chembl_id, targets, actionType AS action_type,
                       mechanismOfAction AS mechanism
                FROM {source}
            )
        )
        WHERE gene_id LIKE 'ENSG%'
    """


def stage_historical_mechanisms(settings: Settings) -> dict[str, int]:
    """Stage each downloaded historical release of the mechanism table."""
    con = connect()
    counts: dict[str, int] = {}
    spec = settings.sources.sources["opentargets_mechanism"]
    for version in spec.versions:
        directory = settings.paths.raw("opentargets_mechanism", version) / "mechanismOfAction"
        if not _has(directory):
            continue
        out = settings.paths.staged("opentargets_mechanism", version)
        out.mkdir(parents=True, exist_ok=True)
        target = posix(out / "mechanisms.parquet")
        con.execute(f"COPY ({_mechanism_sql(glob_parquet(directory))}) TO '{target}' (FORMAT parquet)")
        counts[version] = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
    return counts
