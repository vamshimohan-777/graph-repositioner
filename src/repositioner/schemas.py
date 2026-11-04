"""Data contracts for the main tables, checked with Pandera."""

from __future__ import annotations

from pathlib import Path

import pandera.polars as pa
import polars as pl

from repositioner.config import Settings
from repositioner.graph.ledger import INDEPENDENT, LABEL, PREDICATES, STRUCTURE, TRIAL_DERIVED, ledger_file

NCT_PATTERN = r"^NCT\d{8}$"
ENSEMBL_GENE = r"^ENSG\d+$"


class TrialTable(pa.DataFrameModel):
    nct_id: str = pa.Field(str_matches=NCT_PATTERN, unique=True)
    study_type: str = pa.Field(nullable=True)
    overall_status: str = pa.Field(nullable=True)
    first_posted: pl.Date = pa.Field(nullable=True)
    has_results: bool


class InterventionTable(pa.DataFrameModel):
    nct_id: str = pa.Field(str_matches=NCT_PATTERN)
    idx: pl.Int32 = pa.Field(ge=0)
    name: str


class DrugMentionTable(pa.DataFrameModel):
    nct_id: str = pa.Field(str_matches=NCT_PATTERN)
    role: str = pa.Field(isin=["experimental", "comparator", "other", "unknown"])
    status: str = pa.Field(isin=["resolved", "non_drug", "placebo", "ambiguous", "unresolved"])
    confidence: float = pa.Field(nullable=True, ge=0, le=1)


class TrialEvidenceTable(pa.DataFrameModel):
    nct_id: str
    pharm_entity: str
    disease_id: str
    role: str = pa.Field(isin=["experimental", "comparator", "other", "unknown"])
    first_posted: pl.Date
    date_basis: str = pa.Field(isin=["first_posted", "start_date"])
    outcome: str = pa.Field(isin=["positive", "negative", "safety_stop", "administrative_stop", "unknown"])
    condition_role: str = pa.Field(isin=["target", "population", "comorbidity"])


class LedgerTable(pa.DataFrameModel):
    edge_id: str
    subject_id: str
    predicate: str = pa.Field(isin=list(PREDICATES))
    object_id: str
    source: str
    source_version: str
    valid_from_basis: str = pa.Field(isin=["first_posted", "publication_year", "release_date", "undated"])
    leakage_class: str = pa.Field(isin=[INDEPENDENT, TRIAL_DERIVED, STRUCTURE, LABEL])
    licence_tag: str


class GeneAssociationTable(LedgerTable):
    subject_id: str = pa.Field(str_matches=ENSEMBL_GENE)
    weight: float = pa.Field(ge=0, le=1)


def _validate(path: Path, model) -> list[str]:
    if not path.exists():
        return [f"missing: {path}"]
    try:
        model.validate(pl.read_parquet(path))
    except Exception as exc:  # pandera raises several schema error types; report them all the same way
        return [f"{path.name}: {str(exc)[:500]}"]
    return []


def validate_all(settings: Settings) -> list[str]:
    """Check every contract, returning a list of problems. Empty means all tables conform."""
    version = settings.current_version("ctgov")
    staged = settings.paths.staged("ctgov", version)
    problems = _validate(staged / "trials.parquet", TrialTable)
    problems += _validate(staged / "interventions.parquet", InterventionTable)
    problems += _validate(settings.paths.resolved / "drug_mentions.parquet", DrugMentionTable)
    problems += _validate(settings.paths.trials / "trial_evidence.parquet", TrialEvidenceTable)
    for predicate in PREDICATES:
        path = ledger_file(settings, predicate)
        if path.exists():
            model = GeneAssociationTable if predicate == "gene_associated_with_disease" else LedgerTable
            problems += _validate(path, model)
    return problems


def assert_no_orphans(settings: Settings) -> list[str]:
    """Edges must point at known drugs and genes. Returns the problems found."""
    from repositioner.dbutil import connect, read_parquet

    problems = []
    con = connect()
    entities = read_parquet(settings.paths.biology / "drug_entities.parquet")
    version = settings.current_version("opentargets")
    genes = read_parquet(settings.paths.staged("opentargets", version) / "genes.parquet")
    path = ledger_file(settings, "drug_acts_on_gene")
    if path.exists():
        orphans = con.execute(
            f"""SELECT count(*) FROM {read_parquet(path)} e
                ANTI JOIN {entities} d ON e.subject_id = d.pharm_entity"""
        ).fetchone()[0]
        if orphans:
            problems.append(f"drug_acts_on_gene: {orphans} edges from unknown drugs")
        orphans = con.execute(
            f"""SELECT count(*) FROM {read_parquet(path)} e
                ANTI JOIN {genes} g ON e.object_id = g.gene_id"""
        ).fetchone()[0]
        if orphans:
            problems.append(f"drug_acts_on_gene: {orphans} edges to unknown genes")
    return problems
