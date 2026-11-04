"""Configuration models and data paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


class FileSpec(BaseModel):
    name: str
    url: str


class VersionSpec(BaseModel):
    release_date: date
    files: list[FileSpec] = Field(default_factory=list)
    directory_base: str | None = None
    directories: list[str] = Field(default_factory=list)
    api: str | None = None
    manual: bool = False


class SourceSpec(BaseModel):
    licence: str
    commercial_ok: bool
    share_alike: bool = False
    optional: bool = False
    attribution: str = ""
    current: str
    versions: dict[str, VersionSpec]


class SourcesConfig(BaseModel):
    profiles: dict[str, list[str]]
    sources: dict[str, SourceSpec]


class GroupSpec(BaseModel):
    tier: Literal["A", "B"]
    label: str
    kind: Literal["polygenic", "monogenic_or_chromosomal", "heterogeneous"]
    root_ids: list[str] = Field(default_factory=list)
    pseudo_id: str | None = None
    strict_text: str
    # True where tumours are part of the disease, so a tumour beside this group is not a sign it is only the population.
    tumours_are_manifestation: bool = False


class ScopeConfig(BaseModel):
    generic_branch: str
    groups: dict[str, GroupSpec]
    symptom_domains: dict[str, str] = Field(default_factory=dict)


class AssociationConfig(BaseModel):
    seed_sources: list[str]
    # Added to the seeds only under the academic licence profile.
    academic_seed_sources: list[str] = Field(default_factory=list)
    trial_derived_sources: list[str]
    literature_sources: list[str]
    separate_sources: list[str]
    seed_threshold: float = 0.5
    source_weights: dict[str, float] = Field(default_factory=dict)
    gencc_scores: dict[str, float] = Field(default_factory=dict)
    sysndd_scores: dict[str, float] = Field(default_factory=dict)


class TrialsConfig(BaseModel):
    graph_purposes: list[str]
    intervention_types: list[str]
    include_supplements: bool = False
    hypothesis_roles: list[str]


class TargetsConfig(BaseModel):
    potent_pchembl: float = 6.5
    direct_support_tiers: list[int] = Field(default_factory=lambda: [1])


class NetworksConfig(BaseModel):
    default: str = "string_physical"
    string_channels: list[str]
    string_min_score: float = 0.4
    intact_min_score: float = 0.42
    curated_sources: list[str]
    disallowed_channels: list[str]


class AsOfConfig(BaseModel):
    version_fallback_allowed: list[str] = Field(default_factory=list)


class SmallSeedConfig(BaseModel):
    min_seeds: int = 5
    borrow_weight: float = 0.5
    borrow_top_k: int = 5
    min_phenotype_similarity: float = 0.2


class GraphConfig(BaseModel):
    association: AssociationConfig
    trials: TrialsConfig
    targets: TargetsConfig
    networks: NetworksConfig
    as_of: AsOfConfig
    small_seed: SmallSeedConfig


class EntryFold(BaseModel):
    name: str
    train_through: date
    test_start: date
    test_end: date | None = None
    sealed: bool = False
    # False for a window that overlaps others, which is reported alone and never pooled, so no event counts twice.
    pooled: bool = True


class SuccessCohort(BaseModel):
    name: str
    first_trial_from: int
    first_trial_to: int
    sealed: bool = False


class MetricsConfig(BaseModel):
    hits_at: list[int] = Field(default_factory=lambda: [25, 50, 100, 250])
    enrichment_fraction: float = 0.01
    bootstrap_samples: int = 200
    seed: int = 17
    min_positives_per_group: int = 5
    success_strata: dict[str, list[str]] = Field(default_factory=dict)


class EvalConfig(BaseModel):
    entry_folds: list[EntryFold]
    success_cohorts: list[SuccessCohort]
    regulator_sources: list[str]
    late_stages: list[str]
    metrics: MetricsConfig
    floors: dict[str, float] = Field(default_factory=dict)
    gates: dict[str, dict[str, float]] = Field(default_factory=dict)


@dataclass(frozen=True)
class DataPaths:
    root: Path

    def raw(self, source: str, version: str) -> Path:
        return self.root / "raw" / source / version

    def staged(self, source: str, version: str) -> Path:
        return self.root / "staged" / source / version

    @property
    def resolved(self) -> Path:
        return self.root / "resolved"

    @property
    def trials(self) -> Path:
        return self.root / "trials"

    @property
    def biology(self) -> Path:
        return self.root / "biology"

    @property
    def labels(self) -> Path:
        return self.root / "labels"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger"

    @property
    def graphs(self) -> Path:
        return self.root / "graphs"

    @property
    def eval(self) -> Path:
        return self.root / "eval"

    @property
    def review(self) -> Path:
        return self.root / "review"

    @property
    def releases(self) -> Path:
        return self.root / "releases"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def cache(self) -> Path:
        return self.root / "cache"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf8") as handle:
        return yaml.safe_load(handle)


class Settings:
    """All configuration for one run. Tests build this against temporary directories."""

    def __init__(
        self,
        config_dir: Path | None = None,
        curation_dir: Path | None = None,
        data_root: Path | None = None,
    ) -> None:
        base = repo_root()
        self.config_dir = Path(config_dir or os.environ.get("GR_CONFIG_DIR") or base / "configs")
        self.curation_dir = Path(curation_dir or os.environ.get("GR_CURATION_DIR") or base / "curation")
        self.paths = DataPaths(Path(data_root or os.environ.get("GR_DATA_ROOT") or base / "data"))
        self.sources = SourcesConfig.model_validate(_load_yaml(self.config_dir / "sources.yaml"))
        self.scope = ScopeConfig.model_validate(_load_yaml(self.config_dir / "scope_ndd.yaml"))
        self.graph = GraphConfig.model_validate(_load_yaml(self.config_dir / "graph.yaml"))
        self.eval = EvalConfig.model_validate(_load_yaml(self.config_dir / "eval.yaml"))
        self.models: dict[str, Any] = _load_yaml(self.config_dir / "models.yaml")

    def current_version(self, source: str) -> str:
        return self.sources.sources[source].current

    def allowed_sources(self, profile: str) -> set[str]:
        if profile not in self.sources.profiles:
            raise KeyError(f"unknown licence profile: {profile}")
        return set(self.sources.profiles[profile])
