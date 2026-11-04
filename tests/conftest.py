"""Shared fixtures. The pipeline runs once per session against the synthetic world."""

from __future__ import annotations

from pathlib import Path

import pytest

from repositioner.config import Settings, repo_root
from tests.fixtures.world import run_pipeline, write_world


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """The synthetic world, with every pipeline stage run up to the ledger."""
    root = tmp_path_factory.mktemp("world")
    settings, handles = write_world(root)
    results = run_pipeline(settings, handles["trials_path"])
    return settings, handles, results


@pytest.fixture(scope="session")
def settings(built) -> Settings:
    return built[0]


@pytest.fixture(scope="session")
def handles(built) -> dict:
    return built[1]


@pytest.fixture(scope="session")
def scope(settings):
    from repositioner.resolve.scope import load_scope

    return load_scope(settings)


@pytest.fixture()
def real_settings(tmp_path: Path) -> Settings:
    """The shipped configuration against an empty data directory."""
    return Settings(config_dir=repo_root() / "configs", curation_dir=repo_root() / "curation", data_root=tmp_path)
