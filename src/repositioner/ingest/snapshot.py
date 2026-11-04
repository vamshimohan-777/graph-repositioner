"""Download pinned source versions, hash them and record a manifest.

The Open Targets FTP listing sometimes comes back empty and downloads occasionally truncate, so listing
is retried and every Parquet file is validated before it is accepted.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from repositioner.config import Settings, VersionSpec

USER_AGENT = "graph-repositioner/0.1"
CHUNK = 1024 * 1024
DOWNLOAD_WORKERS = 6


class SnapshotError(RuntimeError):
    pass


class LicenceError(RuntimeError):
    pass


def assert_allowed(settings: Settings, source: str, profile: str) -> None:
    """Refuse a source that the active licence profile does not include."""
    if source not in settings.sources.sources:
        raise LicenceError(f"unknown source: {source}")
    if source not in settings.allowed_sources(profile):
        spec = settings.sources.sources[source]
        raise LicenceError(f"source {source} ({spec.licence}) is not allowed under profile {profile}")


def _request(url: str, timeout: int = 120):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 - URLs come from sources.yaml


def _is_valid_parquet(path: Path) -> bool:
    size = path.stat().st_size
    if size < 12:
        return False
    with path.open("rb") as handle:
        head = handle.read(4)
        handle.seek(-4, 2)
        return head == b"PAR1" and handle.read(4) == b"PAR1"


def download(url: str, dest: Path, retries: int = 5, sleep: float = 5.0) -> tuple[str, int]:
    """Download atomically with retries, returning the SHA-256 and size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            digest = hashlib.sha256()
            size = 0
            with _request(url) as response, temp.open("wb") as out:
                while chunk := response.read(CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
            if dest.suffix == ".parquet" and not _is_valid_parquet(temp):
                raise SnapshotError(f"truncated or invalid Parquet from {url}")
            temp.replace(dest)
            return digest.hexdigest(), size
        except (OSError, urllib.error.URLError, SnapshotError) as exc:
            last_error = exc
            temp.unlink(missing_ok=True)
            time.sleep(sleep * (attempt + 1))
    raise SnapshotError(f"failed to download {url}: {last_error}")


def list_parquet(url: str, retries: int = 6, sleep: float = 5.0) -> list[str]:
    """List Parquet files in an FTP-style HTML directory, retrying empty responses."""
    url = url.rstrip("/") + "/"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with _request(url, timeout=60) as response:
                html = response.read().decode("utf8", "replace")
            names = sorted(set(re.findall(r'href="([^"?/]+\.parquet)"', html)))
            if names:
                return names
            last_error = SnapshotError(f"empty listing at {url}")
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
        time.sleep(sleep * (attempt + 1))
    raise SnapshotError(f"no Parquet files listed at {url}: {last_error}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(settings: Settings, source: str, version: str) -> Path:
    return settings.paths.raw(source, version) / "manifest.json"


def load_manifest(settings: Settings, source: str, version: str) -> dict:
    path = manifest_path(settings, source, version)
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    spec = settings.sources.sources[source]
    return {
        "source": source,
        "version": version,
        "release_date": spec.versions[version].release_date.isoformat(),
        "licence": spec.licence,
        "share_alike": spec.share_alike,
        "files": {},
    }


def _save_manifest(settings: Settings, manifest: dict) -> None:
    path = manifest_path(settings, manifest["source"], manifest["version"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf8")


def _record(manifest: dict, relative: str, url: str, sha256: str, size: int) -> None:
    manifest["files"][relative] = {
        "url": url,
        "sha256": sha256,
        "bytes": size,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _version_spec(settings: Settings, source: str, version: str | None) -> tuple[str, VersionSpec]:
    spec = settings.sources.sources[source]
    chosen = version or spec.current
    if chosen not in spec.versions:
        raise SnapshotError(f"{source} has no pinned version {chosen}")
    return chosen, spec.versions[chosen]


def snapshot_source(
    settings: Settings,
    source: str,
    version: str | None = None,
    profile: str = "commercial_safe",
    datasets: list[str] | None = None,
    force: bool = False,
) -> dict:
    """Download a pinned version. Existing files recorded in the manifest are kept unless forced."""
    assert_allowed(settings, source, profile)
    chosen, vspec = _version_spec(settings, source, version)
    manifest = load_manifest(settings, source, chosen)
    root = settings.paths.raw(source, chosen)
    if vspec.manual:
        raise SnapshotError(f"{source} is a manual source. Place its files under {root}, then run register")

    for item in vspec.files:
        target = root / item.name
        if target.exists() and item.name in manifest["files"] and not force:
            continue
        digest, size = download(item.url, target)
        _record(manifest, item.name, item.url, digest, size)
        _save_manifest(settings, manifest)

    wanted = set(datasets) if datasets else None
    for name in vspec.directories:
        if wanted is not None and name not in wanted:
            continue
        base = f"{vspec.directory_base}/{name}"
        listed = list_parquet(base)
        # Every stage reads a whole directory, so a stray part would silently double a table.
        stray = sorted({path.name for path in (root / name).glob("*.parquet")} - set(listed))
        if stray:
            raise SnapshotError(f"{source} {chosen} {name}: parts not in the release listing: {stray[:5]}")
        pending = [
            part
            for part in listed
            if force or not ((root / name / part).exists() and f"{name}/{part}" in manifest["files"])
        ]
        # Older releases split small tables into hundreds of tiny part files, so these download concurrently.
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            futures = {pool.submit(download, f"{base}/{part}", root / name / part): part for part in pending}
            for future in as_completed(futures):
                part = futures[future]
                digest, size = future.result()
                _record(manifest, f"{name}/{part}", f"{base}/{part}", digest, size)
                _save_manifest(settings, manifest)

    _save_manifest(settings, manifest)
    return manifest


def register_local(settings: Settings, source: str, version: str | None, name: str, local: Path) -> dict:
    """Record a file or directory that was obtained by hand, such as a manual source."""
    chosen, _ = _version_spec(settings, source, version)
    manifest = load_manifest(settings, source, chosen)
    root = settings.paths.raw(source, chosen)
    files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
    if not files:
        raise SnapshotError(f"nothing to register at {local}")
    for path in files:
        relative = name if local.is_file() else f"{name}/{path.relative_to(local).as_posix()}"
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != target.resolve():
            shutil.copy2(path, target)
        _record(manifest, relative, f"local:{path.name}", sha256_file(target), target.stat().st_size)
    _save_manifest(settings, manifest)
    return manifest


def verify_snapshot(settings: Settings, source: str, version: str | None = None) -> list[str]:
    """Recompute hashes. Returns a list of problems, empty when the snapshot reproduces."""
    chosen, _ = _version_spec(settings, source, version)
    manifest_file = manifest_path(settings, source, chosen)
    if not manifest_file.exists():
        return [f"{source} {chosen}: no manifest"]
    manifest = json.loads(manifest_file.read_text(encoding="utf8"))
    problems = []
    root = settings.paths.raw(source, chosen)
    for relative, entry in manifest["files"].items():
        path = root / relative
        if not path.exists():
            problems.append(f"{source} {chosen}: missing {relative}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"{source} {chosen}: hash mismatch for {relative}")
    return problems
