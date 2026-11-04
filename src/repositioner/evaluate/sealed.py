"""L10: sealed windows load only with an explicit unseal, and every unseal is logged.

The sealed run should happen once, after the freeze at Gate 4. A second run has to be forced, is logged as a
deviation, and must be disclosed in the paper.
"""

from __future__ import annotations

import getpass
import json
import subprocess
from datetime import UTC, datetime

from repositioner.config import Settings, repo_root


class SealedWindowError(PermissionError):
    pass


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=repo_root(), timeout=10, check=False
        )
    except OSError:
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


class Seal:
    def __init__(self, settings: Settings) -> None:
        self.path = settings.paths.logs / "unseal.jsonl"

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf8").splitlines() if line.strip()]

    def open_window(self, window: str, sealed: bool, unseal: bool, task: str, force_rerun: bool = False) -> None:
        """Raise unless this window may be used. Development windows are always allowed."""
        if not sealed:
            return
        if not unseal:
            raise SealedWindowError(f"{window} is sealed. It needs --unseal, which is logged, and should run only once")
        earlier = [entry for entry in self.entries() if entry["window"] == window and entry["task"] == task]
        if earlier and not force_rerun:
            raise SealedWindowError(
                f"{window} was already unsealed for {task} at {earlier[0]['when']}. "
                "Another run needs --force-rerun and must be disclosed as a deviation"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "when": datetime.now(UTC).isoformat(timespec="seconds"),
            "window": window,
            "task": task,
            "user": getpass.getuser(),
            "commit": _git_commit(),
            "rerun": bool(earlier),
        }
        with self.path.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(entry) + "\n")
