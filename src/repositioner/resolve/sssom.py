"""Read and write mapping tables in SSSOM TSV form."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ["subject_label", "predicate_id", "object_id", "mapping_justification", "author_label", "comment"]
NON_DRUG = "gr:non_drug"
NOT_A_DISEASE = "gr:not_a_disease"


@dataclass(frozen=True)
class Mapping:
    subject_label: str
    object_id: str
    justification: str
    author: str
    comment: str


def read_sssom(path: Path) -> dict[str, list[Mapping]]:
    """Read curated mappings keyed by subject label. Comment lines starting with # are skipped."""
    mappings: dict[str, list[Mapping]] = defaultdict(list)
    if not path.exists():
        return mappings
    with path.open(encoding="utf8", newline="") as handle:
        rows = (line for line in handle if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            subject = (row.get("subject_label") or "").strip().lower()
            target = (row.get("object_id") or "").strip()
            if subject and target:
                mappings[subject].append(
                    Mapping(
                        subject,
                        target,
                        row.get("mapping_justification") or "",
                        row.get("author_label") or "",
                        row.get("comment") or "",
                    )
                )
    return mappings


def write_sssom(path: Path, rows: list[dict], header_comment: str = "") -> None:
    """Write generated mappings, for review and for sharing as a standard file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        if header_comment:
            handle.write(f"# {header_comment}\n")
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
