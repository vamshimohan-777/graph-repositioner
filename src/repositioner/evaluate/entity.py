"""E0: is entity resolution right? Compares resolved links with annotated gold samples."""

from __future__ import annotations

import csv
from collections import defaultdict

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.evaluate.metrics import cohen_kappa
from repositioner.resolve.dictionary import load_dictionary

NONE = "none"


def _split(value: str | None) -> set[str]:
    return {part.strip() for part in (value or "").split(";") if part.strip() and part.strip().lower() != NONE}


def _system_links(settings: Settings) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[tuple[str, int], str]]:
    con = connect()
    drugs: dict[str, set[str]] = defaultdict(set)
    roles: dict[tuple[str, int], str] = {}
    path = settings.paths.resolved / "drug_mentions.parquet"
    if path.exists():
        for nct, idx, mention, role, entity in con.execute(
            f"SELECT nct_id, idx, mention, role, pharm_entity FROM {read_parquet(path)}"
        ).fetchall():
            roles[(nct, idx)] = role
            if entity:
                drugs[mention].add(entity)
    conditions: dict[str, set[str]] = defaultdict(set)
    path = settings.paths.resolved / "condition_links.parquet"
    if path.exists():
        for text, disease in con.execute(f"SELECT DISTINCT condition, disease_id FROM {read_parquet(path)}").fetchall():
            conditions[text].add(disease)
    return drugs, conditions, roles


def _score(rows: list[dict]) -> dict:
    """Micro precision and recall over ID sets. Coverage is the share of mentions given any link."""
    predicted = sum(len(row["system"]) for row in rows)
    gold = sum(len(row["gold"]) for row in rows)
    correct = sum(len(row["system"] & row["gold"]) for row in rows)
    agreement = [row for row in rows if row["a"] is not None and row["b"] is not None]
    return {
        "mentions": len(rows),
        "precision": correct / predicted if predicted else None,
        "recall": correct / gold if gold else None,
        "coverage": sum(1 for row in rows if row["system"]) / len(rows) if rows else None,
        "kappa": cohen_kappa([row["a"] for row in agreement], [row["b"] for row in agreement]) if agreement else None,
    }


def evaluate_entities(settings: Settings) -> dict:
    """Score every annotation file. Drug IDs are compared at pharm_entity level, the level scoring uses."""
    directory = settings.curation_dir / "annotation"
    rows_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    role_rows: list[tuple[str, str]] = []
    drugs, conditions, roles = _system_links(settings)
    dictionary = load_dictionary(settings)

    def to_entities(ids: set[str]) -> set[str]:
        mapped = set()
        for chembl_id in ids:
            hit = dictionary.entity_of(chembl_id)
            mapped.add(hit[1] if hit else chembl_id)
        return mapped

    files = sorted(directory.glob("*.csv")) if directory.exists() else []
    for path in files:
        with path.open(encoding="utf8", newline="") as handle:
            for row in csv.DictReader(handle):
                kind, sample, mention = row.get("kind"), row.get("sample") or "global", row.get("mention") or ""
                if not row.get("gold"):
                    continue
                if kind == "role":
                    nct, _, idx = mention.partition(":")
                    system = roles.get((nct, int(idx))) if idx.isdigit() else None
                    role_rows.append((row["gold"].strip(), system or ""))
                    continue
                if kind == "drug":
                    system, gold = drugs.get(mention, set()), to_entities(_split(row["gold"]))
                elif kind == "condition":
                    system, gold = conditions.get(mention, set()), _split(row["gold"])
                else:
                    continue
                rows_by_key[(kind, sample)].append(
                    {
                        "system": set(system),
                        "gold": gold,
                        "a": row.get("annotator_a") or None,
                        "b": row.get("annotator_b") or None,
                    }
                )
    result = {f"{kind}_{sample}": _score(rows) for (kind, sample), rows in sorted(rows_by_key.items())}
    if role_rows:
        result["arm_role"] = {
            "checked": len(role_rows),
            "agreement": sum(gold == system for gold, system in role_rows) / len(role_rows),
        }
    return {"task": "E0", "files": [path.name for path in files], "scores": result}
