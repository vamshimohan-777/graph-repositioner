"""E6: blinded clinician review. Candidates are mixed with decoys, and reviewers do not know which is which.

Decoys are matched low-support drugs from the same group, with the same drug type and a similar attention band, so
that a rating difference reflects the biology and not how familiar a drug is. The key file must stay with whoever runs
the analysis and must not go to reviewers.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

from repositioner.config import Settings
from repositioner.evaluate.metrics import mann_whitney_p

CANDIDATE_TIERS = ("S-A", "S-B")
RATINGS = ("mechanism", "paediatric_feasibility", "prior_evidence")


def build_review_packet(
    settings: Settings,
    release_db: Path,
    out_dir: Path,
    per_group: int = 10,
    decoys_per_candidate: float = 1.0,
    seed: int = 17,
) -> dict[str, int]:
    """Write a blinded packet for reviewers, a separate key, and a blank ratings file."""
    con = duckdb.connect(str(release_db), read_only=True)
    rows = con.execute(
        """SELECT "group", drug_id, drug_name, drug_type, support_tier, attention_percentile, tested_in_group, target_symbols
           FROM candidates"""
    ).fetchall()
    con.close()
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for group, drug, name, kind, tier, attention, tested, targets in rows:
        by_group[group].append(
            {
                "group": group,
                "drug": drug,
                "name": name,
                "type": kind,
                "tier": tier,
                "attention": attention,
                "tested": tested,
                "targets": targets or "",
            }
        )
    packet, key = [], []
    for group, entries in sorted(by_group.items()):
        pool = [e for e in entries if not e["tested"]]
        candidates = sorted(
            (e for e in pool if e["tier"] in CANDIDATE_TIERS), key=lambda e: (e["tier"], e["attention"], e["drug"])
        )[:per_group]
        decoy_pool = [e for e in pool if e["tier"] == "low" and e["targets"]]
        chosen_decoys: list[dict] = []
        used: set[str] = set()
        for candidate in candidates:
            for _ in range(int(round(decoys_per_candidate))):
                matches = [
                    d
                    for d in decoy_pool
                    if d["drug"] not in used
                    and d["type"] == candidate["type"]
                    and abs((d["attention"] or 0) - (candidate["attention"] or 0)) <= 0.2
                ] or [d for d in decoy_pool if d["drug"] not in used]
                if matches:
                    decoy = rng.choice(sorted(matches, key=lambda d: d["drug"]))
                    used.add(decoy["drug"])
                    chosen_decoys.append(decoy)
        mixed = [(c, "candidate") for c in candidates] + [(d, "decoy") for d in chosen_decoys]
        rng.shuffle(mixed)
        for entry, arm in mixed:
            blind = f"R{len(packet) + 1:04d}"
            packet.append({"blind_id": blind, "group": group, "drug": entry["name"], "known_targets": entry["targets"]})
            key.append({"blind_id": blind, "arm": arm, "drug_id": entry["drug"], "tier": entry["tier"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "review_packet.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["blind_id", "group", "drug", "known_targets"])
        writer.writeheader()
        writer.writerows(packet)
    with (out_dir / "review_key_do_not_share.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["blind_id", "arm", "drug_id", "tier"])
        writer.writeheader()
        writer.writerows(key)
    with (out_dir / "ratings_template.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["blind_id", "reviewer", *RATINGS])
        for row in packet:
            writer.writerow([row["blind_id"], "", "", "", ""])
    return {"items": len(packet), "candidates": sum(1 for k in key if k["arm"] == "candidate")}


def analyze_review(key_path: Path, ratings_path: Path) -> dict:
    """Compare ratings for candidates and decoys, with pairwise rank agreement between reviewers."""
    with key_path.open(encoding="utf8", newline="") as handle:
        arms = {row["blind_id"]: row["arm"] for row in csv.DictReader(handle)}
    by_reviewer: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    values: dict[str, dict[str, list[float]]] = {rating: defaultdict(list) for rating in RATINGS}
    with ratings_path.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            arm = arms.get(row.get("blind_id") or "")
            if arm is None:
                continue
            parsed = {}
            for rating in RATINGS:
                text = (row.get(rating) or "").strip()
                if text:
                    parsed[rating] = float(text)
                    values[rating][arm].append(float(text))
            by_reviewer[row.get("reviewer") or "unknown"][row["blind_id"]] = parsed
    summary = {}
    for rating in RATINGS:
        candidates = np.array(values[rating]["candidate"])
        decoys = np.array(values[rating]["decoy"])
        summary[rating] = {
            "n_candidate": len(candidates),
            "n_decoy": len(decoys),
            "mean_candidate": float(candidates.mean()) if len(candidates) else None,
            "mean_decoy": float(decoys.mean()) if len(decoys) else None,
            "mann_whitney_p": mann_whitney_p(candidates, decoys),
        }
    agreement = []
    reviewers = sorted(by_reviewer)
    for i, first in enumerate(reviewers):
        for second in reviewers[i + 1 :]:
            shared = sorted(set(by_reviewer[first]) & set(by_reviewer[second]))
            for rating in RATINGS:
                pairs = [
                    (by_reviewer[first][b][rating], by_reviewer[second][b][rating])
                    for b in shared
                    if rating in by_reviewer[first][b] and rating in by_reviewer[second][b]
                ]
                if len(pairs) >= 3:
                    x, y = np.array(pairs).T
                    if x.std() > 0 and y.std() > 0:
                        agreement.append(
                            {
                                "pair": [first, second],
                                "rating": rating,
                                "pearson": float(np.corrcoef(x, y)[0, 1]),
                                "n": len(pairs),
                            }
                        )
    return {"task": "E6", "reviewers": reviewers, "ratings": summary, "agreement": agreement}
