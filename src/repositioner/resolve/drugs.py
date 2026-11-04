"""Resolve registry interventions to drugs through a recorded cascade of tiers.

Manual curation always wins. Otherwise tiers run from most to least trustworthy, and each mapping records
which tier produced it. Ambiguous dictionary keys never auto-link; they go to the review queue instead.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, read_parquet, write_rows
from repositioner.resolve.dictionary import DrugDictionary, load_dictionary
from repositioner.resolve.normalize import (
    code_tokens,
    is_non_drug,
    is_placebo_like,
    norm_basic,
    norm_clean,
    split_combination,
    squash,
)
from repositioner.resolve.roles import arm_role
from repositioner.resolve.sssom import NON_DRUG, read_sssom, write_sssom

CONFIDENCE = {
    "manual": 1.0,
    "exact": 0.99,
    "cleaned": 0.95,
    "combination": 0.9,
    "other_names": 0.9,
    "code": 0.85,
    "open_targets": 0.9,
    "token": 0.8,
    "registry_mesh": 0.8,
    "pubchem": 0.75,
    "llm": 0.7,
}
MENTION_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("idx", pa.int32()),
        ("mention", pa.string()),
        ("intervention_type", pa.string()),
        ("role", pa.string()),
        ("status", pa.string()),
        ("parent_id", pa.string()),
        ("pharm_entity", pa.string()),
        ("tier", pa.string()),
        ("confidence", pa.float64()),
    ]
)
QUEUE_SCHEMA = pa.schema(
    [("mention", pa.string()), ("n", pa.int64()), ("reason", pa.string()), ("in_ndd_trial", pa.bool_())]
)
RESOLVED_TYPES = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT", "DIETARY_SUPPLEMENT"}
_WORD = re.compile(r"[a-z0-9][a-z0-9\-]*")
_NEGATING_WORDS = {"no", "non", "without", "not"}


@dataclass(frozen=True)
class Link:
    parent_id: str
    pharm_entity: str
    tier: str


class DrugResolver:
    """Stateless apart from its dictionaries, so the cascade is easy to test directly."""

    def __init__(
        self,
        dictionary: DrugDictionary,
        curated: dict | None = None,
        external_links: dict[str, dict[str, list[str]]] | None = None,
    ) -> None:
        self.dictionary = dictionary
        self.curated = curated or {}
        self.external = external_links or {}

    def _external(self, key: str, tier: str) -> list[Link]:
        hits = [self.dictionary.entity_of(i) for i in self.external.get(tier, {}).get(key, [])]
        return [Link(hit[0], hit[1], tier) for hit in hits if hit]

    def _curated(self, mention: str) -> tuple[str, list[Link]] | None:
        keys = [norm_basic(mention), norm_clean(mention), *code_tokens(mention)]
        for key in keys:
            rows = self.curated.get(key)
            if not rows:
                continue
            if any(row.object_id == NON_DRUG for row in rows):
                return "non_drug", []
            links = []
            for row in rows:
                entity = self.dictionary.entity_of(row.object_id)
                if entity:
                    links.append(Link(entity[0], entity[1], "manual"))
            if links:
                return "resolved", links
        return None

    def _tiered(self, key: str, tier: str) -> list[Link]:
        hit = self.dictionary.lookup(key)
        return [Link(hit[0], hit[1], tier)] if hit else []

    def resolve(
        self,
        mention: str,
        other_names: list[str] | None = None,
        mesh_terms: list[str] | None = None,
        registry_mapped: list[str] | None = None,
    ) -> tuple[str, list[Link]]:
        """Return (status, links). Status is resolved, non_drug, placebo, ambiguous or unresolved."""
        if not mention or is_placebo_like(mention):
            return "placebo", []
        curated = self._curated(mention)
        if curated:
            return curated
        if is_non_drug(mention):
            return "non_drug", []

        basic, cleaned = norm_basic(mention), norm_clean(mention)
        # An ambiguous string must not slip through a looser key. Only trial-specific evidence can settle it.
        blocked = self.dictionary.is_ambiguous(basic)
        for key, tier in () if blocked else ((basic, "exact"), (cleaned, "cleaned")):
            links = self._tiered(key, tier)
            if links:
                return "resolved", links

        parts = split_combination(mention)
        if len(parts) > 1:
            found: dict[str, Link] = {}
            for part in parts:
                for link in self._tiered(norm_clean(part), "combination"):
                    found[link.pharm_entity] = link
            # "Lopinavir/ritonavir" is listed under both of its drugs, which is not real ambiguity. A blocked string
            # goes through only if its parts name exactly the entities that make it ambiguous.
            if found and (not blocked or set(found) == self.dictionary.entities_of(basic)):
                return "resolved", list(found.values())

        # Other names can list a regimen's parts, as in "Chemotherapy" with gemcitabine, cisplatin and carboplatin, so
        # every hit counts. Brand names of one drug collapse to one entity.
        named: dict[str, Link] = {}
        for other in other_names or []:
            for key in (norm_basic(other), norm_clean(other)):
                links = self._tiered(key, "other_names")
                if links:
                    named[links[0].pharm_entity] = links[0]
                    break
        if named:
            return "resolved", list(named.values())

        for token in [] if blocked else [*code_tokens(mention), squash(cleaned)]:
            links = self._tiered(token, "code")
            if links:
                return "resolved", links

        for chembl_id in registry_mapped or []:
            entity = self.dictionary.entity_of(chembl_id)
            if entity:
                return "resolved", [Link(entity[0], entity[1], "open_targets")]

        # The mention's own words beat the trial-wide MeSH list, which may describe another arm.
        words = _WORD.findall(basic)
        if words and words[0] not in _NEGATING_WORDS:
            token_links = {entity: Link(parent, entity, "token") for parent, entity in self.dictionary.named_in(words)}
            if token_links:
                return "resolved", list(token_links.values())

        mesh_links: dict[str, Link] = {}
        for term in mesh_terms or []:
            for link in self._tiered(norm_clean(term), "registry_mesh"):
                mesh_links[link.pharm_entity] = link
        if len(mesh_links) == 1:
            return "resolved", list(mesh_links.values())

        for tier in ("pubchem", "llm"):
            links = self._external(basic, tier)
            if links:
                return "resolved", links

        if self.dictionary.is_ambiguous(basic) or self.dictionary.is_ambiguous(cleaned):
            return "ambiguous", []
        return "unresolved", []


def _open_targets_text_map(settings: Settings, ot_version: str) -> dict[str, dict[str, str]]:
    """Per trial, map the Open Targets drug text to its drug ID, as a fallback for hard strings."""
    path = settings.paths.staged("opentargets", ot_version) / "report_drugs.parquet"
    mapped: dict[str, dict[str, str]] = defaultdict(dict)
    if not path.exists():
        return mapped
    query = (
        f"SELECT report_id, drug_text, drug_id FROM {read_parquet(path)} "
        "WHERE report_id LIKE 'NCT%' AND drug_id IS NOT NULL"
    )
    for report, text, drug in connect().execute(query).fetchall():
        if text:
            mapped[report][norm_basic(text)] = drug
    return mapped


def strict_ndd_trials(settings: Settings, version: str) -> set[str]:
    """Trials whose condition or registry MeSH term matches an in-scope group's strict pattern."""
    import re

    staged = settings.paths.staged("ctgov", version)
    query = f"""
        SELECT nct_id, condition AS text FROM {read_parquet(staged / "conditions.parquet")}
        UNION ALL
        SELECT nct_id, term FROM {read_parquet(staged / "mesh.parquet")} WHERE kind = 'condition'
    """
    pattern = re.compile("|".join(f"(?:{g.strict_text})" for g in settings.scope.groups.values()), re.I)
    return {nct for nct, text in connect().execute(query).fetchall() if text and pattern.search(text)}


def external_links_path(settings: Settings) -> Path:
    return settings.paths.resolved / "external_links.json"


def load_external_links(settings: Settings) -> dict[str, dict[str, list[str]]]:
    """Answers from PubChem and the LLM. Stored on disk so that re-running resolution is deterministic."""
    path = external_links_path(settings)
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def save_external_links(settings: Settings, tier: str, links: dict[str, list[str]]) -> None:
    existing = load_external_links(settings)
    existing.setdefault(tier, {}).update({norm_basic(k): v for k, v in links.items() if v})
    path = external_links_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=1, sort_keys=True), encoding="utf8")


def resolve_drugs(
    settings: Settings,
    ctgov_version: str | None = None,
    ot_version: str | None = None,
) -> dict[str, int]:
    """Resolve all drug-like interventions, writing mentions, a review queue and an SSSOM export."""
    version = ctgov_version or settings.current_version("ctgov")
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("ctgov", version)
    out = settings.paths.resolved
    out.mkdir(parents=True, exist_ok=True)
    dictionary = load_dictionary(settings, ot)
    curated = read_sssom(settings.curation_dir / "drug_mappings.sssom.tsv")
    resolver = DrugResolver(dictionary, curated, load_external_links(settings))
    registry_map = _open_targets_text_map(settings, ot)
    ndd = strict_ndd_trials(settings, version)

    con = connect()
    arm_types: dict[str, dict[str, str | None]] = defaultdict(dict)
    for nct, label, kind in con.execute(
        f"SELECT nct_id, label, arm_type FROM {read_parquet(staged / 'arms.parquet')}"
    ).fetchall():
        arm_types[nct][label] = kind
    mesh: dict[str, list[str]] = defaultdict(list)
    for nct, term in con.execute(
        f"SELECT nct_id, term FROM {read_parquet(staged / 'mesh.parquet')} WHERE kind = 'intervention'"
    ).fetchall():
        mesh[nct].append(term)

    counts: Counter[str] = Counter()
    queue: Counter[tuple[str, str]] = Counter()
    queue_ndd: set[str] = set()
    generated: dict[tuple[str, str], dict] = {}
    rows = con.execute(
        f"""SELECT nct_id, idx, intervention_type, name, other_names, arm_labels
            FROM {read_parquet(staged / "interventions.parquet")}
            ORDER BY nct_id, idx"""
    )
    with BatchWriter(out / "drug_mentions.parquet", MENTION_SCHEMA) as writer:
        while batch := rows.fetchmany(20000):
            for nct, idx, kind, name, other_names, labels in batch:
                if kind not in RESOLVED_TYPES:
                    continue
                role = arm_role(labels or [], arm_types.get(nct, {}))
                mapped = registry_map.get(nct, {}).get(norm_basic(name))
                status, links = resolver.resolve(
                    name,
                    other_names=list(other_names or []),
                    mesh_terms=mesh.get(nct),
                    registry_mapped=[mapped] if mapped else None,
                )
                counts[status] += 1
                if status in {"unresolved", "ambiguous"}:
                    queue[(norm_basic(name), status)] += 1
                    if nct in ndd:
                        queue_ndd.add(norm_basic(name))
                if not links:
                    writer.write(
                        {
                            "nct_id": nct,
                            "idx": idx,
                            "mention": name,
                            "intervention_type": kind,
                            "role": role,
                            "status": status,
                        }
                    )
                for link in links:
                    counts[f"tier:{link.tier}"] += 1
                    writer.write(
                        {
                            "nct_id": nct,
                            "idx": idx,
                            "mention": name,
                            "intervention_type": kind,
                            "role": role,
                            "status": status,
                            "parent_id": link.parent_id,
                            "pharm_entity": link.pharm_entity,
                            "tier": link.tier,
                            "confidence": CONFIDENCE[link.tier],
                        }
                    )
                    generated.setdefault(
                        (norm_basic(name), link.parent_id),
                        {
                            "subject_label": norm_basic(name),
                            "predicate_id": "skos:exactMatch",
                            "object_id": link.parent_id,
                            "mapping_justification": f"gr:tier_{link.tier}",
                            "author_label": "gr resolve",
                            "comment": "",
                        },
                    )

    queue_rows = [
        {"mention": mention, "n": n, "reason": reason, "in_ndd_trial": mention in queue_ndd}
        for (mention, reason), n in sorted(queue.items(), key=lambda item: (-item[1], item[0]))
    ]
    write_rows(out / "review_queue_drugs.parquet", queue_rows, QUEUE_SCHEMA)
    write_sssom(
        out / "drug_mappings.generated.sssom.tsv",
        [generated[key] for key in sorted(generated)],
        "Generated by gr resolve drugs. Review here, and record corrections in curation/.",
    )
    return dict(counts)


def crosscheck_open_targets(settings: Settings, top: int = 50, ot_version: str | None = None) -> dict:
    """Compare resolved trial-drug pairs with Open Targets, for Gate 1 and for sampling at global scale."""
    ot = ot_version or settings.current_version("opentargets")
    reports = settings.paths.staged("opentargets", ot) / "report_drugs.parquet"
    drugs = settings.paths.staged("opentargets", ot) / "drugs.parquet"
    mentions = settings.paths.resolved / "drug_mentions.parquet"
    con = connect()
    con.execute(
        f"""
        CREATE TEMP TABLE ours AS
        SELECT DISTINCT nct_id, pharm_entity FROM {read_parquet(mentions)} WHERE pharm_entity IS NOT NULL;
        CREATE TEMP TABLE theirs AS
        SELECT DISTINCT r.report_id AS nct_id, d.pharm_entity
        FROM {read_parquet(reports)} r JOIN {read_parquet(drugs)} d ON r.drug_id = d.drug_id
        WHERE r.report_id IN (SELECT DISTINCT nct_id FROM {read_parquet(mentions)});
        """
    )
    agree = con.execute("SELECT count(*) FROM ours JOIN theirs USING (nct_id, pharm_entity)").fetchone()[0]
    n_ours = con.execute("SELECT count(*) FROM ours").fetchone()[0]
    n_theirs = con.execute("SELECT count(*) FROM theirs").fetchone()[0]
    only_ours = con.execute(
        f"""SELECT pharm_entity, count(*) n FROM ours
            WHERE (nct_id, pharm_entity) NOT IN (SELECT nct_id, pharm_entity FROM theirs)
            GROUP BY 1 ORDER BY n DESC, 1 LIMIT {int(top)}"""
    ).fetchall()
    only_theirs = con.execute(
        f"""SELECT pharm_entity, count(*) n FROM theirs
            WHERE (nct_id, pharm_entity) NOT IN (SELECT nct_id, pharm_entity FROM ours)
            GROUP BY 1 ORDER BY n DESC, 1 LIMIT {int(top)}"""
    ).fetchall()
    return {
        "resolved_pairs": n_ours,
        "open_targets_pairs": n_theirs,
        "agree": agree,
        "agree_share_of_resolved": agree / n_ours if n_ours else None,
        "agree_share_of_open_targets": agree / n_theirs if n_theirs else None,
        "only_resolved": only_ours,
        "only_open_targets": only_theirs,
    }


def draw_annotation_sample(settings: Settings, kind: str, n_ndd: int, n_global: int, path: Path, seed: int = 17) -> int:
    """Draw a blank gold sample, weighted towards NDD trials, for two annotators to complete."""
    import csv
    import random

    if kind == "role":
        from repositioner.resolve.worksheets import draw_role_sample

        return draw_role_sample(settings, path, n_ndd, n_global, seed)
    version = settings.current_version("ctgov")
    if kind == "drug":
        table = read_parquet(settings.paths.resolved / "drug_mentions.parquet")
        query = f"SELECT nct_id, mention FROM {table}"
    else:
        table = read_parquet(settings.paths.staged("ctgov", version) / "conditions.parquet")
        query = f"SELECT nct_id, condition FROM {table}"
    ndd_trials = strict_ndd_trials(settings, version)
    ndd: set[str] = set()
    other: set[str] = set()
    for nct, mention in connect().execute(query).fetchall():
        (ndd if nct in ndd_trials else other).add(mention)
    other -= ndd
    rng = random.Random(seed)
    chosen = [("ndd", m) for m in rng.sample(sorted(ndd), min(n_ndd, len(ndd)))]
    chosen += [("global", m) for m in rng.sample(sorted(other), min(n_global, len(other)))]
    rng.shuffle(chosen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "sample", "mention", "annotator_a", "annotator_b", "gold"])
        for sample, mention in chosen:
            writer.writerow([kind, sample, mention, "", "", ""])
    return len(chosen)
