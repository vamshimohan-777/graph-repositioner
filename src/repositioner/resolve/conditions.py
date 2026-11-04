"""Map registry conditions to disease IDs, and record each condition's role and symptom domain.

Conditions are matched as whole normalised strings, never as substrings. A substring pattern for
"tic disorder" also matches "autistic disorder", which inflated Tourette from 216 trials to 1,074 in the
feasibility probe.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict

import pyarrow as pa

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, read_parquet, write_rows
from repositioner.resolve.normalize import norm_basic, norm_condition
from repositioner.resolve.scope import Scope, load_scope
from repositioner.resolve.sssom import NOT_A_DISEASE, read_sssom

CONFIDENCE = {
    "manual": 1.0,
    "exact_name": 0.98,
    "exact_synonym": 0.95,
    "open_targets": 0.9,
    "other_synonym": 0.8,
    "registry_mesh": 0.85,
    "group_text": 0.75,
}
LINK_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("condition", pa.string()),
        ("disease_id", pa.string()),
        ("method", pa.string()),
        ("confidence", pa.float64()),
    ]
)
ROLE_SCHEMA = pa.schema(
    [
        ("nct_id", pa.string()),
        ("disease_id", pa.string()),
        ("condition_role", pa.string()),
        ("role_source", pa.string()),
        ("symptom_domains", pa.list_(pa.string())),
    ]
)
QUEUE_SCHEMA = pa.schema(
    [("condition", pa.string()), ("n", pa.int64()), ("reason", pa.string()), ("in_ndd_trial", pa.bool_())]
)
ONCOLOGY_AREA = "cancer or benign tumor"


class ConditionDictionary:
    def __init__(self) -> None:
        self.tiers: dict[str, dict[str, set[str]]] = {
            "exact_name": defaultdict(set),
            "exact_synonym": defaultdict(set),
            "other_synonym": defaultdict(set),
            "mesh": defaultdict(set),
        }

    def add(self, tier: str, key: str, disease_id: str) -> None:
        if key:
            self.tiers[tier][key].add(disease_id)

    def lookup(self, condition: str) -> tuple[str, list[str]] | None:
        key = norm_condition(condition)
        for tier in ("exact_name", "exact_synonym", "other_synonym"):
            hits = self.tiers[tier].get(key)
            if hits and len(hits) == 1:
                return tier, sorted(hits)
            if hits:
                # Several diseases under one exact name: pick nothing and let review decide.
                return "ambiguous", sorted(hits)
        return None

    def mesh(self, mesh_id: str) -> list[str]:
        return sorted(self.tiers["mesh"].get(mesh_id, ()))


def load_condition_dictionary(settings: Settings, version: str) -> ConditionDictionary:
    path = settings.paths.staged("opentargets", version) / "diseases.parquet"
    dictionary = ConditionDictionary()
    query = (
        "SELECT disease_id, name, exact_synonyms, other_synonyms, mesh_ids "
        f"FROM {read_parquet(path)} ORDER BY disease_id"
    )
    for disease, name, exact, other, mesh_ids in connect().execute(query).fetchall():
        dictionary.add("exact_name", norm_condition(name or ""), disease)
        for synonym in exact or []:
            dictionary.add("exact_synonym", norm_condition(synonym), disease)
        for synonym in other or []:
            dictionary.add("other_synonym", norm_condition(synonym), disease)
        for mesh_id in mesh_ids or []:
            dictionary.add("mesh", mesh_id, disease)
    return dictionary


def symptom_domains(text: str, patterns: dict[str, re.Pattern]) -> list[str]:
    """Tag symptom domains. Patterns use word boundaries, so 'tics' cannot fire inside 'autistic'."""
    return sorted(domain for domain, pattern in patterns.items() if pattern.search(text))


def condition_role(disease_id: str, trial_diseases: set[str], scope: Scope) -> str:
    """An NDD listed beside a cancer is the study population, not the treatment target.

    Leukaemia in children with Down syndrome is the case this exists for. Two exceptions, both seen on real data. The
    NDD itself does not count as the cancer, because Open Targets files tuberous sclerosis under tumours too. And a
    group whose tumours are part of the disease stays a target, as with subependymal giant cell astrocytoma in TSC.
    """
    if not scope.is_ndd(disease_id) or scope.tumours_are_manifestation(disease_id):
        return "target"
    has_cancer = any(ONCOLOGY_AREA in scope.therapeutic_area_names(d) for d in trial_diseases if not scope.is_ndd(d))
    return "population" if has_cancer else "target"


def _load_role_overrides(settings: Settings) -> dict[tuple[str, str], dict]:
    path = settings.curation_dir / "condition_roles.csv"
    overrides: dict[tuple[str, str], dict] = {}
    if path.exists():
        with path.open(encoding="utf8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("nct_id") and row.get("disease_id"):
                    overrides[(row["nct_id"], row["disease_id"])] = row
    return overrides


def resolve_conditions(
    settings: Settings, ctgov_version: str | None = None, ot_version: str | None = None
) -> dict[str, int]:
    """Write condition links, per-trial roles and a review queue."""
    version = ctgov_version or settings.current_version("ctgov")
    ot = ot_version or settings.current_version("opentargets")
    staged = settings.paths.staged("ctgov", version)
    out = settings.paths.resolved
    out.mkdir(parents=True, exist_ok=True)
    scope = load_scope(settings, ot)
    dictionary = load_condition_dictionary(settings, ot)
    curated = read_sssom(settings.curation_dir / "condition_mappings.sssom.tsv")
    overrides = _load_role_overrides(settings)
    domain_patterns = {name: re.compile(p, re.I) for name, p in settings.scope.symptom_domains.items()}

    con = connect()
    mesh_by_trial: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for nct, mesh_id, term in con.execute(
        f"SELECT nct_id, mesh_id, term FROM {read_parquet(staged / 'mesh.parquet')} WHERE kind = 'condition'"
    ).fetchall():
        mesh_by_trial[nct].append((mesh_id, term))

    # Open Targets condition text is a useful fallback when the same text always maps to one disease.
    report_text: dict[str, set[str]] = defaultdict(set)
    reports = settings.paths.staged("opentargets", ot) / "report_diseases.parquet"
    if reports.exists():
        for text, disease in con.execute(
            f"SELECT DISTINCT disease_text, disease_id FROM {read_parquet(reports)} WHERE disease_id IS NOT NULL"
        ).fetchall():
            if text:
                report_text[norm_condition(text)].add(disease)

    titles: dict[str, str] = {}
    for nct, brief, official in con.execute(
        f"SELECT nct_id, brief_title, official_title FROM {read_parquet(staged / 'trials.parquet')}"
    ).fetchall():
        titles[nct] = f"{brief or ''} {official or ''}"
    primary: dict[str, str] = {}
    text_path = staged / "trial_text.parquet"
    if text_path.exists():
        for nct, outcomes in con.execute(f"SELECT nct_id, primary_outcomes FROM {read_parquet(text_path)}").fetchall():
            primary[nct] = " ".join(outcomes or [])

    conditions_by_trial: dict[str, list[str]] = defaultdict(list)
    for nct, text in con.execute(
        f"SELECT nct_id, condition FROM {read_parquet(staged / 'conditions.parquet')} ORDER BY nct_id, idx"
    ).fetchall():
        conditions_by_trial[nct].append(text)

    counts: Counter[str] = Counter()
    queue: Counter[tuple[str, str]] = Counter()
    queue_ndd: set[str] = set()
    role_rows = BatchWriter(out / "condition_roles.parquet", ROLE_SCHEMA)
    with BatchWriter(out / "condition_links.parquet", LINK_SCHEMA) as links:
        for nct in sorted(set(conditions_by_trial) | set(mesh_by_trial)):
            found: dict[str, tuple[str, str]] = {}
            trial_is_ndd = False
            for text in conditions_by_trial.get(nct, []):
                groups = scope.groups_for_text(text)
                trial_is_ndd = trial_is_ndd or bool(groups)
                basic = norm_basic(text)
                manual = curated.get(basic) or curated.get(norm_condition(text))
                if manual:
                    for row in manual:
                        if row.object_id != NOT_A_DISEASE:
                            found.setdefault(row.object_id, (text, "manual"))
                    continue
                hit = dictionary.lookup(text)
                if hit and hit[0] != "ambiguous":
                    for disease in hit[1]:
                        found.setdefault(disease, (text, hit[0]))
                    continue
                candidates = report_text.get(norm_condition(text), set())
                if len(candidates) == 1:
                    found.setdefault(next(iter(candidates)), (text, "open_targets"))
                    continue
                pseudo = [g for g in groups if scope.groups[g].pseudo_id]
                if pseudo:
                    for group in pseudo:
                        found.setdefault(scope.groups[group].pseudo_id, (text, "group_text"))
                    continue
                reason = "ambiguous" if hit else "unresolved"
                queue[(norm_condition(text), reason)] += 1
                if groups:
                    queue_ndd.add(norm_condition(text))
            for mesh_id, term in mesh_by_trial.get(nct, []):
                for disease in dictionary.mesh(mesh_id):
                    found.setdefault(disease, (term, "registry_mesh"))
                trial_is_ndd = trial_is_ndd or bool(scope.groups_for_text(term or ""))

            trial_diseases = set(found)
            domains_text = f"{titles.get(nct, '')} {primary.get(nct, '')} " + " ".join(conditions_by_trial.get(nct, []))
            domains = symptom_domains(domains_text, domain_patterns)
            for disease, (text, method) in sorted(found.items()):
                counts[f"method:{method}"] += 1
                links.write(
                    {
                        "nct_id": nct,
                        "condition": text,
                        "disease_id": disease,
                        "method": method,
                        "confidence": CONFIDENCE.get(method, 0.5),
                    }
                )
                override = overrides.get((nct, disease))
                if override:
                    role = override.get("condition_role") or "target"
                    source = "curated"
                    tagged = [d for d in (override.get("symptom_domains") or "").split(";") if d] or domains
                else:
                    role = condition_role(disease, trial_diseases, scope)
                    source = "rule"
                    tagged = domains
                role_rows.write(
                    {
                        "nct_id": nct,
                        "disease_id": disease,
                        "condition_role": role,
                        "role_source": source,
                        "symptom_domains": tagged,
                    }
                )
    role_rows.close()
    queue_rows = [
        {"condition": condition, "n": n, "reason": reason, "in_ndd_trial": condition in queue_ndd}
        for (condition, reason), n in sorted(queue.items(), key=lambda item: (-item[1], item[0]))
    ]
    write_rows(out / "review_queue_conditions.parquet", queue_rows, QUEUE_SCHEMA)
    counts["unresolved_mentions"] = sum(queue.values())
    return dict(counts)
