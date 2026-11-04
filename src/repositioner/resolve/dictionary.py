"""Drug dictionary built from the staged Open Targets drug table.

Drug identity has three levels: the raw mention, the ChEMBL parent (merging salts), and the pharm_entity
(the first InChIKey block, merging stereoisomers). Scoring and holdouts use the pharm_entity.

Synonym lists are noisy in the real data: "cisplatin" is also listed under carboplatin and platinum, "metformin" under
rosiglitazone, and "pembrolizumab" under nivolumab. So a name that is exactly one entity's preferred name goes to that
entity, whatever other records list as a synonym. Without this the most-trialled drugs in the registry look ambiguous.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.resolve.normalize import norm_basic, norm_clean, squash

MIN_NAME_LENGTH = 6
# Preferred names that are also everyday words, salts or excipients. Inside a longer string they rarely name the drug
# under test: measured against Open Targets on real trials, each of these agreed less than half the time.
GENERIC_NAMES = frozenset(
    """
    alcohol bicarbonate calcium carbon chloride citrate dextrose estrogen fibrin fluoride glucose glycerin glycine hydrogen
    interferon iodine lactose magnesium maltodextrin oxygen platinum potassium protein silver sodium starch sucrose
    sulfate vitamin
    """.split()
)


@dataclass(frozen=True)
class DrugRecord:
    drug_id: str
    name: str | None
    parent_id: str
    pharm_entity: str
    drug_type: str | None


@dataclass
class DrugDictionary:
    records: dict[str, DrugRecord] = field(default_factory=dict)
    _keys: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _parent_of_key: dict[tuple[str, str], str] = field(default_factory=dict)
    # Keys that are a preferred name, in basic form only: a cleaned name would merge calcium with calcium carbonate.
    _preferred: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add(self, record: DrugRecord, labels: list[str]) -> None:
        self.records[record.drug_id] = record
        if record.name:
            preferred = norm_basic(record.name)
            if len(preferred) > 2:
                self._preferred[preferred].add(record.pharm_entity)
                self._keys[preferred].add(record.pharm_entity)
                existing = self._parent_of_key.get((preferred, record.pharm_entity))
                if existing is None or record.drug_id == record.parent_id:
                    self._parent_of_key[(preferred, record.pharm_entity)] = record.parent_id
        for label in labels:
            if not label:
                continue
            for key in {norm_basic(label), norm_clean(label), squash(label)}:
                if len(key) > 2:
                    self._keys[key].add(record.pharm_entity)
                    # Prefer a record that is its own parent as the display parent for a key.
                    existing = self._parent_of_key.get((key, record.pharm_entity))
                    if existing is None or record.drug_id == record.parent_id:
                        self._parent_of_key[(key, record.pharm_entity)] = record.parent_id

    def entities_of(self, key: str) -> set[str]:
        """The entities a key can mean: its unique preferred-name owner if there is one, otherwise all that list it."""
        preferred = self._preferred.get(key)
        if preferred and len(preferred) == 1:
            return preferred
        return self._keys.get(key, set())

    @property
    def ambiguous_keys(self) -> set[str]:
        return {key for key in self._keys if len(self.entities_of(key)) > 1}

    def lookup(self, key: str) -> tuple[str, str] | None:
        """Return (parent_id, pharm_entity) for an unambiguous key. Ambiguous keys never auto-link."""
        entities = self.entities_of(key)
        if len(entities) != 1:
            return None
        entity = next(iter(entities))
        return self._parent_of_key[(key, entity)], entity

    def named_in(self, words: list[str]) -> list[tuple[str, str]]:
        """Preferred drug names found inside a list of words, taking the longest name first.

        "Abiraterone acetate" is its own entity, so it must match before "abiraterone" can.
        """
        found: list[tuple[str, str]] = []
        used = [False] * len(words)
        for size in (4, 3, 2, 1):
            for start in range(len(words) - size + 1):
                if any(used[start : start + size]):
                    continue
                key = " ".join(words[start : start + size])
                if len(key) < MIN_NAME_LENGTH or (size == 1 and key in GENERIC_NAMES):
                    continue
                owners = self._preferred.get(key)
                if owners and len(owners) == 1:
                    entity = next(iter(owners))
                    found.append((self._parent_of_key[(key, entity)], entity))
                    used[start : start + size] = [True] * size
        return found

    def is_ambiguous(self, key: str) -> bool:
        return len(self.entities_of(key)) > 1

    def entity_of(self, chembl_id: str) -> tuple[str, str] | None:
        record = self.records.get(chembl_id)
        return (record.parent_id, record.pharm_entity) if record else None


def load_dictionary(settings: Settings, version: str | None = None) -> DrugDictionary:
    chosen = version or settings.current_version("opentargets")
    path = settings.paths.staged("opentargets", chosen) / "drugs.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing staged drug table: {path}. Run: gr ingest opentargets")
    dictionary = DrugDictionary()
    query = (
        "SELECT drug_id, name, parent_id, pharm_entity, drug_type, synonyms, trade_names "
        f"FROM {read_parquet(path)} ORDER BY drug_id"
    )
    for drug_id, name, parent, entity, drug_type, synonyms, trades in connect().execute(query).fetchall():
        labels = [name or ""] + list(synonyms or []) + list(trades or [])
        dictionary.add(DrugRecord(drug_id, name, parent, entity, drug_type), labels)
    return dictionary
