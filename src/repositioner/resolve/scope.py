"""Disease hierarchy and NDD group closures."""

from __future__ import annotations

import re
from dataclasses import dataclass

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet


@dataclass(frozen=True)
class DiseaseInfo:
    disease_id: str
    name: str
    parents: tuple[str, ...]
    descendants: tuple[str, ...]
    therapeutic_area_ids: tuple[str, ...]


class Scope:
    """Answers: which diseases make up a group, and which groups does a disease belong to?

    A holdout must close over the whole group, because the same condition can sit under sibling IDs:
    bumetanide, for example, is registered under three separate ASD IDs.
    """

    def __init__(self, settings: Settings, diseases: dict[str, DiseaseInfo]) -> None:
        self.settings = settings
        self.diseases = diseases
        self.groups = settings.scope.groups
        self._closure: dict[str, frozenset[str]] = {}
        for group, spec in self.groups.items():
            members: set[str] = set(spec.root_ids)
            for root in spec.root_ids:
                info = diseases.get(root)
                if info:
                    members.update(info.descendants)
            if spec.pseudo_id:
                members.add(spec.pseudo_id)
            self._closure[group] = frozenset(members)
        self._groups_of: dict[str, set[str]] = {}
        for group, members in self._closure.items():
            for member in members:
                self._groups_of.setdefault(member, set()).add(group)
        self._patterns = {group: re.compile(spec.strict_text, re.I) for group, spec in self.groups.items()}

    def closure(self, group: str) -> frozenset[str]:
        """The disease IDs in a group. Anything that is not a group is treated as a single disease."""
        if group in self._closure:
            return self._closure[group]
        return frozenset({group})

    def groups_of(self, disease_id: str) -> set[str]:
        return self._groups_of.get(disease_id, set())

    def tumours_are_manifestation(self, disease_id: str) -> bool:
        return any(self.groups[group].tumours_are_manifestation for group in self.groups_of(disease_id))

    def is_ndd(self, disease_id: str) -> bool:
        return disease_id in self._groups_of

    def groups_for_text(self, text: str) -> set[str]:
        return {group for group, pattern in self._patterns.items() if pattern.search(text)}

    def tier(self, tier: str) -> list[str]:
        return [group for group, spec in self.groups.items() if spec.tier == tier]

    def kind(self, group: str) -> str | None:
        spec = self.groups.get(group)
        return spec.kind if spec else None

    def label(self, group: str) -> str:
        spec = self.groups.get(group)
        if spec:
            return spec.label
        info = self.diseases.get(group)
        return info.name if info else group

    def therapeutic_area_names(self, disease_id: str) -> set[str]:
        info = self.diseases.get(disease_id)
        if not info:
            return set()
        names = set()
        for area in info.therapeutic_area_ids:
            area_info = self.diseases.get(area)
            names.add(area_info.name if area_info else area)
        return names

    def generic_branch(self) -> frozenset[str]:
        root = self.settings.scope.generic_branch
        info = self.diseases.get(root)
        return frozenset({root, *(info.descendants if info else ())})


def load_scope(settings: Settings, version: str | None = None) -> Scope:
    chosen = version or settings.current_version("opentargets")
    path = settings.paths.staged("opentargets", chosen) / "diseases.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing staged disease table: {path}. Run: gr ingest opentargets")
    query = f"SELECT disease_id, name, parents, descendants, therapeutic_area_ids FROM {read_parquet(path)}"
    diseases = {
        row[0]: DiseaseInfo(row[0], row[1], tuple(row[2] or ()), tuple(row[3] or ()), tuple(row[4] or ()))
        for row in connect().execute(query).fetchall()
    }
    return Scope(settings, diseases)
