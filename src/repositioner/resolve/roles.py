"""Work out what part a drug played in a trial, from the registry's arm types."""

from __future__ import annotations

from collections.abc import Iterable

COMPARATOR_ARMS = {"ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "SHAM_COMPARATOR", "NO_INTERVENTION"}


def arm_role(arm_labels: Iterable[str], arm_types: dict[str, str | None]) -> str:
    """Experimental if in any experimental arm; comparator if only in comparator arms."""
    types = {arm_types.get(label) for label in arm_labels} - {None}
    if "EXPERIMENTAL" in types:
        return "experimental"
    if not types:
        return "unknown"
    if types & COMPARATOR_ARMS and not (types - COMPARATOR_ARMS):
        return "comparator"
    return "other"


def stage_label(phases: Iterable[str]) -> str:
    """Normalise registry phases to one stage name, using the Open Targets naming."""
    values = set(phases or [])
    if values == {"PHASE1", "PHASE2"}:
        return "PHASE_1_2"
    if values == {"PHASE2", "PHASE3"}:
        return "PHASE_2_3"
    for phase, label in (
        ("PHASE4", "PHASE_4"),
        ("PHASE3", "PHASE_3"),
        ("PHASE2", "PHASE_2"),
        ("PHASE1", "PHASE_1"),
        ("EARLY_PHASE1", "EARLY_PHASE_1"),
    ):
        if phase in values:
            return label
    return "NOT_APPLICABLE" if "NA" in values else "UNKNOWN"


STAGE_RANK = {
    "UNKNOWN": 0,
    "NOT_APPLICABLE": 0,
    "PRECLINICAL": 1,
    "IND": 1,
    "EARLY_PHASE_1": 2,
    "PHASE_1": 3,
    "PHASE_1_2": 4,
    "PHASE_2": 5,
    "PHASE_2_3": 6,
    "PHASE_3": 7,
    "PREAPPROVAL": 8,
    "PHASE_4": 8,
    "APPROVAL": 9,
    "WITHDRAWAL": 9,
}
