"""Work out what a trial showed, as far as the registry can say.

COMPLETED means unknown, not positive: high-profile failures such as intranasal oxytocin in ASD finished as
completed trials. Evidence is taken in order of trust: posted primary analyses, then weak labels, then Open Targets
stop categories, then our own reading of the stop text. A curated per-drug outcome overrides all of them, and is
applied later at the drug and disease level.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

POSITIVE = "positive"
NEGATIVE = "negative"
SAFETY_STOP = "safety_stop"
ADMINISTRATIVE_STOP = "administrative_stop"
UNKNOWN = "unknown"

NEGATIVE_STOPS = {"Negative"}
SAFETY_STOPS = {"Safety_Sideeffects"}
ADMINISTRATIVE_STOPS = {
    "Insufficient_Enrollment",
    "Business_Administrative",
    "Logistics_Resources",
    "Study_Staff_Moved",
    "Covid19",
    "Another_Study",
    "Regulatory",
    "Study_Design",
}
STOPPED_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED"}


def from_primary_analyses(p_values: Iterable[float | None]) -> str | None:
    """Positive if any posted primary analysis reaches p < 0.05; negative if all analyses fall short."""
    values = [p for p in p_values if p is not None]
    if not values:
        return None
    return POSITIVE if min(values) < 0.05 else NEGATIVE


def from_stop_categories(categories: Iterable[str]) -> str | None:
    values = set(categories or [])
    if values & SAFETY_STOPS:
        return SAFETY_STOP
    if values & NEGATIVE_STOPS:
        return NEGATIVE
    if values & ADMINISTRATIVE_STOPS:
        return ADMINISTRATIVE_STOP
    return None


def trial_outcome(
    p_values: Iterable[float | None],
    weak_label: int | None,
    stop_categories: Iterable[str],
    status: str | None,
    results_first_posted: date | None,
    last_update_posted: date | None,
    completion_date: date | None,
    text_stop: str | None = None,
) -> tuple[str, str, date | None]:
    """Return (outcome, source, date it became public). The date lets as-of folds censor later knowledge.

    text_stop is the class read from the stop reason text. It counts only for a trial that actually stopped.
    """
    posted = from_primary_analyses(p_values)
    if posted and results_first_posted:
        return posted, "posted_results", results_first_posted
    if weak_label is not None:
        # Weak labels have no publication date, so they cannot appear before the trial's own record update.
        known = last_update_posted or completion_date
        if known:
            return (POSITIVE if weak_label == 1 else NEGATIVE), "weak_label", known
    stopped = from_stop_categories(stop_categories)
    if stopped and last_update_posted:
        return stopped, "stop_reason", last_update_posted
    if status in STOPPED_STATUSES and last_update_posted:
        if text_stop:
            return text_stop, "stop_text", last_update_posted
        return ADMINISTRATIVE_STOP, "status_only", last_update_posted
    return UNKNOWN, "none", None
