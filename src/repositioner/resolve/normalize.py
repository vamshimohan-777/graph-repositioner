"""String normalisation for drug and condition mentions."""

from __future__ import annotations

import re

_SALTS = (
    r"hydrochloride|hcl|sodium|potassium|calcium|magnesium|maleate|sulfate|sulphate|mesylate|tartrate|acetate"
    r"|citrate|fumarate|phosphate|succinate|besylate|bromide|chloride|nitrate|lactate|gluconate"
)
_FORMS = (
    r"tablets?|capsules?|oral|solution|suspension|injection|infusion|intranasal|nasal|spray|extended.release"
    r"|immediate.release|modified.release|controlled.release|er|xr|xl|sr|ir|cr|od|dose|doses|high|low|medium"
    r"|flexible|fixed|daily|bid|qd|tid|patch|topical|gel|cream|syrup|liquid|drops|mg|mcg|gummy|gummies"
)
_DOSE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|ug|µg|g|ml|iu|units?|%|mg/kg|mcg/kg)(/\w+)?\b")
_BRACKETS = re.compile(r"\(.*?\)|\[.*?\]")
_SALT_RE = re.compile(rf"\b(?:{_SALTS})\b")
_FORM_RE = re.compile(rf"\b(?:{_FORMS})\b")
_NON_NAME = re.compile(r"[^a-z0-9\- ]")
_SPACES = re.compile(r"\s+")
_COMBINATION = re.compile(r"\s*(?:\+|/|;|,|\band\b|\bwith\b|\bplus\b|\s-\s)\s*")
_CODE = re.compile(r"\b[a-z]{1,8}[- ]?\d{2,}[a-z0-9-]*\b")

PLACEBO_LIKE = re.compile(
    r"\b(placebos?|sham|vehicle|standard of care|usual care|treatment as usual|no treatment|no intervention"
    r"|control|sugar pill|saline)\b",
    re.I,
)
NON_DRUG = re.compile(
    r"\b(stem cells?|mesenchymal|\bmsc\b|transplant|transplantation|microbiota|sequencing|blood samples?"
    r"|genetic (test|testing|analysis)|genome|exome|surgery|radiotherapy|counsell?ing|education|training"
    r"|follow-up study|questionnaire|homeopathic|homoeopathic|blood (test|tests|draw|draws|sampling)"
    r"|biological sampling|gene expression analysis|polymerase chain reaction)\b",
    re.I,
)


def norm_basic(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return _SPACES.sub(" ", text.lower().replace("®", "").replace("™", "")).strip()


def norm_clean(text: str) -> str:
    """Remove dose, formulation, salt and bracketed text."""
    value = norm_basic(text)
    value = _BRACKETS.sub(" ", value)
    value = _DOSE.sub(" ", value)
    value = _SALT_RE.sub(" ", value)
    value = _FORM_RE.sub(" ", value)
    value = _NON_NAME.sub(" ", value)
    return _SPACES.sub(" ", value).strip()


def squash(text: str) -> str:
    """Remove every separator, so that 'GTX-102' and 'gtx 102' compare equal."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def code_tokens(text: str) -> list[str]:
    """Research codes found in a mention, such as 'zx008' in 'ZX008 0.2 or 0.8 mg/kg/day'."""
    return [squash(match) for match in _CODE.findall(norm_basic(text))]


def split_combination(text: str) -> list[str]:
    """Split a mention on the separators used for combination therapies."""
    return [part for part in _COMBINATION.split(text) if part and part.strip()]


def is_placebo_like(text: str) -> bool:
    return bool(PLACEBO_LIKE.search(text))


def is_non_drug(text: str) -> bool:
    return bool(NON_DRUG.search(text))


def norm_condition(text: str) -> str:
    """Normalise a condition for exact matching. Words are kept whole, never matched as substrings."""
    value = norm_basic(text)
    value = _BRACKETS.sub(" ", value)
    value = re.sub(r"[^a-z0-9\- ]", " ", value)
    return _SPACES.sub(" ", value).strip()
