"""Features read from registry free text: stop reasons, serious events and trial documents.

Structured extraction comes first. Stop reasons and serious events only ever annotate a trial; they never touch the
support axis. Trial documents feed attention scorers A4 and A5, which WP3.6 keeps only if ablation shows a gain.

Registry text is the snapshot's current wording, not the wording on the day a trial was posted, because the bulk file
has no history. A sponsor can edit a record later, so a document posted before a cutoff might carry words written
after it. The A4S variant reads only records with no update after the cutoff, which removes this risk at the cost of
fewer documents, and the ablation report prints both so the difference can be seen.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import scipy.sparse as sp

from repositioner.config import Settings
from repositioner.dbutil import BatchWriter, connect, read_parquet
from repositioner.trials.outcome import ADMINISTRATIVE_STOP, NEGATIVE, SAFETY_STOP

# Words that cancel a stop reason when they come shortly before it, as in "not due to safety concerns".
_NEGATION = re.compile(
    r"\b(?:not|no|non|without|never|nor|none|neither|unrelated|absence|rather\s+than|other\s+than|irrespective|regardless)\b"
    r"[^.;]{0,60}$",
    re.IGNORECASE,
)
# A clause break resets a negation: "no funding, but safety concerns" still reports safety.
_CLAUSE_BREAK = re.compile(r"\b(?:but|however|although|though)\b|[.;:]", re.IGNORECASE)

_SAFETY = re.compile(
    r"\b(?:safety|adverse\s+(?:event|effect|reaction)s?|side\s+effects?|toxicit(?:y|ies)|hepatotoxic\w*|cardiotoxic\w*"
    r"|neurotoxic\w*|serious\s+adverse|saes?|deaths?|fatal\w*|tolerabilit\w*|harm)\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"\b(?:futilit\w*|lack\s+of\s+(?:efficacy|effect|effectiveness|benefit|response|activity)"
    r"|no\s+(?:efficacy|benefit|clinical\s+benefit|effect)|(?:in|un)effective\w*|insufficient\s+(?:efficacy|effect|response)"
    r"|(?:did|does)\s+not\s+meet|failed\s+to\s+(?:meet|show|demonstrate|achieve)"
    r"|negative\s+(?:result|outcome|data|finding)s?|primary\s+(?:end\s*point|outcome)\s+(?:was\s+)?not"
    r"|interim\s+analysis\s+(?:showed|indicated|demonstrated)\s+no|poor\s+(?:efficacy|response))\b",
    re.IGNORECASE,
)
_ADMINISTRATIVE = re.compile(
    r"\b(?:enrol+ment|enrol+ing|enrol+ed|accrual|recruit\w*|funding|funds?|financial\w*|budget|sponsor|business|strategic|commercial"
    r"|logistic\w*|staff\w*|investigator|pi|covid|covid-19|pandemic|supply|manufactur\w*"
    r"|portfolio|administrative|participants|irb|regulatory|expired?)\b",
    re.IGNORECASE,
)


# Phrases that say "safety" without reporting a safety problem, seen on real stop reasons.
_SAFETY_NOISE = re.compile(
    r"data\s*(?:and|&)?\s*safety\s+monitoring\s+(?:board|committee)|safety\s+profile|drug\s+safety", re.IGNORECASE
)


def _asserted(pattern: re.Pattern, text: str) -> bool:
    """True if the pattern matches somewhere that no negation governs."""
    for match in pattern.finditer(text):
        before = text[: match.start()]
        breaks = list(_CLAUSE_BREAK.finditer(before))
        clause = before[breaks[-1].end() :] if breaks else before
        if not _NEGATION.search(clause):
            return True
    return False


def classify_why_stopped(text: str | None) -> str | None:
    """Read a registry stop reason. Safety outranks lack of effect, which outranks an administrative reason."""
    if not text or not text.strip():
        return None
    value = re.sub(r"\s+", " ", text).strip()
    if _asserted(_SAFETY, _SAFETY_NOISE.sub(" ", value)):
        return SAFETY_STOP
    if _asserted(_NEGATIVE, value):
        return NEGATIVE
    # "No participants enrolled" and "no funding" state the reason itself, so a negation does not cancel these.
    if _ADMINISTRATIVE.search(value):
        return ADMINISTRATIVE_STOP
    return None


def stop_text_agreement(settings: Settings, ctgov_version: str | None = None, ot_version: str | None = None) -> dict:
    """How well the text reader agrees with Open Targets' stop categories, on trials where both have an answer.

    Open Targets' categories come from its own text model, so this is agreement between two readers, not accuracy.
    """
    from repositioner.trials.outcome import from_stop_categories

    version = ctgov_version or settings.current_version("ctgov")
    ot = ot_version or settings.current_version("opentargets")
    trials = settings.paths.staged("ctgov", version) / "trials.parquet"
    reports = settings.paths.staged("opentargets", ot) / "reports.parquet"
    if not trials.exists() or not reports.exists():
        return {"status": "missing inputs"}
    rows = (
        connect()
        .execute(
            f"""SELECT t.why_stopped, r.stop_categories FROM {read_parquet(trials)} t
                JOIN {read_parquet(reports)} r ON t.nct_id = r.report_id
                WHERE t.why_stopped IS NOT NULL AND r.origin = 'CLINICAL_TRIAL' AND len(r.stop_categories) > 0"""
        )
        .fetchall()
    )
    confusion: Counter = Counter()
    for why, categories in rows:
        confusion[(from_stop_categories(categories) or "none", classify_why_stopped(why) or "none")] += 1
    both = {key: value for key, value in confusion.items() if key[0] != "none" and key[1] != "none"}
    agree = sum(value for key, value in both.items() if key[0] == key[1])
    result: dict = {
        "trials_with_both": sum(confusion.values()),
        "answered_by_both": sum(both.values()),
        "agreement_when_both_answer": agree / sum(both.values()) if both else None,
        "per_class": {},
        "confusion": {f"{a}|{b}": value for (a, b), value in sorted(confusion.items())},
    }
    for label in (SAFETY_STOP, NEGATIVE, ADMINISTRATIVE_STOP):
        predicted = sum(value for key, value in confusion.items() if key[1] == label)
        actual = sum(value for key, value in confusion.items() if key[0] == label)
        hits = confusion.get((label, label), 0)
        result["per_class"][label] = {
            "precision_against_open_targets": hits / predicted if predicted else None,
            "recall_against_open_targets": hits / actual if actual else None,
            "n": actual,
        }
    return result


# Trial documents

_TOKEN = re.compile(r"[a-z][a-z0-9\-]{2,}")
# Registry boilerplate says nothing about a disease or drug, on top of ordinary stop words.
STOP_WORDS = frozenset(
    """
    the and for with from that this these those are was were been being have has had will would can could may might must
    shall should not but than then there their they them its into per each both such any all also more most other some
    only over under between during after before about against while where when which who whom whose what how why our
    your his her she him you one two three four five six seven eight nine ten
    study studies trial trials phase patient patients subject subjects participant participants treatment treatments
    treated therapy therapies group groups arm arms randomized randomised double blind blinded placebo controlled
    open label multicenter multicentre clinical purpose objective objectives primary secondary outcome outcomes measure
    measures week weeks month months year years day days baseline change efficacy safety evaluate evaluation assess
    assessment compare compared comparison investigate investigation determine using use used based dose doses dosing
    drug drugs medication medications administered administration effect effects
    """.split()
)

DOC_SCHEMA = pa.schema(
    [
        ("doc", pa.int32()),
        ("nct_id", pa.string()),
        ("first_posted", pa.date32()),
        ("last_update_posted", pa.date32()),
    ]
)


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in STOP_WORDS]


def _document(title: str | None, official: str | None, summary: str | None, outcomes: list[str] | None) -> str:
    return " ".join(part for part in (title, official, summary, *(outcomes or [])) if part)


def text_paths(settings: Settings) -> dict[str, Path]:
    root = settings.paths.trials
    return {
        "counts": root / "text_counts.npz",
        "docs": root / "text_docs.parquet",
        "vocab": root / "text_vocab.json",
        "embeddings": root / "text_embeddings.npy",
        "embedding_meta": root / "text_embeddings.json",
    }


def _iter_documents(settings: Settings, version: str):
    """Title, summary and primary outcomes of trials that appear in the evidence table.

    Eligibility criteria are left out because they list what a trial excludes, which says little about what it tests.
    """
    staged = settings.paths.staged("ctgov", version)
    evidence = settings.paths.trials / "trial_evidence.parquet"
    query = f"""
        SELECT t.nct_id, t.first_posted, t.last_update_posted, t.brief_title, t.official_title,
               x.brief_summary, x.primary_outcomes
        FROM {read_parquet(staged / "trials.parquet")} t
        JOIN {read_parquet(staged / "trial_text.parquet")} x USING (nct_id)
        WHERE t.first_posted IS NOT NULL
          AND t.nct_id IN (SELECT DISTINCT nct_id FROM {read_parquet(evidence)})
        ORDER BY t.nct_id
    """
    cursor = connect().execute(query)
    while batch := cursor.fetchmany(20000):
        yield from batch


def build_text_index(
    settings: Settings, ctgov_version: str | None = None, min_df: int = 5, max_df_fraction: float = 0.3
) -> dict:
    """Store raw term counts, so that each fold can compute its own IDF from documents it may see.

    Filtering the vocabulary by document frequency uses the whole corpus. That only decides which columns exist; the
    weights a fold uses are computed from that fold's documents alone.
    """
    version = ctgov_version or settings.current_version("ctgov")
    paths = text_paths(settings)
    vocabulary: dict[str, int] = {}
    document_frequency: list[int] = []
    rows: list[int] = []
    columns: list[int] = []
    values: list[int] = []
    n_docs = 0
    with BatchWriter(paths["docs"], DOC_SCHEMA) as writer:
        for nct, posted, updated, title, official, summary, outcomes in _iter_documents(settings, version):
            counts = Counter(tokenize(_document(title, official, summary, outcomes)))
            if not counts:
                continue
            for token, count in counts.items():
                column = vocabulary.get(token)
                if column is None:
                    column = len(vocabulary)
                    vocabulary[token] = column
                    document_frequency.append(0)
                document_frequency[column] += 1
                rows.append(n_docs)
                columns.append(column)
                values.append(count)
            writer.write({"doc": n_docs, "nct_id": nct, "first_posted": posted, "last_update_posted": updated})
            n_docs += 1
    if n_docs == 0:
        raise ValueError("no trial documents. Run: gr evidence build")
    frequency = np.asarray(document_frequency)
    # Small corpora keep rare words, so the synthetic test world still has a vocabulary.
    floor = min(min_df, max(n_docs // 200, 1))
    limit = max(int(n_docs * max_df_fraction), floor)
    kept = np.flatnonzero((frequency >= floor) & (frequency <= limit))
    remap = np.full(len(frequency), -1, dtype=np.int64)
    remap[kept] = np.arange(len(kept))
    mapped = remap[np.asarray(columns, dtype=np.int64)]
    mask = mapped >= 0
    matrix = sp.csr_matrix(
        (np.asarray(values, dtype=np.float32)[mask], (np.asarray(rows, dtype=np.int64)[mask], mapped[mask])),
        shape=(n_docs, len(kept)),
    )
    sp.save_npz(paths["counts"], matrix)
    names = {column: token for token, column in vocabulary.items()}
    paths["vocab"].write_text(json.dumps([names[int(column)] for column in kept]), encoding="utf8")
    return {"documents": n_docs, "vocabulary": len(kept), "terms": int(matrix.nnz)}


def embed_documents(
    settings: Settings,
    ctgov_version: str | None = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str | None = None,
    encoder=None,
) -> dict:
    """Encode each trial document once. Encoding learns nothing from the corpus, so one cache serves every fold."""
    version = ctgov_version or settings.current_version("ctgov")
    paths = text_paths(settings)
    if not paths["docs"].exists():
        raise FileNotFoundError(f"missing text index: {paths['docs']}. Run: gr evidence text")
    wanted = {
        nct: doc for doc, nct in connect().execute(f"SELECT doc, nct_id FROM {read_parquet(paths['docs'])}").fetchall()
    }
    texts: list[str] = [""] * len(wanted)
    for nct, _posted, _updated, title, official, summary, outcomes in _iter_documents(settings, version):
        doc = wanted.get(nct)
        if doc is not None:
            # The model reads about 256 tokens, so the title and the start of the summary are what count.
            texts[doc] = _document(title, official, summary, outcomes)[:2000]
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)

        def encoder(items: list[str]) -> np.ndarray:
            return model.encode(
                items, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )

    vectors = np.asarray(encoder(texts), dtype=np.float32)
    np.save(paths["embeddings"], vectors)
    paths["embedding_meta"].write_text(
        json.dumps({"model": model_name, "documents": len(texts), "dimensions": int(vectors.shape[1])}), encoding="utf8"
    )
    return {"documents": len(texts), "dimensions": int(vectors.shape[1]), "model": model_name}
