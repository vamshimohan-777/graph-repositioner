"""Optional LLM adjudication for drug strings the deterministic tiers cannot resolve.

This spends money and needs Anthropic API credentials, so it never runs unless asked. It uses the Message
Batches API at 50% of standard price, with structured outputs. Results are cached by model, prompt and input
hash, because current API versions reject temperature and so repeat runs are not otherwise reproducible.
Output always carries the llm tier, needs review for NDD strings, and is never a gold standard.

The server-side refusal fallback parameter is rejected on the Batches API, so a refused item stays unresolved
and goes to the human review queue.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from repositioner.config import Settings
from repositioner.dbutil import connect, read_parquet
from repositioner.resolve.dictionary import DrugDictionary, load_dictionary
from repositioner.resolve.normalize import norm_clean, squash

MODEL = "claude-opus-5-5"
PROMPT = """You map a clinical trial intervention string to the drug it names.

Choose from the numbered candidates only. Pick the candidate the string clearly refers to, or more than one for a
combination therapy. If it names a drug class, a non-drug, or nothing you can match with confidence, choose none.
Research codes count as matches only when you are confident of the code's identity.

Intervention string: {mention}

Candidates:
{candidates}"""
SCHEMA = {
    "type": "object",
    "properties": {
        "chembl_ids": {"type": "array", "items": {"type": "string"}},
        "is_drug": {"type": "boolean"},
    },
    "required": ["chembl_ids", "is_drug"],
    "additionalProperties": False,
}


def candidates_for(mention: str, dictionary: DrugDictionary, limit: int = 15) -> list[tuple[str, str]]:
    """Retrieve likely candidates by shared tokens, so that the model chooses rather than invents IDs."""
    tokens = {t for t in norm_clean(mention).split() if len(t) > 3}
    squashed = squash(mention)
    scored: list[tuple[int, str, str]] = []
    for record in dictionary.records.values():
        if record.drug_id != record.parent_id or not record.name:
            continue
        name = record.name.lower()
        score = sum(1 for token in tokens if token in name)
        if squashed and len(squashed) > 4 and squash(name) in squashed:
            score += 2
        if score:
            scored.append((score, record.drug_id, record.name))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(drug, name) for _, drug, name in scored[:limit]]


def _cache_key(model: str, mention: str, prompt: str) -> str:
    return hashlib.sha256(
        f"{model}\0{hashlib.sha256(PROMPT.encode()).hexdigest()}\0{mention}\0{prompt}".encode()
    ).hexdigest()


def adjudicate(
    settings: Settings,
    mentions: list[str],
    client=None,
    model: str = MODEL,
    poll_seconds: int = 60,
) -> dict[str, list[str]]:
    """Adjudicate mentions and return {mention: [chembl_id, ...]}, reusing cached answers."""
    dictionary = load_dictionary(settings)
    cache_dir: Path = settings.paths.cache / "llm_drugs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    answers: dict[str, list[str]] = {}
    pending: dict[str, tuple[str, str, dict]] = {}
    for mention in mentions:
        options = candidates_for(mention, dictionary)
        if not options:
            answers[mention] = []
            continue
        prompt = PROMPT.format(mention=mention, candidates="\n".join(f"- {drug}: {name}" for drug, name in options))
        key = _cache_key(model, mention, prompt)
        cached = cache_dir / f"{key}.json"
        if cached.exists():
            answers[mention] = json.loads(cached.read_text(encoding="utf8"))["chembl_ids"]
            continue
        custom_id = key[:60]
        params = {
            "model": model,
            "max_tokens": 2000,
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": prompt}],
        }
        pending[custom_id] = (mention, key, params)
    if not pending:
        return answers

    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    requests = [{"custom_id": custom_id, "params": entry[2]} for custom_id, entry in pending.items()]
    batch = client.messages.batches.create(requests=requests)
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        time.sleep(poll_seconds)
    for result in client.messages.batches.results(batch.id):
        mention, key, params = pending[result.custom_id]
        allowed = {drug for drug, _ in candidates_for(mention, dictionary)}
        chosen: list[str] = []
        if result.result.type == "succeeded":
            message = result.result.message
            if message.stop_reason != "refusal":
                text = next((block.text for block in message.content if block.type == "text"), "")
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = {}
                # Candidates are the only valid answers, so an invented ID can never get through.
                chosen = [drug for drug in parsed.get("chembl_ids", []) if drug in allowed]
                record = {"mention": mention, "chembl_ids": chosen, "raw": text, "model": model}
                (cache_dir / f"{key}.json").write_text(json.dumps(record), encoding="utf8")
        answers[mention] = chosen
    return answers


def unresolved_mentions(settings: Settings, ndd_only: bool = True, limit: int | None = None) -> list[str]:
    path = settings.paths.resolved / "review_queue_drugs.parquet"
    condition = "WHERE in_ndd_trial" if ndd_only else ""
    query = f"SELECT mention FROM {read_parquet(path)} {condition} ORDER BY n DESC, mention"
    if limit:
        query += f" LIMIT {int(limit)}"
    return [row[0] for row in connect().execute(query).fetchall()]
