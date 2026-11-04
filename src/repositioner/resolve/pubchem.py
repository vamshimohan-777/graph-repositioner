"""Optional research-code lookup through PubChem synonyms, with cached answers.

A code such as a sponsor's compound number is often absent from drug dictionaries but listed as a PubChem
synonym of a named compound. Any synonym that resolves unambiguously in the drug dictionary gives the link.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from repositioner.config import Settings
from repositioner.ingest.snapshot import USER_AGENT
from repositioner.resolve.dictionary import load_dictionary
from repositioner.resolve.normalize import code_tokens, norm_basic, norm_clean, squash

API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/synonyms/JSON"


def _fetch_synonyms(name: str) -> list[str]:
    url = API.format(name=urllib.parse.quote(name))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed PubChem URL
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    info = (payload.get("InformationList") or {}).get("Information") or []
    return list(info[0].get("Synonym") or []) if info else []


def pubchem_links(
    settings: Settings, mentions: list[str], fetch=_fetch_synonyms, sleep: float = 0.25
) -> dict[str, list[str]]:
    """Return {mention: [chembl_id]} for mentions whose code resolves through PubChem."""
    dictionary = load_dictionary(settings)
    cache = settings.paths.cache / "pubchem"
    cache.mkdir(parents=True, exist_ok=True)
    links: dict[str, list[str]] = {}
    for mention in mentions:
        for token in code_tokens(mention) or [norm_clean(mention)]:
            if not token:
                continue
            cached = cache / f"{squash(token)[:100]}.json"
            if cached.exists():
                synonyms = json.loads(cached.read_text(encoding="utf8"))
            else:
                synonyms = fetch(token)
                cached.write_text(json.dumps(synonyms), encoding="utf8")
                time.sleep(sleep)
            entities = {}
            for synonym in synonyms:
                hit = dictionary.lookup(norm_basic(synonym))
                if hit:
                    entities[hit[1]] = hit[0]
            # More than one distinct drug means the code is not a safe link.
            if len(entities) == 1:
                links[mention] = list(entities.values())
                break
    return links
