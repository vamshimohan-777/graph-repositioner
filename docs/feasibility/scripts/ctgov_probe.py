"""Feasibility probe: pull NDD-related studies from the ClinicalTrials.gov v2 API and profile them.

Usage: python -I ctgov_probe.py <out_dir>
Only reads the public API; responses are kept as JSONL for the analysis step.
"""
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "ASD": 'autism OR "autism spectrum disorder" OR "autistic disorder" OR asperger',
    "ADHD": '"attention deficit hyperactivity disorder" OR ADHD OR "attention deficit disorder"',
    "ID_DD": '"intellectual disability" OR "global developmental delay" OR "developmental delay" OR "developmental disability"',
    "NDD_generic": '"neurodevelopmental disorder" OR "neurodevelopmental disorders"',
    "Tourette_Tic": '"tourette syndrome" OR "tic disorder" OR "tic disorders"',
    "FragileX": '"fragile x syndrome"',
    "Rett": '"rett syndrome"',
    "Angelman": '"angelman syndrome"',
    "PhelanMcDermid": '"phelan-mcdermid syndrome"',
    "PraderWilli": '"prader-willi syndrome"',
    "Down": '"down syndrome"',
    "TSC": '"tuberous sclerosis"',
    "Dravet": '"dravet syndrome"',
    "LGS": '"lennox-gastaut syndrome"',
    "CDKL5": '"cdkl5 deficiency disorder"',
    "22q11": '"22q11 deletion syndrome" OR "digeorge syndrome"',
    "Williams": '"williams syndrome"',
    "DCD": '"developmental coordination disorder"',
    "Learning": 'dyslexia OR "specific learning disorder" OR dyscalculia',
    "Language": '"developmental language disorder" OR "speech sound disorder" OR "childhood apraxia of speech"',
    "FASD": '"fetal alcohol spectrum disorder"',
}

API = "https://clinicaltrials.gov/api/v2/studies"
HEADERS = {"User-Agent": "graph-repositioner-feasibility-probe/0.1", "Accept": "application/json"}


def fetch(params, retries=4):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:  # network probe: retry with backoff, then surface the failure
            if attempt == retries - 1:
                raise
            print(f"  retry after {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))


summary = {}
for group, query in GROUPS.items():
    params = {
        "query.cond": query,
        "filter.advanced": "AREA[StudyType]INTERVENTIONAL",
        "fields": "ProtocolSection,DerivedSection,HasResults",
        "pageSize": 1000,
        "countTotal": "true",
    }
    path = OUT / f"{group}.jsonl"
    total, seen = None, 0
    with path.open("w", encoding="utf8") as fh:
        while True:
            page = fetch(params)
            if total is None:
                total = page.get("totalCount")
            for study in page.get("studies", []):
                fh.write(json.dumps(study) + "\n")
                seen += 1
            token = page.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token
            time.sleep(1.3)  # stays under the documented per-IP request limit
    summary[group] = {"total_count": total, "fetched": seen}
    print(group, summary[group], flush=True)
    time.sleep(1.3)

(OUT / "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
