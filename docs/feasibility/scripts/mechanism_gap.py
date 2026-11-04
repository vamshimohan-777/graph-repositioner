"""How much of the NDD mechanism gap can other open target sources close?

Usage: python -I -X utf8 mechanism_gap.py <probe_results.json> <ot_root> <drugcentral_tsv_gz> <out_json>
"""
import collections
import concurrent.futures as cf
import csv
import gzip
import json
import sys
import time
import urllib.request

import duckdb

PROBE, OT, DC, OUT = sys.argv[1:5]
ids = json.load(open(PROBE, encoding="utf8"))["resolved_no_moa_ids"]
print("resolved NDD trial drugs with no Open Targets/ChEMBL mechanism target:", len(ids))

con = duckdb.connect()
con.execute(f"create view m as select * from read_parquet('{OT}/drug_molecule/data.parquet')")
meta = {}
for did, name, dtype, syn, trade, xrefs, stage in con.execute("select id, name, drugType, synonyms, tradeNames, crossReferences, maximumClinicalStage from m").fetchall():
    meta[did] = dict(name=name, type=dtype, labels={(name or "").lower()} | {x["label"].lower() for x in (syn or []) if x["label"]} | {x["label"].lower() for x in (trade or []) if x["label"]}, xrefs=xrefs, stage=stage)

print("drug types:", collections.Counter(meta[i]["type"] for i in ids if i in meta).most_common())

# DrugCentral human target rows
dc_names = collections.defaultdict(set)
with gzip.open(DC, "rt", encoding="utf8", newline="") as fh:
    reader = csv.DictReader(fh, delimiter="\t")
    print("DrugCentral columns:", reader.fieldnames)
    for row in reader:
        if (row.get("ORGANISM") or "") != "Homo sapiens":
            continue
        dc_names[(row.get("DRUG_NAME") or "").lower()].add(row.get("GENE") or row.get("TARGET_NAME"))
print("DrugCentral human-target drug names:", len(dc_names))

dc_hit = {}
for i in ids:
    m = meta.get(i)
    if not m:
        continue
    genes = set()
    for lab in m["labels"]:
        genes |= dc_names.get(lab, set())
    if genes:
        dc_hit[i] = sorted(g for g in genes if g)
print(f"closed by DrugCentral name match: {len(dc_hit)}/{len(ids)}")
print("examples:", [(meta[i]["name"], v[:4]) for i, v in list(dc_hit.items())[:25]])

# ChEMBL potent human bioactivity (pChEMBL >= 6.5, about 300 nM)
HEADERS = {"User-Agent": "graph-repositioner-feasibility-probe/0.1", "Accept": "application/json"}


def potent(chembl_id):
    url = ("https://www.ebi.ac.uk/chembl/api/data/activity.json?"
           f"molecule_chembl_id={chembl_id}&pchembl_value__gte=6.5&target_organism=Homo%20sapiens&limit=1")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return chembl_id, json.load(resp)["page_meta"]["total_count"]
        except Exception:
            time.sleep(2 * (attempt + 1))
    return chembl_id, None


with cf.ThreadPoolExecutor(max_workers=6) as pool:
    results = dict(pool.map(potent, [i for i in ids if i.startswith("CHEMBL")]))
ok = {k: v for k, v in results.items() if v is not None}
hit = {k for k, v in ok.items() if v > 0}
print(f"ChEMBL potent human activity available: {len(hit)}/{len(ok)} (lookups failed: {len(results) - len(ok)})")
union = hit | set(dc_hit)
print(f"closed by either source: {len(union)}/{len(ids)}")
left = [meta[i]["name"] or i for i in ids if i not in union and i in meta]
print("still no target evidence (sample):", left[:60])
print("key cases:")
for name in ["trofinetide", "acetylcysteine", "minocycline", "folinic acid", "leucovorin", "basmisanil", "blarcamesine", "bexicaserin", "solriamfetol", "cannabidivarin", "sulforaphane", "nnz-2591"]:
    found = [i for i in ids if i in meta and meta[i]["name"] and meta[i]["name"].lower() == name]
    for i in found:
        print(f"  {name:18} DrugCentral={dc_hit.get(i, [])[:5]} chembl_potent={ok.get(i)}")
json.dump({"n": len(ids), "dc": len(dc_hit), "chembl": len(hit), "union": len(union), "lookup_failed": len(results) - len(ok)}, open(OUT, "w"), indent=1)
