"""Fetch target associations with per-datasource scores for NDD disease IDs from Open Targets GraphQL.

Usage: python -I ot_assoc.py <out_jsonl>
"""
import json
import sys
import time
import urllib.request

OUT = sys.argv[1]
API = "https://api.platform.opentargets.org/api/v4/graphql"
ROOTS = {
    "ASD": "MONDO_0005258", "ADHD": "MONDO_0007743", "ID": "HP_0001249", "GDD": "HP_0001263", "NDD_generic": "MONDO_0700092",
    "Tourette": "MONDO_0007661", "FragileX": "MONDO_0010383", "Rett": "MONDO_0010726", "Angelman": "MONDO_0007113",
    "PhelanMcDermid": "MONDO_0011652", "PraderWilli": "MONDO_0008300", "Down": "MONDO_0008608", "TSC": "MONDO_0001734",
    "Dravet": "MONDO_0100135", "LGS": "MONDO_0016532", "CDKL5": "MONDO_0100039", "22q11": "MONDO_0018923",
    "Williams": "MONDO_0008678", "Dyslexia": "MONDO_0005489",
}
QUERY = """query($id:String!,$i:Int!,$s:Int!){disease(efoId:$id){id name associatedTargets(page:{index:$i,size:$s}){count
rows{target{id approvedSymbol} score datasourceScores{id score} datatypeScores{id score}}}}}"""


def post(variables):
    body = json.dumps({"query": QUERY, "variables": variables}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json", "User-Agent": "graph-repositioner-feasibility-probe/0.1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:
            if attempt == 3:
                raise
            print("retry", exc, flush=True)
            time.sleep(4 * (attempt + 1))


with open(OUT, "w", encoding="utf8") as fh:
    for group, did in ROOTS.items():
        i, size, got, count = 0, 500, 0, None
        while True:
            payload = post({"id": did, "i": i, "s": size})
            if payload.get("errors"):
                print(group, "errors", payload["errors"][:1], flush=True)
                break
            at = payload["data"]["disease"]["associatedTargets"]
            count = at["count"]
            for row in at["rows"]:
                fh.write(json.dumps({"group": group, "disease": did, **row}) + "\n")
                got += 1
            if got >= count or not at["rows"]:
                break
            i += 1
            time.sleep(0.2)
        print(group, did, "count", count, "fetched", got, flush=True)
