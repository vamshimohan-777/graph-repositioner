"""Check condition-role claims and remaining field paths. Usage: python -I -X utf8 condition_role_check.py <ndd_dir> <metadata_json>"""
import collections, json, pathlib, re, sys
ndd, meta = pathlib.Path(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf8"))
paths = set()
def walk(nodes, prefix=""):
    for n in nodes:
        p = f"{prefix}.{n['name']}" if prefix else n["name"]
        paths.add(p)
        walk(n.get("children", []), p)
walk(meta)
for p in ["protocolSection.conditionsModule.conditions", "protocolSection.conditionsModule.keywords", "protocolSection.eligibilityModule.minimumAge", "protocolSection.eligibilityModule.maximumAge",
          "protocolSection.statusModule.overallStatus", "protocolSection.armsInterventionsModule.interventions.type", "protocolSection.armsInterventionsModule.interventions.name",
          "protocolSection.outcomesModule.primaryOutcomes.measure", "protocolSection.designModule.enrollmentInfo.count", "protocolSection.statusModule.completionDateStruct", "hasResults"]:
    print(f"{p}: {'OK' if p in paths else 'NOT FOUND'}")
studies = {}
for f in ndd.glob("*.jsonl"):
    for line in f.open(encoding="utf8"):
        s = json.loads(line)
        studies[s["protocolSection"]["identificationModule"]["nctId"]] = s
DRUGLIKE = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}
JUNK = re.compile(r"\b(placebo|sham|vehicle|standard of care|usual care|treatment as usual|no treatment|no intervention|control|sugar pill|saline)\b", re.I)
GROUPS = {"Dravet": r"dravet|severe myoclonic epilepsy", "LGS": r"lennox", "TSC": r"tuberous sclerosis", "CDKL5": r"cdkl5", "Down": r"down.?s? syndrome|trisomy 21", "PraderWilli": r"prader", "ASD": r"\bautis|asperger|pervasive developmental", "ADHD": r"attention.?deficit|\badhd\b|hyperkinetic", "FragileX": r"fragile.?x", "Rett": r"\brett\b"}
ONC = re.compile(r"leuk|lymphom|cancer|carcinom|neoplasm|tumou?r|sarcoma|myelom|myelodysplas", re.I)
SEIZ = re.compile(r"seizure|epilep|spasm", re.I)
print(f"\n{'group':12}{'druglike':>9}{'seizure(primary/title)':>24}{'onc in conditions':>19}{'multi-condition':>17}")
for g, rx in GROUPS.items():
    n = seiz = onc = multi = 0
    examples = []
    for nct, s in studies.items():
        ps = s["protocolSection"]
        conds = ps.get("conditionsModule", {}).get("conditions", []) or []
        mesh = [m.get("term", "") for m in s.get("derivedSection", {}).get("conditionBrowseModule", {}).get("meshes", []) or []]
        if not re.search(rx, " | ".join(conds + mesh).lower()):
            continue
        ints = ps.get("armsInterventionsModule", {}).get("interventions", []) or []
        if not any(i.get("type") in DRUGLIKE and not JUNK.search(i.get("name") or "") for i in ints):
            continue
        n += 1
        primary = " ".join(o.get("measure", "") for o in ps.get("outcomesModule", {}).get("primaryOutcomes", []) or [])
        title = (ps["identificationModule"].get("briefTitle") or "") + " " + (ps["identificationModule"].get("officialTitle") or "")
        if SEIZ.search(primary + " " + title):
            seiz += 1
        if ONC.search(" ".join(conds + mesh)):
            onc += 1
            if len(examples) < 2:
                examples.append((nct, conds[:3]))
        if len(conds) > 1:
            multi += 1
    print(f"{g:12}{n:>9}{seiz:>17} ({100*seiz/max(n,1):3.0f}%){onc:>13} ({100*onc/max(n,1):3.0f}%){multi:>11} ({100*multi/max(n,1):3.0f}%)  {examples}")
