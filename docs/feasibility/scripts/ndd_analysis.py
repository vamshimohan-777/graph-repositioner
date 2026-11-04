"""Feasibility analysis over the NDD probe data. Usage: python -I ndd_analysis.py <ndd_dir> <ot_root> <assoc_jsonl> <out_json>"""
import collections
import json
import pathlib
import re
import sys

import duckdb

NDD_DIR, OT, ASSOC, OUT = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
result = {}

STRICT = {
    "ASD": r"\bautis|asperger|pervasive developmental",
    "ADHD": r"attention.?deficit|\badhd\b|hyperkinetic",
    "ID_DD": r"intellectual disab|developmental delay|developmental disab|mental retard",
    "NDD_generic": r"neurodevelopmental",
    "Tourette_Tic": r"tourette|\btics?\b|\btic disorder",
    "FragileX": r"fragile.?x",
    "Rett": r"\brett\b",
    "Angelman": r"angelman",
    "PhelanMcDermid": r"phelan|22q13|shank3",
    "PraderWilli": r"prader",
    "Down": r"down.?s? syndrome|trisomy 21",
    "TSC": r"tuberous sclerosis",
    "Dravet": r"dravet|severe myoclonic epilepsy",
    "LGS": r"lennox",
    "CDKL5": r"cdkl5",
    "22q11": r"22q11|digeorge|velocardiofacial",
    "Williams": r"williams.?(beuren)?.?syndrome",
    "DCD": r"coordination disorder",
    "Learning": r"dyslexia|learning dis|dyscalculia",
    "Language": r"language (disorder|impair|delay)|speech sound|apraxia of speech",
    "FASD": r"fetal alcohol",
}
DRUGLIKE = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}
JUNK = re.compile(r"\b(placebo|sham|vehicle|standard of care|usual care|treatment as usual|no treatment|no intervention|control|sugar pill|saline)\b", re.I)


def year(date):
    return int(date[:4]) if date else None


# ---------------------------------------------------------------- load + dedupe
studies = {}
hit_groups = collections.defaultdict(set)
for path in NDD_DIR.glob("*.jsonl"):
    for line in path.open(encoding="utf8"):
        s = json.loads(line)
        nct = s["protocolSection"]["identificationModule"]["nctId"]
        studies[nct] = s
        hit_groups[path.stem].add(nct)


def parse(s):
    ps, ds = s["protocolSection"], s.get("derivedSection", {})
    arms = ps.get("armsInterventionsModule", {}).get("armGroups", []) or []
    arm_type = {a.get("label"): a.get("type") for a in arms}
    ints = []
    for iv in ps.get("armsInterventionsModule", {}).get("interventions", []) or []:
        types = {arm_type.get(l) for l in iv.get("armGroupLabels", []) or []} - {None}
        if "EXPERIMENTAL" in types:
            role = "experimental"
        elif types & {"ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "SHAM_COMPARATOR", "NO_INTERVENTION"}:
            role = "comparator_only"
        elif types:
            role = "other_arm"
        else:
            role = "no_arm_info"
        ints.append({"name": iv.get("name") or "", "type": iv.get("type"), "other": iv.get("otherNames", []) or [], "role": role})
    status = ps.get("statusModule", {})
    design = ps.get("designModule", {})
    return {
        "nct": ps["identificationModule"]["nctId"],
        "conds": ps.get("conditionsModule", {}).get("conditions", []) or [],
        "cond_mesh": [m.get("term", "") for m in ds.get("conditionBrowseModule", {}).get("meshes", []) or []],
        "int_mesh": [m.get("term", "") for m in ds.get("interventionBrowseModule", {}).get("meshes", []) or []],
        "phases": design.get("phases", []) or [],
        "purpose": (design.get("designInfo") or {}).get("primaryPurpose"),
        "status": status.get("overallStatus"),
        "why": status.get("whyStopped"),
        "first_post": (status.get("studyFirstPostDateStruct") or {}).get("date"),
        "ages": ps.get("eligibilityModule", {}).get("stdAges", []) or [],
        "has_results": s.get("hasResults", False),
        "ints": ints,
    }


parsed = {nct: parse(s) for nct, s in studies.items()}
result["n_unique_hits"] = len(parsed)

# ---------------------------------------------------------------- strict membership
strict = collections.defaultdict(set)
for nct, p in parsed.items():
    text = " | ".join(p["conds"] + p["cond_mesh"]).lower()
    for group, rx in STRICT.items():
        if re.search(rx, text):
            strict[group].add(nct)


def is_druglike(p):
    return any(i["type"] in DRUGLIKE and not JUNK.search(i["name"]) for i in p["ints"])


def has_supp(p):
    return any(i["type"] == "DIETARY_SUPPLEMENT" for i in p["ints"])


table = []
for group in STRICT:
    ncts = strict[group]
    dl = [n for n in ncts if is_druglike(parsed[n])]
    late = [n for n in dl if set(parsed[n]["phases"]) & {"PHASE2", "PHASE3", "PHASE4"}]
    term = [n for n in dl if parsed[n]["status"] in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}]
    table.append({
        "group": group,
        "api_hits": len(hit_groups.get(group, [])),
        "strict_condition": len(ncts),
        "drug_like": len(dl),
        "supp_only": sum(1 for n in ncts if has_supp(parsed[n]) and not is_druglike(parsed[n])),
        "phase2plus": len(late),
        "phase3plus": sum(1 for n in dl if set(parsed[n]["phases"]) & {"PHASE3", "PHASE4"}),
        "stopped": len(term),
        "why_text": sum(1 for n in term if parsed[n]["why"]),
        "with_results": sum(1 for n in dl if parsed[n]["has_results"]),
        "child": sum(1 for n in dl if "CHILD" in parsed[n]["ages"]),
    })
result["per_group"] = table
print(f"{'group':16}{'apiHits':>8}{'strict':>8}{'drugLk':>8}{'supOnly':>8}{'Ph2+':>7}{'Ph3+':>7}{'stop':>6}{'why':>6}{'res':>6}{'child':>7}")
for r in table:
    print(f"{r['group']:16}{r['api_hits']:>8}{r['strict_condition']:>8}{r['drug_like']:>8}{r['supp_only']:>8}{r['phase2plus']:>7}{r['phase3plus']:>7}{r['stopped']:>6}{r['why_text']:>6}{r['with_results']:>6}{r['child']:>7}")

all_strict = set().union(*strict.values())
druglike_all = {n for n in all_strict if is_druglike(parsed[n])}
core_groups = [g for g in STRICT if g != "NDD_generic"]
result["n_strict_any"] = len(all_strict)
result["n_druglike_any"] = len(druglike_all)
print("\nunique strict NDD interventional:", len(all_strict), " drug-like:", len(druglike_all))
print("purpose:", collections.Counter(parsed[n]["purpose"] for n in druglike_all).most_common(8))
print("status:", collections.Counter(parsed[n]["status"] for n in druglike_all).most_common(8))
print("phases:", collections.Counter(tuple(parsed[n]["phases"]) for n in druglike_all).most_common(8))
multi = sum(1 for n in druglike_all if sum(1 for g in core_groups if n in strict[g]) > 1)
print("drug-like trials matching >1 NDD group:", multi)
result["multi_group_trials"] = multi

# ---------------------------------------------------------------- arm roles
roles = collections.Counter()
for n in druglike_all:
    for i in parsed[n]["ints"]:
        if i["type"] in DRUGLIKE and not JUNK.search(i["name"]):
            roles[i["role"]] += 1
print("drug-like intervention roles:", roles.most_common())
result["roles"] = dict(roles)
print("comparator-labelled placebo-ish interventions:", sum(1 for n in druglike_all for i in parsed[n]["ints"] if JUNK.search(i["name"])))

# ---------------------------------------------------------------- OT drug dictionary + naive resolver
con = duckdb.connect()
for name in ["clinical_report", "clinical_indication", "evidence_clinical_precedence", "drug_molecule", "drug_mechanism_of_action", "disease", "evidence_gene2phenotype"]:
    con.execute(f"create view {name} as select * from read_parquet('{OT}/{name}/data.parquet')")

SALT = r"(hydrochloride|hcl|sodium|potassium|calcium|magnesium|maleate|sulfate|sulphate|mesylate|tartrate|acetate|citrate|fumarate|phosphate|succinate|besylate|bromide|chloride|nitrate|lactate|gluconate)"
FORM = r"(tablets?|capsules?|oral|solution|suspension|injection|infusion|intranasal|nasal|spray|extended.release|immediate.release|modified.release|controlled.release|er|xr|xl|sr|ir|cr|od|dose|doses|high|low|medium|daily|bid|qd|tid|patch|topical|gel|cream|syrup|liquid|drops|mg|mcg)"


def n0(s):
    return re.sub(r"\s+", " ", s.lower().replace("®", "").replace("™", "")).strip()


def n1(s):
    s = n0(s)
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(r"\b\d+(\.\d+)?\s*(mg|mcg|ug|µg|g|ml|iu|units?|%|mg/kg|mcg/kg)(/\w+)?\b", " ", s)
    s = re.sub(rf"\b{SALT}\b", " ", s)
    s = re.sub(rf"\b{FORM}\b", " ", s)
    s = re.sub(r"[^a-z0-9\- ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


name2id = {}
ambiguous = set()
parent = {}
drug_name = {}
for did, name, pid, syn, trade in con.execute("select id, name, parentId, synonyms, tradeNames from drug_molecule").fetchall():
    root = pid or did
    parent[did] = root
    drug_name[did] = name
    for lab in [name] + [x["label"] for x in (syn or [])] + [x["label"] for x in (trade or [])]:
        if not lab:
            continue
        for key in {n0(lab), n1(lab)}:
            if key and len(key) > 2:
                if key in name2id and name2id[key] != root:
                    ambiguous.add(key)
                name2id.setdefault(key, root)
print("\nOT drug dictionary keys:", len(name2id), "ambiguous:", len(ambiguous), "drugs:", len(set(parent.values())))

moa_drugs, moa_targets = {}, collections.defaultdict(set)
sign_ok = 0
actions = collections.Counter()
for chembl_ids, targets, action in con.execute("select chemblIds, targets, actionType from drug_mechanism_of_action").fetchall():
    for c in chembl_ids or []:
        r = parent.get(c, c)
        for t in targets or []:
            moa_targets[r].add(t)
        moa_drugs.setdefault(r, []).append(action)
SIGN_NEG = {"INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR", "NEGATIVE MODULATOR", "INVERSE AGONIST", "ANTISENSE INHIBITOR", "RNAI INHIBITOR", "DEGRADER", "ALLOSTERIC ANTAGONIST", "DISRUPTING AGENT"}
SIGN_POS = {"AGONIST", "PARTIAL AGONIST", "ACTIVATOR", "OPENER", "POSITIVE ALLOSTERIC MODULATOR", "POSITIVE MODULATOR", "STABILISER", "EXOGENOUS PROTEIN", "EXOGENOUS GENE", "RELEASING AGENT"}
with_any = sum(1 for d in set(parent.values()) if d in moa_targets)
print("drugs with >=1 mechanism target:", with_any)


def split_combo(name):
    return [p for p in re.split(r"\s*(?:\+|/|;|,|\band\b|\bwith\b|\bplus\b)\s*", name) if p.strip()]


tier = collections.Counter()
unique_names = {}
trial_drugs = collections.defaultdict(set)  # nct -> resolved parents with role
for n in druglike_all:
    p = parsed[n]
    for i in p["ints"]:
        if i["type"] not in DRUGLIKE or JUNK.search(i["name"]):
            continue
        raw = i["name"]
        found, how = None, None
        if n0(raw) in name2id:
            found, how = {name2id[n0(raw)]}, "T1_exact"
        elif n1(raw) in name2id:
            found, how = {name2id[n1(raw)]}, "T2_cleaned"
        else:
            parts = [q for q in (n1(x) for x in split_combo(raw)) if q in name2id]
            if parts:
                found, how = {name2id[q] for q in parts}, "T3_combo_split"
            else:
                others = [name2id[n1(o)] for o in i["other"] if n1(o) in name2id]
                if others:
                    found, how = set(others), "T4_otherNames"
                else:
                    meshes = [name2id[n1(m)] for m in p["int_mesh"] if n1(m) in name2id]
                    if len(meshes) == 1:
                        found, how = set(meshes), "T5_trial_mesh"
        how = how or "unresolved"
        tier[how] += 1
        key = n0(raw)
        unique_names.setdefault(key, {"how": how, "n": 0, "found": found})
        unique_names[key]["n"] += 1
        if found:
            for d in found:
                trial_drugs[n].add((d, i["role"]))

total_m = sum(tier.values())
print("\nnaive resolver over drug-like mentions:", total_m)
for k, v in sorted(tier.items()):
    print(f"  {k:16}{v:>7} {100*v/total_m:5.1f}%")
uniq_tier = collections.Counter(v["how"] for v in unique_names.values())
print("unique strings:", len(unique_names), {k: f"{100*v/len(unique_names):.1f}%" for k, v in sorted(uniq_tier.items())})
result["resolver"] = {"mentions": total_m, "tiers": dict(tier), "unique": len(unique_names), "unique_tiers": dict(uniq_tier)}
unres = sorted(((v["n"], k) for k, v in unique_names.items() if v["how"] == "unresolved"), reverse=True)
print("top unresolved:", [f"{k} ({c})" for c, k in unres[:45]])
print("random-ish unresolved:", [k for c, k in unres[200:230]])

resolved_drugs = {d for s in trial_drugs.values() for d, r in s}
resolved_exp = {d for s in trial_drugs.values() for d, r in s if r == "experimental"}
with_moa = {d for d in resolved_drugs if d in moa_targets}
print(f"\nresolved parent drugs: {len(resolved_drugs)}; with mechanism target: {len(with_moa)} ({100*len(with_moa)/max(1,len(resolved_drugs)):.1f}%)")
result["resolved_drugs"] = len(resolved_drugs)
result["resolved_with_moa"] = len(with_moa)
no_moa = collections.Counter()
for s in trial_drugs.values():
    for d in {d for d, r in s}:
        if d not in moa_targets:
            no_moa[drug_name.get(d, d)] += 1
print("most-trialled resolved drugs WITHOUT mechanism:", no_moa.most_common(30))
result["resolved_no_moa_ids"] = sorted(d for d in resolved_drugs if d not in moa_targets)
result["phase_counts"] = {str(k): v for k, v in collections.Counter(tuple(parsed[n]["phases"]) for n in druglike_all).items()}

# trials retaining a drug with mechanism
trial_with_moa = sum(1 for n, s in trial_drugs.items() if any(d in moa_targets for d, r in s))
print(f"drug-like NDD trials: {len(druglike_all)}; >=1 resolved drug: {len(trial_drugs)}; >=1 resolved drug with mechanism: {trial_with_moa}")
result["trials_resolved"] = len(trial_drugs)
result["trials_with_moa"] = trial_with_moa

# ---------------------------------------------------------------- OT clinical_report vs our parse
ot_rows = con.execute("select upper(id), drugs, diseases, clinicalStage, trialStopReasonCategories, qualityControls from clinical_report where origin='CLINICAL_TRIAL'").fetchall()
ot_by_nct = {r[0]: r for r in ot_rows}
print("\nOT CT.gov-derived reports:", len(ot_rows))
covered = druglike_all & set(ot_by_nct)
print(f"drug-like NDD trials present in OT clinical_report: {len(covered)} / {len(druglike_all)} ({100*len(covered)/len(druglike_all):.1f}%)")
result["ot_trial_coverage"] = [len(covered), len(druglike_all)]
role_of_ot = collections.Counter()
ot_drugs_per_trial = []
for n in covered:
    r = ot_by_nct[n]
    p = parsed[n]
    by_name = {}
    for i in p["ints"]:
        by_name[n0(i["name"])] = i["role"]
        for o in i["other"]:
            by_name.setdefault(n0(o), i["role"])
    ds = r[1] or []
    ot_drugs_per_trial.append(len(ds))
    for d in ds:
        key = n0(d["drugFromSource"] or "")
        role_of_ot[by_name.get(key, "name_not_matched")] += 1
total_ot = sum(role_of_ot.values())
print("OT drug entries, role in the CT.gov record:", {k: f"{v} ({100*v/total_ot:.1f}%)" for k, v in role_of_ot.most_common()})
result["ot_roles"] = dict(role_of_ot)

ours, theirs, both = 0, 0, 0
missing_in_ot, missing_in_ours = collections.Counter(), collections.Counter()
for n in covered:
    r = ot_by_nct[n]
    a = {d for d, role in trial_drugs.get(n, set())}
    b = {parent.get(d["drugId"], d["drugId"]) for d in (r[1] or []) if d["drugId"]}
    ours += len(a)
    theirs += len(b)
    both += len(a & b)
    for x in a - b:
        missing_in_ot[drug_name.get(x, x)] += 1
    for x in b - a:
        missing_in_ours[drug_name.get(x, x)] += 1
print(f"trial-drug pairs on shared trials: naive={ours} OT={theirs} agree={both}")
result["pair_agreement"] = {"naive": ours, "ot": theirs, "agree": both}
print("in naive not OT:", missing_in_ot.most_common(15))
print("in OT not naive:", missing_in_ours.most_common(15))

stop = collections.Counter()
for n in covered:
    for c in ot_by_nct[n][4] or []:
        stop[c] += 1
print("stop-reason categories on NDD drug-like trials:", stop.most_common())
result["ndd_stop_reasons"] = dict(stop)

# ---------------------------------------------------------------- disease sets
ROOTS = {
    "ASD": "MONDO_0005258", "ADHD": "MONDO_0007743", "ID": "HP_0001249", "GDD": "HP_0001263",
    "Tourette": "MONDO_0007661", "FragileX": "MONDO_0010383", "Rett": "MONDO_0010726", "Angelman": "MONDO_0007113",
    "PhelanMcDermid": "MONDO_0011652", "PraderWilli": "MONDO_0008300", "Down": "MONDO_0008608", "TSC": "MONDO_0001734",
    "Dravet": "MONDO_0100135", "LGS": "MONDO_0016532", "CDKL5": "MONDO_0100039", "22q11": "MONDO_0018923",
    "Williams": "MONDO_0008678", "Dyslexia": "MONDO_0005489",
}
desc = {r[0]: set(r[1] or []) for r in con.execute("select id, descendants from disease").fetchall()}
dis_group = {}
for g, root in ROOTS.items():
    for did in {root} | desc.get(root, set()):
        dis_group.setdefault(did, set()).add(g)
all_ids = sorted(dis_group)
id_list = ",".join(f"'{i}'" for i in all_ids)

print("\n--- clinical_indication stage counts per NDD group")
rows = con.execute(f"select diseaseId, drugId, maxClinicalStage, clinicalReportIds from clinical_indication where diseaseId in ({id_list})").fetchall()
stage_by_group = collections.defaultdict(lambda: collections.defaultdict(set))
for did, drug, stage, reports in rows:
    for g in dis_group[did]:
        stage_by_group[g][stage].add(parent.get(drug, drug))
truth = {}
for g in ROOTS:
    s = stage_by_group[g]
    total = len(set().union(*s.values())) if s else 0
    appr = sorted(drug_name.get(d, d) or d for d in s.get("APPROVAL", set()))
    ph3 = len(s.get("PHASE_3", set()))
    print(f"  {g:16} drugs={total:>4} approval={len(appr):>3} ph3={ph3:>3} :: {appr[:28]}")
    truth[g] = {"total": total, "approval": len(appr), "phase3": ph3, "approved_names": appr}
result["truth"] = truth

# where do ASD 'approval' records come from?
print("\n--- provenance of NDD APPROVAL records")
rep_source = {r[0]: r[1] for r in con.execute("select id, source from clinical_report").fetchall()}
for g in ["ASD", "ADHD", "Rett", "FragileX", "Tourette", "Dravet", "TSC"]:
    prov = collections.Counter()
    per_drug = collections.defaultdict(collections.Counter)
    for did, drug, stage, reports in rows:
        if g in dis_group[did] and stage == "APPROVAL":
            for rid in reports or []:
                src = rep_source.get(rid, "?")
                prov[src] += 1
                per_drug[drug_name.get(parent.get(drug, drug), drug)][src] += 1
    print(f"  {g}: {prov.most_common(6)}")
    if g in {"ASD", "FragileX", "Rett"}:
        for dn, c in per_drug.items():
            print(f"     {dn}: {dict(c)}")

# ---------------------------------------------------------------- repurposing events through time
print("\n--- repurposing events via OT reports with start dates")
reports = con.execute("select drugs, diseases, trialStartDate, trialStudyType, type from clinical_report where origin='CLINICAL_TRIAL' and trialStudyType='INTERVENTIONAL' and trialStartDate is not null").fetchall()
first_any = {}
first_pair = {}
for drugs, diseases, start, _, typ in reports:
    if typ != "INDICATION":
        continue
    y = start.year
    dids = [d["diseaseId"] for d in (diseases or []) if d["diseaseId"]]
    ndd = {g for d in dids for g in dis_group.get(d, [])}
    non_ndd = any(d not in dis_group for d in dids)
    for dr in drugs or []:
        if not dr["drugId"]:
            continue
        p0 = parent.get(dr["drugId"], dr["drugId"])
        if non_ndd:
            first_any[p0] = min(first_any.get(p0, 9999), y)
        for g in ndd:
            first_pair[(p0, g)] = min(first_pair.get((p0, g), 9999), y)
print("distinct (drug, NDD-group) pairs with dated trial evidence:", len(first_pair))
repurp = {k: v for k, v in first_pair.items() if first_any.get(k[0], 9999) < v}
print("...of which the drug was already in a non-NDD trial earlier (repurposing-type events):", len(repurp))
for T in [2014, 2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024]:
    after = [k for k, v in repurp.items() if v > T]
    with_moa_after = [k for k in after if k[0] in moa_targets]
    by_g = collections.Counter(k[1] for k in with_moa_after)
    print(f"  T={T}: post-T repurposing pairs={len(after)}, with mechanism={len(with_moa_after)}; top groups {by_g.most_common(5)}")
result["repurp_pairs"] = {str(T): len([k for k, v in repurp.items() if v > T and k[0] in moa_targets]) for T in range(2014, 2025)}
result["repurp_by_group_2020"] = dict(collections.Counter(k[1] for k, v in repurp.items() if v > 2020 and k[0] in moa_targets))

# ---------------------------------------------------------------- seed sets + leak
assoc = collections.defaultdict(dict)
for line in open(ASSOC, encoding="utf8"):
    r = json.loads(line)
    assoc[r["group"]][r["target"]["id"]] = r
WEIGHTS = collections.defaultdict(lambda: 1.0, {"europepmc": 0.2, "expression_atlas": 0.2, "impc": 0.2, "ot_crispr_validation": 0.5, "ot_crispr": 0.5, "cancer_biomarkers": 0.5})
MAXH = sum(1 / i ** 2 for i in range(1, 2000))


def harmonic(scores):
    xs = sorted(scores, reverse=True)
    return sum(x / (i + 1) ** 2 for i, x in enumerate(xs)) / MAXH


def recompute(row, exclude=()):
    return harmonic([s["score"] * WEIGHTS[s["id"]] for s in row["datasourceScores"] if s["id"] not in exclude])


errs = []
for row in assoc["ASD"].values():
    errs.append(abs(recompute(row) - row["score"]))
errs.sort()
print(f"\nharmonic re-implementation vs OT overall on ASD: median abs err={errs[len(errs)//2]:.5f}, p95={errs[int(len(errs)*.95)]:.5f}")
result["harmonic_err"] = [errs[len(errs) // 2], errs[int(len(errs) * .95)]]

GENETIC_SOURCES = {"gene2phenotype", "genomics_england", "orphanet", "clingen", "eva", "uniprot_variants", "uniprot_literature", "gene_burden", "gwas_credible_sets"}
CURATED_SOURCES = {"gene2phenotype", "genomics_england", "orphanet", "clingen", "uniprot_variants", "uniprot_literature", "eva"}
symbol = {}
seed_sets = {}
print("\n--- seeds per group")
print(f"{'group':16}{'all':>7}{'noClin':>8}{'geno>=.5':>9}{'curated>=.5':>12}{'clinDriven@top100':>19}{'hasDrugT':>9}")
all_targets_with_drug = set().union(*moa_targets.values())
for g, rows_g in assoc.items():
    geno, cur, clin_only_top = set(), set(), 0
    ranked = sorted(rows_g.values(), key=lambda r: r["score"], reverse=True)[:100]
    for row in ranked:
        scores = {s["id"]: s["score"] for s in row["datasourceScores"]}
        without = recompute(row, exclude={"clinical_precedence"})
        if "clinical_precedence" in scores and without < 0.5 * row["score"]:
            clin_only_top += 1
    for tid, row in rows_g.items():
        symbol[tid] = row["target"]["approvedSymbol"]
        sc = {s["id"]: s["score"] for s in row["datasourceScores"]}
        if max([sc.get(k, 0) for k in GENETIC_SOURCES] + [0]) >= 0.5:
            geno.add(tid)
        if max([sc.get(k, 0) for k in CURATED_SOURCES] + [0]) >= 0.5:
            cur.add(tid)
    seed_sets[g] = cur
    no_clin = sum(1 for r in rows_g.values() if any(s["id"] != "clinical_precedence" for s in r["datasourceScores"]))
    print(f"{g:16}{len(rows_g):>7}{no_clin:>8}{len(geno):>9}{len(cur):>12}{clin_only_top:>19}{len(cur & all_targets_with_drug):>9}")
result["seeds"] = {g: {"all": len(assoc[g]), "curated": len(seed_sets[g]), "druggable": len(seed_sets[g] & all_targets_with_drug)} for g in assoc}

# leak demo: rank known drugs by max(target association), with vs without the clinical source
drug_lookup = {n0(name): did for did, name in con.execute("select id, name from drug_molecule").fetchall() if name}
KNOWN = {
    "ASD": ["risperidone", "aripiprazole"],
    "ADHD": ["methylphenidate", "atomoxetine", "guanfacine", "clonidine", "viloxazine", "dexmethylphenidate", "lisdexamfetamine"],
    "Tourette": ["haloperidol", "pimozide", "aripiprazole"],
    "Rett": ["trofinetide"],
    "Dravet": ["stiripentol", "fenfluramine", "cannabidiol"],
    "TSC": ["everolimus", "cannabidiol"],
}
print("\n--- leak demo: rank among mechanism-annotated drugs (1 = top), scoring drug by max target association")
for g, names in KNOWN.items():
    rows_g = assoc[g]
    with_clin, without = {}, {}
    for d, targets in moa_targets.items():
        a = [rows_g[t]["score"] for t in targets if t in rows_g]
        b = [recompute(rows_g[t], exclude={"clinical_precedence"}) for t in targets if t in rows_g]
        with_clin[d] = max(a) if a else 0.0
        without[d] = max(b) if b else 0.0
    def rank(score, d):
        v = score.get(d, 0.0)
        return 1 + sum(1 for x in score.values() if x > v)
    for name in names:
        did = drug_lookup.get(name)
        root = parent.get(did, did)
        tops = sorted(((rows_g[t]["score"], symbol.get(t, t)) for t in moa_targets.get(root, []) if t in rows_g), reverse=True)[:3]
        print(f"  {g:9}{name:20} with_clinical rank={rank(with_clin, root):>5}  without_clinical rank={rank(without, root):>5}  of {len(with_clin)} | {[(s, round(v, 3)) for v, s in tops]}")

# ---------------------------------------------------------------- popularity + trial-lookup baselines (global, disease-blind)
print("\n--- global baselines against APPROVAL indications")
pair_count = collections.Counter()
drug_total = collections.Counter()
for drugs, diseases in con.execute("select drugs, diseases from clinical_report where origin='CLINICAL_TRIAL' and type='INDICATION'").fetchall():
    ds = {d["diseaseId"] for d in (diseases or []) if d["diseaseId"]}
    for dr in {parent.get(x["drugId"], x["drugId"]) for x in (drugs or []) if x["drugId"]}:
        drug_total[dr] += 1
        for d in ds:
            pair_count[(dr, d)] += 1
approved = collections.defaultdict(set)
for drug, dis in con.execute("select drugId, diseaseId from clinical_indication where maxClinicalStage='APPROVAL'").fetchall():
    approved[dis].add(parent.get(drug, drug))
# drugs that appear anywhere in trials form the candidate universe
universe = list(drug_total)
print("candidate universe (drugs with >=1 CT.gov report):", len(universe))
aucs, aps, aucs_lookup, recalls_lookup, n_d = [], [], [], [], 0
for dis, positives in approved.items():
    pos = [d for d in positives if d in drug_total]
    if len(pos) < 5:
        continue
    n_d += 1
    # disease-blind popularity with the evaluated disease's own trials subtracted
    scores = [(drug_total[d] - pair_count[(d, dis)], d in positives) for d in universe]
    scores.sort(key=lambda x: x[0])
    # AUROC via rank-sum with mid-ranks
    ranks, i = {}, 0
    n = len(scores)
    sum_pos = 0.0
    while i < n:
        j = i
        while j + 1 < n and scores[j + 1][0] == scores[i][0]:
            j += 1
        mid = (i + j) / 2 + 1
        for k in range(i, j + 1):
            if scores[k][1]:
                sum_pos += mid
        i = j + 1
    n_pos = sum(1 for s in scores if s[1])
    n_neg = n - n_pos
    aucs.append((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    desc_sorted = sorted(scores, key=lambda x: -x[0])
    hits, ap = 0, 0.0
    for r, (v, y) in enumerate(desc_sorted, 1):
        if y:
            hits += 1
            ap += hits / r
    aps.append(ap / n_pos)
    # trial-edge lookup: does a trial edge for this very disease exist?
    recalls_lookup.append(sum(1 for d in pos if pair_count[(d, dis)] > 0) / len(pos))
aucs.sort(); aps.sort(); recalls_lookup.sort()
mean = lambda x: sum(x) / len(x)
print(f"diseases evaluated (>=5 approved drugs in universe): {n_d}")
print(f"disease-blind popularity (own-disease trials removed): mean AUROC={mean(aucs):.3f} median={aucs[len(aucs)//2]:.3f}; mean AP={mean(aps):.3f}; base rate approx {mean([len([d for d in approved[x] if d in drug_total])/len(universe) for x in approved if len([d for d in approved[x] if d in drug_total])>=5]):.4f}")
print(f"trial-edge lookup recall of approved pairs (same disease ID): mean={mean(recalls_lookup):.3f} median={recalls_lookup[len(recalls_lookup)//2]:.3f}")
result["popularity_auc"] = {"mean_auroc": mean(aucs), "median_auroc": aucs[len(aucs)//2], "mean_ap": mean(aps), "n_diseases": n_d, "lookup_recall_mean": mean(recalls_lookup)}

# ---------------------------------------------------------------- direction-of-effect coverage
print("\n--- direction coverage for curated seed genes")
g2p = con.execute("select targetId, diseaseId, directionOnTarget, directionOnTrait, allelicRequirements, variantFunctionalConsequenceId from evidence_gene2phenotype").fetchall()
dir_by_target = collections.defaultdict(set)
for tid, did, dt, dtr, ar, vfc in g2p:
    if dt:
        dir_by_target[tid].add(dt)
all_seeds = set().union(*seed_sets.values()) if seed_sets else set()
print("curated seeds (union):", len(all_seeds), " with Gene2Phenotype directionOnTarget:", len(all_seeds & set(dir_by_target)))
sign_target = collections.defaultdict(set)
for chembl_ids, targets, action in con.execute("select chemblIds, targets, actionType from drug_mechanism_of_action").fetchall():
    s = -1 if action in SIGN_NEG else (1 if action in SIGN_POS else 0)
    if s:
        for t in targets or []:
            sign_target[t].add(s)
print("seeds that are direct, signed drug targets:", len(all_seeds & set(sign_target)), "; plus G2P direction:", len(all_seeds & set(sign_target) & set(dir_by_target)))
total_moa = con.execute("select count(*) from drug_mechanism_of_action").fetchone()[0]
signed_moa = con.execute("select count(*) from drug_mechanism_of_action where actionType in (%s)" % ",".join(f"'{x}'" for x in SIGN_NEG | SIGN_POS)).fetchone()[0]
print(f"mechanism rows with mappable sign: {signed_moa}/{total_moa} = {100*signed_moa/total_moa:.1f}%")
result["direction"] = {"seeds_union": len(all_seeds), "seeds_with_dir": len(all_seeds & set(dir_by_target)), "seeds_signed_targets": len(all_seeds & set(sign_target)), "seeds_both": len(all_seeds & set(sign_target) & set(dir_by_target)), "moa_signed": signed_moa, "moa_total": total_moa}

pathlib.Path(OUT).write_text(json.dumps(result, indent=2, default=str), encoding="utf8")
print("\nwrote", OUT)
