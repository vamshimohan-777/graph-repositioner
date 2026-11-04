"""Pre-pilot, for planning only: does trial-network structure carry disease-specific signal beyond drug popularity?

Trial-derived scores use only trials started on or before the cutoff T (entity mappings are from the current release).
The biology score uses the current Open Targets release, so it is NOT as-of and is optimistic.

Usage: python -I -X utf8 pilot_backtest.py <ot_root> <assoc_jsonl> <out_json>
"""
import collections
import json
import math
import random
import sys

import duckdb

OT, ASSOC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
for name in ["clinical_report", "clinical_indication", "drug_molecule", "drug_mechanism_of_action", "disease"]:
    con.execute(f"create view {name} as select * from read_parquet('{OT}/{name}/data.parquet')")

ROOTS = {
    "ASD": "MONDO_0005258", "ADHD": "MONDO_0007743", "ID": "HP_0001249", "GDD": "HP_0001263",
    "Tourette": "MONDO_0007661", "FragileX": "MONDO_0010383", "Rett": "MONDO_0010726", "Angelman": "MONDO_0007113",
    "PhelanMcDermid": "MONDO_0011652", "PraderWilli": "MONDO_0008300", "Down": "MONDO_0008608", "TSC": "MONDO_0001734",
    "Dravet": "MONDO_0100135", "LGS": "MONDO_0016532", "CDKL5": "MONDO_0100039", "22q11": "MONDO_0018923",
    "Williams": "MONDO_0008678",
}
info = {r[0]: (set(r[1] or []), set(r[2] or []), r[3], r[4] or []) for r in con.execute("select id, descendants, ancestors, name, therapeuticAreas from disease").fetchall()}
dis_group = collections.defaultdict(set)
group_ids = {}
for g, root in ROOTS.items():
    ids = {root} | info.get(root, (set(),))[0]
    group_ids[g] = ids
    for d in ids:
        dis_group[d].add(g)

parent, drug_name = {}, {}
for did, name, pid in con.execute("select id, name, parentId from drug_molecule").fetchall():
    parent[did] = pid or did
    drug_name[did] = name

first = {}  # (drug, disease) -> first start year
for drugs, diseases, start in con.execute(
    "select drugs, diseases, trialStartDate from clinical_report where origin='CLINICAL_TRIAL' and trialStudyType='INTERVENTIONAL' and type='INDICATION' and trialStartDate is not null"
).fetchall():
    y = start.year
    ds = {d["diseaseId"] for d in (diseases or []) if d["diseaseId"]}
    for dr in {parent.get(x["drugId"], x["drugId"]) for x in (drugs or []) if x["drugId"]}:
        for d in ds:
            key = (dr, d)
            first[key] = min(first.get(key, 9999), y)
print("dated drug-disease pairs:", len(first))

# which diseases precede a drug's first NDD trial?
by_drug = collections.defaultdict(list)
for (dr, d), y in first.items():
    by_drug[dr].append((y, d))
prior = collections.defaultdict(collections.Counter)
prior_area = collections.defaultdict(collections.Counter)
area_name = {r[0]: r[1] for r in con.execute("select id, name from disease").fetchall()}
for dr, rows in by_drug.items():
    for g in ROOTS:
        ys = [y for y, d in rows if d in group_ids[g]]
        if not ys:
            continue
        y0 = min(ys)
        seen, seen_area = set(), set()
        for y, d in rows:
            if y < y0 and d not in dis_group:
                seen.add(d)
                for a in info.get(d, (None, None, None, []))[3]:
                    seen_area.add(a)
        for d in seen:
            prior[g][d] += 1
        for a in seen_area:
            prior_area[g][a] += 1
print("\ncommonest earlier indications before first NDD-group trial")
for g in ["ASD", "ADHD", "FragileX", "Rett", "Down", "Tourette"]:
    print(f"  {g:9}", [(area_name.get(d, d), c) for d, c in prior[g].most_common(8)])
    print(f"           areas:", [(area_name.get(a, a), c) for a, c in prior_area[g].most_common(5)])

# biology score inputs (current release; flagged as not as-of)
moa_targets = collections.defaultdict(set)
for chembl_ids, targets in con.execute("select chemblIds, targets from drug_mechanism_of_action").fetchall():
    for c in chembl_ids or []:
        for t in targets or []:
            moa_targets[parent.get(c, c)].add(t)
EXCLUDE = {"clinical_precedence", "europepmc"}
assoc = collections.defaultdict(dict)
for line in open(ASSOC, encoding="utf8"):
    r = json.loads(line)
    scores = [s["score"] * (0.2 if s["id"] in {"impc", "expression_atlas"} else 1.0) for s in r["datasourceScores"] if s["id"] not in EXCLUDE]
    if scores:
        xs = sorted(scores, reverse=True)
        assoc[r["group"]][r["target"]["id"]] = sum(x / (i + 1) ** 2 for i, x in enumerate(xs)) / 1.6439


def auroc(pos, neg):
    all_ = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i, n, s = 0, len(all_), 0.0
    while i < n:
        j = i
        while j + 1 < n and all_[j + 1][0] == all_[i][0]:
            j += 1
        mid = (i + j) / 2 + 1
        s += sum(mid for k in range(i, j + 1) if all_[k][1])
        i = j + 1
    return (s - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(score, universe, positives, rng):
    jitter = {d: rng.random() * 1e-9 for d in universe}
    order = sorted(universe, key=lambda d: -(score.get(d, 0.0) + jitter[d]))
    hits, ap, at = 0, 0.0, {}
    for r, d in enumerate(order, 1):
        if d in positives:
            hits += 1
            ap += hits / r
        if r in (25, 50, 100, 250):
            at[r] = hits
    pos = [score.get(d, 0.0) for d in universe if d in positives]
    neg = [score.get(d, 0.0) for d in universe if d not in positives]
    return {"auroc": auroc(pos, neg), "ap": ap / len(positives), "r50": at.get(50, hits), "r100": at.get(100, hits), "r250": at.get(250, hits)}


def rank_norm(score, universe):
    order = sorted(universe, key=lambda d: score.get(d, 0.0))
    out, i, n = {}, 0, len(order)
    while i < n:
        j = i
        while j + 1 < n and score.get(order[j + 1], 0.0) == score.get(order[i], 0.0):
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = ((i + j) / 2 + 1) / n
        i = j + 1
    return out


rng = random.Random(7)
rows = []
pooled = collections.defaultdict(lambda: collections.defaultdict(list))
print("\nbacktest: rank drugs that have earlier non-group trials but no group trial by T; positive = first group trial after T")
print(f"{'T':>5} {'group':10}{'cand':>6}{'pos':>5}{'base%':>7} | {'POP':>6}{'CF':>6}{'BIO*':>6}{'CF+BIO*':>8} AUROC | {'POP':>6}{'CF':>6}{'BIO*':>6}{'CF+BIO*':>8} AP | hits@100 POP/CF/BIO*/CF+BIO*")
for T in (2014, 2016, 2018, 2020, 2022):
    train = collections.defaultdict(set)  # disease -> drugs
    drug_dis = collections.defaultdict(set)
    for (dr, d), y in first.items():
        if y <= T:
            train[d].add(dr)
            drug_dis[dr].add(d)
    for g, ids in group_ids.items():
        pos_train = set().union(*(train.get(d, set()) for d in ids)) if ids else set()
        test = {dr for (dr, d), y in first.items() if d in ids and y > T} - pos_train
        universe = [dr for dr, ds in drug_dis.items() if dr not in pos_train and (ds - ids)]
        positives = test & set(universe)
        if len(positives) < 5 or len(pos_train) < 3:
            continue
        # popularity: number of distinct diseases trialled by T
        pop = {dr: len(drug_dis[dr]) for dr in universe}
        # item-based CF: disease similarity to the group's training drug set
        sim = {}
        for d, ds in train.items():
            if d in ids or not ds:
                continue
            inter = len(ds & pos_train)
            if inter:
                sim[d] = inter / math.sqrt(len(ds) * len(pos_train))
        cf = {dr: sum(sim.get(d, 0.0) for d in drug_dis[dr]) / math.sqrt(len(drug_dis[dr])) for dr in universe}
        cf_raw = {dr: sum(sim.get(d, 0.0) for d in drug_dis[dr]) for dr in universe}
        a = assoc.get(g, {})
        bio = {dr: max([a.get(t, 0.0) for t in moa_targets.get(dr, [])] + [0.0]) for dr in universe}
        rn_cf, rn_bio = rank_norm(cf_raw, universe), rank_norm(bio, universe)
        combo = {dr: rn_cf[dr] + rn_bio[dr] for dr in universe}
        m = {k: metrics(s, universe, positives, rng) for k, s in {"POP": pop, "CF": cf_raw, "CFnorm": cf, "BIO": bio, "COMBO": combo}.items()}
        rows.append({"T": T, "group": g, "cand": len(universe), "pos": len(positives), **{f"{k}_{x}": v[x] for k, v in m.items() for x in v}})
        print(f"{T:>5} {g:10}{len(universe):>6}{len(positives):>5}{100*len(positives)/len(universe):>7.2f} | {m['POP']['auroc']:>6.3f}{m['CF']['auroc']:>6.3f}{m['BIO']['auroc']:>6.3f}{m['COMBO']['auroc']:>8.3f}       | {m['POP']['ap']:>6.3f}{m['CF']['ap']:>6.3f}{m['BIO']['ap']:>6.3f}{m['COMBO']['ap']:>8.3f}    | {m['POP']['r100']}/{m['CF']['r100']}/{m['BIO']['r100']}/{m['COMBO']['r100']}")

print("\nmacro averages by T (groups with >=5 positives)")
for T in (2014, 2016, 2018, 2020, 2022):
    rs = [r for r in rows if r["T"] == T]
    if not rs:
        continue
    avg = lambda key: sum(r[key] for r in rs) / len(rs)
    print(f"  T={T} n_groups={len(rs)} pos={sum(r['pos'] for r in rs)} AUROC POP={avg('POP_auroc'):.3f} CF={avg('CF_auroc'):.3f} CFnorm={avg('CFnorm_auroc'):.3f} BIO*={avg('BIO_auroc'):.3f} COMBO*={avg('COMBO_auroc'):.3f} | AP POP={avg('POP_ap'):.4f} CF={avg('CF_ap'):.4f} BIO*={avg('BIO_ap'):.4f} COMBO*={avg('COMBO_ap'):.4f} | base={avg('pos')/avg('cand'):.4f}")

# truth-table spot checks
print("\ntruth spot checks in clinical_indication")
checks = {"ganaxolone": ["CDKL5"], "diazoxide choline": ["PraderWilli"], "diazoxide": ["PraderWilli"], "felbamate": ["LGS"], "fenfluramine": ["LGS"], "vigabatrin": ["TSC"], "oxytocin": ["ASD"], "melatonin": ["ASD"], "altropane": ["ADHD"], "dasotraline": ["ADHD"], "caffeine": ["ADHD"], "modafinil": ["ADHD"], "leucovorin": ["ASD"], "folinic acid": ["ASD"], "bumetanide": ["ASD"], "balovaptan": ["ASD"], "arbaclofen": ["ASD", "FragileX"], "mavoglurant": ["FragileX"], "basimglurant": ["FragileX"], "metformin": ["FragileX"]}
report = {r[0]: r[1:] for r in con.execute("select id, source, trialOverallStatus, trialPhase, qualityControls from clinical_report").fetchall()}
lookup = {(n or "").lower(): i for i, n in drug_name.items()}
for name, groups in checks.items():
    did = lookup.get(name)
    if not did:
        print(f"  {name}: not in drug table")
        continue
    root = parent.get(did, did)
    fam = [i for i, p in parent.items() if p == root]
    fam_sql = ",".join(f"'{i}'" for i in fam)
    for g in groups:
        ids = ",".join(f"'{i}'" for i in group_ids[g])
        res = con.execute(f"select diseaseId, maxClinicalStage, clinicalReportIds from clinical_indication where drugId in ({fam_sql}) and diseaseId in ({ids})").fetchall()
        for d, stage, reps in res:
            src = collections.Counter(report.get(x, ("?",))[0] for x in reps or [])
            print(f"  {name:20}{g:12}{area_name.get(d, d)[:30]:32}{stage:12}{dict(src)}")
        if not res:
            print(f"  {name:20}{g:12}(no record)")

json.dump(rows, open(OUT, "w", encoding="utf8"), indent=1)
