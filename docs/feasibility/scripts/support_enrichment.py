"""Pre-pilot, for planning only: among drug-disease pairs that reached Phase 2 or later, what separates approved pairs from
unapproved ones: human genetic support, or trial-network attention?

Attention features use only trials started before the pair's first trial. Genetic support comes from the current release,
so it is not as-of. Approval uses regulator or label reports only. Unapproved means no such report, and it can include
pairs still in progress. Treat the output as a directional signal, not a result.

Usage: python -I -X utf8 support_enrichment.py <ot_root> <assoc_direct_dir> <out_json>
"""
import collections
import json
import math
import sys

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

OT, ASSOC_DIR, OUT = sys.argv[1:4]
con = duckdb.connect()
for name in ["clinical_report", "clinical_indication", "drug_molecule", "drug_mechanism_of_action", "disease"]:
    con.execute(f"create view {name} as select * from read_parquet('{OT}/{name}/data.parquet')")
con.execute(f"create view assoc as select * from read_parquet('{ASSOC_DIR}/*.parquet')")
print("association columns:", [r[0] for r in con.execute("describe select * from assoc").fetchall()])
print("datasources:", con.execute("select aggregationValue, count(*) c from assoc where aggregationType='datasourceId' group by 1 order by c desc").fetchall())

parent = {r[0]: (r[1] or r[0]) for r in con.execute("select id, parentId from drug_molecule").fetchall()}
area_name = {r[0]: r[1] for r in con.execute("select id, name from disease").fetchall()}
areas = {r[0]: {area_name.get(a, a) for a in (r[1] or [])} for r in con.execute("select id, therapeuticAreas from disease").fetchall()}

moa = collections.defaultdict(set)
for chembl_ids, targets in con.execute("select chemblIds, targets from drug_mechanism_of_action").fetchall():
    for c in chembl_ids or []:
        for t in targets or []:
            moa[parent.get(c, c)].add(t)

GENETIC = ("gene2phenotype", "genomics_england", "orphanet", "clingen", "eva", "uniprot_variants", "uniprot_literature", "gene_burden", "gwas_credible_sets")
in_list = ",".join(f"'{x}'" for x in GENETIC)
support = collections.defaultdict(dict)
for dis, tgt, score in con.execute(f"select diseaseId, targetId, max(associationScore) from assoc where aggregationType='datasourceId' and aggregationValue in ({in_list}) group by 1,2").fetchall():
    support[dis][tgt] = score
print("diseases with direct genetic evidence:", len(support))

REG = {"FDA", "EMA Human Drugs", "EMA", "PMDA", "DailyMed", "Health Canada", "MHRA", "TGA", "MEDSAFE", "HPRA"}
source_of = {r[0]: r[1] for r in con.execute("select id, source from clinical_report").fetchall()}
pairs = collections.defaultdict(lambda: {"stages": set(), "reg": False})
for drug, dis, stage, reports in con.execute("select drugId, diseaseId, maxClinicalStage, clinicalReportIds from clinical_indication").fetchall():
    k = (parent.get(drug, drug), dis)
    pairs[k]["stages"].add(stage)
    if stage == "APPROVAL" and any(source_of.get(r) in REG for r in reports or []):
        pairs[k]["reg"] = True
LATE = {"PHASE_2", "PHASE_2_3", "PHASE_3", "PREAPPROVAL"}
EARLY_OR_OTHER = {"PHASE_1", "PHASE_1_2", "EARLY_PHASE_1", "IND", "PRECLINICAL", "UNKNOWN"}

# dated trial history
first = {}
for drugs, diseases, start in con.execute("select drugs, diseases, trialStartDate from clinical_report where origin='CLINICAL_TRIAL' and trialStudyType='INTERVENTIONAL' and type='INDICATION' and trialStartDate is not null").fetchall():
    ds = {d["diseaseId"] for d in (diseases or []) if d["diseaseId"]}
    for dr in {parent.get(x["drugId"], x["drugId"]) for x in (drugs or []) if x["drugId"]}:
        for d in ds:
            first[(dr, d)] = min(first.get((dr, d), 9999), start.year)
events = sorted(((y, dr, d) for (dr, d), y in first.items()))
drug_first = {}
for y, dr, d in events:
    drug_first[dr] = min(drug_first.get(dr, 9999), y)

records = []
for (dr, dis), v in pairs.items():
    if dr not in moa or (dr, dis) not in first:
        continue
    approved = v["reg"]
    if approved:
        y = 1
    elif v["stages"] & LATE and "APPROVAL" not in v["stages"]:
        y = 0
    else:
        continue
    records.append({"drug": dr, "dis": dis, "y": y, "y0": first[(dr, dis)]})
print("labelled pairs: approved", sum(r["y"] for r in records), "unapproved", sum(1 - r["y"] for r in records))

# as-of attention: walk through time and score each pair just before its first trial
by_year = collections.defaultdict(list)
for r in records:
    by_year[r["y0"]].append(r)
drugs_of = collections.defaultdict(set)
dis_of = collections.defaultdict(set)
idx = 0
for year in sorted(by_year):
    while idx < len(events) and events[idx][0] < year:
        _, dr, d = events[idx]
        drugs_of[d].add(dr)
        dis_of[dr].add(d)
        idx += 1
    for r in by_year[year]:
        prior = dis_of.get(r["drug"], set()) - {r["dis"]}
        target = drugs_of.get(r["dis"], set())
        cf = 0.0
        if target:
            for R in prior:
                inter = len(drugs_of[R] & target)
                if inter:
                    cf += inter / math.sqrt(len(drugs_of[R]) * len(target))
        r["pop"] = len(dis_of.get(r["drug"], set()))
        r["cf"] = cf
        r["tgt_n"] = len(target)
        scores = [support.get(r["dis"], {}).get(t, 0.0) for t in moa[r["drug"]]]
        r["gen"] = max(scores) if scores else 0.0


def risk_ratio(rows, flag):
    a = sum(1 for r in rows if flag(r) and r["y"] == 1)
    b = sum(1 for r in rows if flag(r) and r["y"] == 0)
    c = sum(1 for r in rows if not flag(r) and r["y"] == 1)
    d = sum(1 for r in rows if not flag(r) and r["y"] == 0)
    if min(a + b, c + d, a, c) == 0:
        return dict(sup_app=a, sup_total=a + b, nosup_app=c, nosup_total=c + d, rr=None)
    rr = (a / (a + b)) / (c / (c + d))
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return dict(sup_app=a, sup_total=a + b, nosup_app=c, nosup_total=c + d, rr=rr, lo=math.exp(math.log(rr) - 1.96 * se), hi=math.exp(math.log(rr) + 1.96 * se))


def strat(rows, label, out):
    if len(rows) < 30 or len({r["y"] for r in rows}) < 2:
        print(f"  {label}: too few ({len(rows)})")
        return
    y = np.array([r["y"] for r in rows])
    X = {k: np.array([r[k] for r in rows], dtype=float) for k in ("gen", "pop", "cf")}
    X["logpop"], X["logcf"] = np.log1p(X["pop"]), np.log1p(X["cf"])
    rr = risk_ratio(rows, lambda r: r["gen"] >= 0.5)
    aucs = {k: float(roc_auc_score(y, X[k])) for k in ("gen", "pop", "cf")}
    Z = np.column_stack([(X[k] - X[k].mean()) / (X[k].std() + 1e-9) for k in ("gen", "logpop", "logcf")])
    model = LogisticRegression(C=1e6, max_iter=2000).fit(Z, y)
    ors = dict(zip(("gen", "logpop", "logcf"), np.exp(model.coef_[0]).round(3).tolist()))
    # cluster bootstrap by disease
    dis = np.array([r["dis"] for r in rows])
    uniq = np.unique(dis)
    index = {d: np.where(dis == d)[0] for d in uniq}
    rng = np.random.default_rng(11)
    boots = []
    for _ in range(200):
        pick = np.concatenate([index[d] for d in rng.choice(uniq, len(uniq))])
        if len(set(y[pick])) < 2:
            continue
        boots.append(np.exp(LogisticRegression(C=1e6, max_iter=500).fit(Z[pick], y[pick]).coef_[0]))
    boots = np.array(boots)
    ci = {k: [round(float(np.percentile(boots[:, i], 2.5)), 3), round(float(np.percentile(boots[:, i], 97.5)), 3)] for i, k in enumerate(("gen", "logpop", "logcf"))}
    rr_txt = "n/a" if rr["rr"] is None else f"{rr['rr']:.2f} [{rr['lo']:.2f},{rr['hi']:.2f}]"
    print(f"  {label}: n={len(rows)} approved={int(y.sum())} | support(>=.5) {rr['sup_app']}/{rr['sup_total']} vs {rr['nosup_app']}/{rr['nosup_total']} RR={rr_txt} | AUROC gen={aucs['gen']:.3f} pop={aucs['pop']:.3f} cf={aucs['cf']:.3f} | OR/SD {ors} CI {ci}")
    out[label] = {"n": len(rows), "approved": int(y.sum()), "rr": rr, "auroc": aucs, "or_per_sd": ors, "or_ci": ci}


out = {}
print("\nSTRATA (all features as-of first trial except genetic support)")
strat(records, "all", out)
AREA_ONC = "cancer or benign tumor"
non_onc = [r for r in records if AREA_ONC not in areas.get(r["dis"], set())]
strat(non_onc, "non-oncology", out)
neuro = [r for r in records if areas.get(r["dis"], set()) & {"nervous system disorder", "psychiatric disorder"}]
strat(neuro, "neuro+psychiatric", out)
psy = [r for r in records if "psychiatric disorder" in areas.get(r["dis"], set())]
strat(psy, "psychiatric", out)
print("\nSENSITIVITY: drug's first registered trial in 2005 or later, so trial history covers its development")
newer = [r for r in records if drug_first.get(r["drug"], 0) >= 2005]
strat(newer, "new-drugs:all", out)
strat([r for r in newer if AREA_ONC not in areas.get(r["dis"], set())], "new-drugs:non-oncology", out)
strat([r for r in newer if areas.get(r["dis"], set()) & {"nervous system disorder", "psychiatric disorder"}], "new-drugs:neuro+psychiatric", out)
json.dump(out, open(OUT, "w", encoding="utf8"), indent=1, default=float)
