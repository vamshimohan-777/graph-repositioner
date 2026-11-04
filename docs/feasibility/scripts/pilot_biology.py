"""Pre-pilot, for planning only: as-of biology and network propagation.

A. Curated seed genes by year, reconstructed from the Open Targets association timeseries.
B. Trial-entry backtest: POP, trial-network CF, direct-target biology and propagation, with as-of seeds.
   The interaction network and the mechanism table come from the current release; they are not as-of.
C. Approval among repurposing-type pairs (the drug already had an earlier trial in another disease).

Usage: python -I -X utf8 pilot_biology.py <ot_root> <assoc_dir> <interaction_dir> <out_json>
"""
import collections
import json
import math
import random
import sys

import duckdb
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

OT, ASSOC_DIR, INTER_DIR, OUT = sys.argv[1:5]
con = duckdb.connect()
for name in ["clinical_report", "clinical_indication", "drug_molecule", "drug_mechanism_of_action", "disease"]:
    con.execute(f"create view {name} as select * from read_parquet('{OT}/{name}/data.parquet')")
con.execute(f"create view assoc as select * from read_parquet('{ASSOC_DIR}/*.parquet')")
con.execute(f"create view inter as select * from read_parquet('{INTER_DIR}/*.parquet')")

ROOTS = {
    "ASD": "MONDO_0005258", "ADHD": "MONDO_0007743", "ID": "HP_0001249", "GDD": "HP_0001263",
    "Tourette": "MONDO_0007661", "FragileX": "MONDO_0010383", "Rett": "MONDO_0010726", "Angelman": "MONDO_0007113",
    "PhelanMcDermid": "MONDO_0011652", "PraderWilli": "MONDO_0008300", "Down": "MONDO_0008608", "TSC": "MONDO_0001734",
    "Dravet": "MONDO_0100135", "LGS": "MONDO_0016532", "CDKL5": "MONDO_0100039", "22q11": "MONDO_0018923",
    "Williams": "MONDO_0008678",
}
desc = {r[0]: set(r[1] or []) for r in con.execute("select id, descendants from disease").fetchall()}
area_name = {r[0]: r[1] for r in con.execute("select id, name from disease").fetchall()}
areas = {r[0]: {area_name.get(a, a) for a in (r[1] or [])} for r in con.execute("select id, therapeuticAreas from disease").fetchall()}
group_ids = {g: {root} | desc.get(root, set()) for g, root in ROOTS.items()}
all_group_ids = set().union(*group_ids.values())

parent = {r[0]: (r[1] or r[0]) for r in con.execute("select id, parentId from drug_molecule").fetchall()}
moa = collections.defaultdict(set)
for chembl_ids, targets in con.execute("select chemblIds, targets from drug_mechanism_of_action").fetchall():
    for c in chembl_ids or []:
        for t in targets or []:
            moa[parent.get(c, c)].add(t)

first = {}
for drugs, diseases, start in con.execute(
    "select drugs, diseases, trialStartDate from clinical_report where origin='CLINICAL_TRIAL' and trialStudyType='INTERVENTIONAL' and type='INDICATION' and trialStartDate is not null"
).fetchall():
    ds = {d["diseaseId"] for d in (diseases or []) if d["diseaseId"]}
    for dr in {parent.get(x["drugId"], x["drugId"]) for x in (drugs or []) if x["drugId"]}:
        for d in ds:
            first[(dr, d)] = min(first.get((dr, d), 9999), start.year)

CURATED = ("gene2phenotype", "genomics_england", "orphanet", "clingen", "eva", "uniprot_variants", "uniprot_literature", "gene_burden", "gwas_credible_sets")
src_sql = ",".join(f"'{x}'" for x in CURATED)
id_sql = ",".join(f"'{x}'" for x in all_group_ids)
series = collections.defaultdict(list)  # group -> [(target, source, timeseries)]
for dis, tgt, src, ts in con.execute(f"select diseaseId, targetId, aggregationValue, timeseries from assoc where aggregationValue in ({src_sql}) and diseaseId in ({id_sql})").fetchall():
    for g, ids in group_ids.items():
        if dis in ids:
            series[g].append((tgt, ts))


def seeds_at(g, T, threshold=0.5):
    best = {}
    for tgt, ts in series.get(g, []):
        for e in ts or []:
            if e["year"] is not None and e["year"] <= T and (e["associationScore"] or 0) > best.get(tgt, 0):
                best[tgt] = e["associationScore"]
    return {t: s for t, s in best.items() if s >= threshold}


print("A. curated seeds (score >= 0.5) reconstructed by year")
YEARS = (2012, 2014, 2016, 2018, 2020, 2022, 2024, 2026)
print(f"{'group':16}" + "".join(f"{y:>7}" for y in YEARS))
seed_table = {}
for g in ROOTS:
    row = [len(seeds_at(g, y)) for y in YEARS]
    seed_table[g] = dict(zip(map(str, YEARS), row))
    print(f"{g:16}" + "".join(f"{v:>7}" for v in row))


def build_graph(sql):
    pairs = con.execute(sql).fetchall()
    genes = sorted({a for a, b in pairs} | {b for a, b in pairs})
    idx = {g: i for i, g in enumerate(genes)}
    rows = [idx[a] for a, b in pairs] + [idx[b] for a, b in pairs]
    cols = [idx[b] for a, b in pairs] + [idx[a] for a, b in pairs]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(genes), len(genes)))
    A.data[:] = 1.0
    degree = np.asarray(A.sum(axis=0)).ravel()
    W = A @ sp.diags(1.0 / np.maximum(degree, 1))
    return dict(idx=idx, W=W.tocsr(), degree=degree, n=len(genes), edges=A.nnz // 2)


G_CUR = build_graph(
    "select distinct least(targetA,targetB), greatest(targetA,targetB) from inter "
    "where targetA like 'ENSG%' and targetB like 'ENSG%' and targetA<>targetB and "
    "((sourceDatabase='intact' and scoring>=0.42) or sourceDatabase in ('reactome','signor'))"
)
G_STR = build_graph(
    "select distinct least(targetA,targetB), greatest(targetA,targetB) from inter "
    "where targetA like 'ENSG%' and targetB like 'ENSG%' and targetA<>targetB and sourceDatabase='string' and scoring>=0.7"
)
print(f"\ncurated graph genes={G_CUR['n']} edges={G_CUR['edges']}; STRING>=0.7 genes={G_STR['n']} edges={G_STR['edges']}")


def rwr(G, seed_vec, alpha=0.5, iters=40):
    p = seed_vec.copy()
    for _ in range(iters):
        p = (1 - alpha) * seed_vec + alpha * (G["W"] @ p)
    return p


for G in (G_CUR, G_STR):
    G["base"] = rwr(G, np.full(G["n"], 1.0 / G["n"]))


def propagate(G, seeds):
    v = np.zeros(G["n"])
    for t, s in seeds.items():
        i = G["idx"].get(t)
        if i is not None:
            v[i] = s
    if v.sum() == 0:
        return None
    v /= v.sum()
    p = rwr(G, v)
    return np.log((p + 1e-9) / (G["base"] + 1e-9))


def drug_score(G, hub, drug):
    if hub is None:
        return 0.0
    vals = [hub[G["idx"][t]] for t in moa.get(drug, []) if t in G["idx"]]
    return float(max(vals)) if vals else float(hub.min()) - 1.0


def metric(y, s):
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


print("\nB. entry backtest (as-of seeds). AUROC all drugs | AUROC within mechanism-annotated drugs | AP all")
names = ["POP", "CF", "DIRECT", "PROP_CUR", "PROP_STR"]
rows_out = []
rng = np.random.default_rng(3)
for T in (2016, 2018, 2020, 2022):
    train = collections.defaultdict(set)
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
        seeds = seeds_at(g, T)
        if len(positives) < 5 or len(pos_train) < 3:
            continue
        y = np.array([d in positives for d in universe], dtype=int)
        sim = {}
        for d, ds in train.items():
            if d not in ids and ds:
                inter_n = len(ds & pos_train)
                if inter_n:
                    sim[d] = inter_n / math.sqrt(len(ds) * len(pos_train))
        scores = {
            "POP": np.array([len(drug_dis[d]) for d in universe], dtype=float),
            "CF": np.array([sum(sim.get(x, 0.0) for x in drug_dis[d]) for d in universe]),
            "DIRECT": np.array([max([seeds.get(t, 0.0) for t in moa.get(d, [])] + [0.0]) for d in universe]),
        }
        hub_c, hub_s = propagate(G_CUR, seeds), propagate(G_STR, seeds)
        scores["PROP_CUR"] = np.array([drug_score(G_CUR, hub_c, d) for d in universe])
        scores["PROP_STR"] = np.array([drug_score(G_STR, hub_s, d) for d in universe])
        mask = np.array([d in moa for d in universe])
        rec = {"T": T, "group": g, "cand": len(universe), "pos": int(y.sum()), "seeds": len(seeds), "pos_moa": int(y[mask].sum())}
        jit = rng.random(len(universe)) * 1e-9
        for k, s in scores.items():
            a, ap = metric(y, s + jit)
            rec[f"{k}_auroc"], rec[f"{k}_ap"] = a, ap
            order = np.argsort(-(s + jit))[:100]
            rec[f"{k}_h100"] = int(y[order].sum())
            if y[mask].sum() >= 3 and (1 - y[mask]).sum() >= 3:
                rec[f"{k}_auroc_moa"] = float(roc_auc_score(y[mask], (s + jit)[mask]))
        rows_out.append(rec)

print(f"{'T':>5} {'group':11}{'cand':>6}{'pos':>4}{'posM':>5}{'seed':>5} | AUROC " + "".join(f"{n:>9}" for n in names) + " | within-MoA " + "".join(f"{n:>9}" for n in names[2:]) + " | hits@100 " + "/".join(names))
for r in rows_out:
    print(f"{r['T']:>5} {r['group']:11}{r['cand']:>6}{r['pos']:>4}{r['pos_moa']:>5}{r['seeds']:>5} |       " + "".join(f"{r[n + '_auroc']:>9.3f}" for n in names) + " |            " + "".join(f"{r.get(n + '_auroc_moa', float('nan')):>9.3f}" for n in names[2:]) + " | " + "/".join(str(r[n + "_h100"]) for n in names))
print("\nmacro averages")
for T in (2016, 2018, 2020, 2022):
    rs = [r for r in rows_out if r["T"] == T]
    if not rs:
        continue
    txt = []
    for n in names:
        moa_vals = [r[n + "_auroc_moa"] for r in rs if n + "_auroc_moa" in r]
        moa_txt = f"{sum(moa_vals) / len(moa_vals):.3f}" if moa_vals else "n/a"
        txt.append(f"{n}: AUROC {sum(r[n + '_auroc'] for r in rs) / len(rs):.3f} moaAUROC {moa_txt} AP {sum(r[n + '_ap'] for r in rs) / len(rs):.4f}")
    print(f"  T={T} groups={len(rs)} pos={sum(r['pos'] for r in rs)} :: " + " | ".join(txt))

# ------------------------------------------------------------------ C. approval among repurposing-type pairs
print("\nC. approval among repurposing-type pairs")
REG = {"FDA", "EMA Human Drugs", "EMA", "PMDA", "DailyMed", "Health Canada", "MHRA", "TGA", "MEDSAFE", "HPRA"}
source_of = {r[0]: r[1] for r in con.execute("select id, source from clinical_report").fetchall()}
pairs = collections.defaultdict(lambda: {"stages": set(), "reg": False})
for drug, dis, stage, reports in con.execute("select drugId, diseaseId, maxClinicalStage, clinicalReportIds from clinical_indication").fetchall():
    k = (parent.get(drug, drug), dis)
    pairs[k]["stages"].add(stage)
    if stage == "APPROVAL" and any(source_of.get(r) in REG for r in reports or []):
        pairs[k]["reg"] = True
LATE = {"PHASE_2", "PHASE_2_3", "PHASE_3", "PREAPPROVAL"}
support = collections.defaultdict(dict)
for dis, tgt, score in con.execute(f"select diseaseId, targetId, max(associationScore) from assoc where aggregationValue in ({src_sql}) group by 1,2").fetchall():
    support[dis][tgt] = score
records = []
for (dr, dis), v in pairs.items():
    if dr not in moa or (dr, dis) not in first:
        continue
    if v["reg"]:
        y = 1
    elif v["stages"] & LATE and "APPROVAL" not in v["stages"]:
        y = 0
    else:
        continue
    records.append({"drug": dr, "dis": dis, "y": y, "y0": first[(dr, dis)]})
events = sorted((y, dr, d) for (dr, d), y in first.items())
by_year = collections.defaultdict(list)
for r in records:
    by_year[r["y0"]].append(r)
drugs_of, dis_of = collections.defaultdict(set), collections.defaultdict(set)
i = 0
for year in sorted(by_year):
    while i < len(events) and events[i][0] < year:
        _, dr, d = events[i]
        drugs_of[d].add(dr)
        dis_of[dr].add(d)
        i += 1
    for r in by_year[year]:
        prior = dis_of.get(r["drug"], set()) - {r["dis"]}
        tset = drugs_of.get(r["dis"], set())
        r["pop"] = len(prior)
        r["cf"] = sum(len(drugs_of[R] & tset) / math.sqrt(len(drugs_of[R]) * len(tset)) for R in prior if drugs_of[R] & tset) if tset else 0.0
        r["gen"] = max([support.get(r["dis"], {}).get(t, 0.0) for t in moa[r["drug"]]] + [0.0])


def rr(rows):
    a = sum(1 for r in rows if r["gen"] >= 0.5 and r["y"])
    b = sum(1 for r in rows if r["gen"] >= 0.5 and not r["y"])
    c = sum(1 for r in rows if r["gen"] < 0.5 and r["y"])
    d = sum(1 for r in rows if r["gen"] < 0.5 and not r["y"])
    if min(a, c, a + b, c + d) == 0:
        return None
    val = (a / (a + b)) / (c / (c + d))
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return dict(sup=f"{a}/{a + b}", nosup=f"{c}/{c + d}", rr=round(val, 2), lo=round(math.exp(math.log(val) - 1.96 * se), 2), hi=round(math.exp(math.log(val) + 1.96 * se), 2))


ONC = "cancer or benign tumor"
NEURO = {"nervous system disorder", "psychiatric disorder"}
success = {}


def report(label, rows):
    if len(rows) < 30 or len({r["y"] for r in rows}) < 2:
        print(f"  {label}: too few ({len(rows)})")
        return
    y = np.array([r["y"] for r in rows])
    aucs = {k: round(float(roc_auc_score(y, np.array([r[k] for r in rows], dtype=float))), 3) for k in ("gen", "pop", "cf")}
    rat = rr(rows)
    print(f"  {label}: n={len(rows)} approved={int(y.sum())} RR(support>=.5)={rat} AUROC={aucs}")
    success[label] = {"n": len(rows), "approved": int(y.sum()), "rr": rat, "auroc": aucs}


repurp = [r for r in records if r["pop"] >= 1]
report("first-indication-type (pop=0)", [r for r in records if r["pop"] == 0])
report("repurposing-type all", repurp)
report("repurposing-type non-oncology", [r for r in repurp if ONC not in areas.get(r["dis"], set())])
neuro_rows = [r for r in repurp if areas.get(r["dis"], set()) & NEURO]
report("repurposing-type neuro+psychiatric", neuro_rows)
report("repurposing-type psychiatric", [r for r in repurp if "psychiatric disorder" in areas.get(r["dis"], set())])

# Calendar-adjusted cohort: raw POP and CF rise with calendar time while recent pairs have had less time to be approved,
# so compare only pairs first trialled 2005-2015 and rank POP and CF within each start year.
from scipy.stats import rankdata


def cohort(rows, label):
    rows = [r for r in rows if 2005 <= r["y0"] <= 2015]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["y0"]].append(r)
    for xs in by.values():
        for key in ("pop", "cf"):
            pct = rankdata([x[key] for x in xs]) / len(xs)
            for x, p in zip(xs, pct):
                x[key + "_pct"] = float(p)
    if len(rows) < 30 or len({r["y"] for r in rows}) < 2:
        print(f"  {label}: too few ({len(rows)})")
        return
    y = np.array([r["y"] for r in rows])
    aucs = {k: round(float(roc_auc_score(y, np.array([r[k] for r in rows], dtype=float))), 3) for k in ("gen", "pop_pct", "cf_pct")}
    rat = rr(rows)
    print(f"  {label}: n={len(rows)} approved={int(y.sum())} RR(support>=.5)={rat} AUROC={aucs}")
    success[label] = {"n": len(rows), "approved": int(y.sum()), "rr": rat, "auroc": aucs}


print("  calendar-adjusted, first trial 2005-2015, POP and CF ranked within start year:")
cohort(repurp, "cohort all")
cohort([r for r in repurp if ONC not in areas.get(r["dis"], set())], "cohort non-oncology")
cohort([r for r in repurp if areas.get(r["dis"], set()) & NEURO], "cohort neuro+psychiatric")

# propagation for the neuro+psychiatric repurposing-type pairs; seeds are from the current release (not as-of)
dis_need = {r["dis"] for r in neuro_rows}
hubs, runs = {}, 0
for d in dis_need:
    seeds = {t: s for t, s in support.get(d, {}).items() if s >= 0.5}
    if seeds:
        hubs[d] = propagate(G_CUR, seeds)
        runs += 1
print(f"  propagation runs on neuro+psychiatric diseases with seeds: {runs} of {len(dis_need)}")
with_seed = [r for r in neuro_rows if hubs.get(r["dis"]) is not None and any(t in G_CUR["idx"] for t in moa[r["drug"]])]
if len(with_seed) >= 30 and len({r["y"] for r in with_seed}) == 2:
    y = np.array([r["y"] for r in with_seed])
    prop = np.array([drug_score(G_CUR, hubs[r["dis"]], r["drug"]) for r in with_seed])
    gen = np.array([r["gen"] for r in with_seed])
    # within-disease AUROC controls for between-disease differences in approval base rate
    by_d = collections.defaultdict(list)
    for r, p in zip(with_seed, prop):
        by_d[r["dis"]].append((r["y"], p, r["gen"]))
    per_prop, per_gen, w = [], [], []
    for d, xs in by_d.items():
        ys = [x[0] for x in xs]
        if 0 < sum(ys) < len(ys):
            per_prop.append(roc_auc_score(ys, [x[1] for x in xs]))
            per_gen.append(roc_auc_score(ys, [x[2] for x in xs]))
            w.append(len(xs))
    print(f"  diseases with seeds: pairs={len(with_seed)} approved={int(y.sum())} pooled AUROC direct={roc_auc_score(y, gen):.3f} propagated={roc_auc_score(y, prop):.3f}; within-disease mean AUROC over {len(per_prop)} diseases direct={np.mean(per_gen):.3f} propagated={np.mean(per_prop):.3f}")
    success["prop_neuro"] = {"pairs": len(with_seed), "approved": int(y.sum()), "pooled_direct": float(roc_auc_score(y, gen)), "pooled_prop": float(roc_auc_score(y, prop)), "within_n": len(per_prop), "within_direct": float(np.mean(per_gen)), "within_prop": float(np.mean(per_prop))}

    # Does propagation extend coverage? Look only at pairs with no direct genetic support.
    def coverage_test(G, label):
        hub_by_d = {}
        for d in {r["dis"] for r in with_seed}:
            hub_by_d[d] = propagate(G, {t: s for t, s in support.get(d, {}).items() if s >= 0.5})
        rows = [(r["y"], drug_score(G, hub_by_d[r["dis"]], r["drug"]), r["dis"]) for r in with_seed if r["gen"] < 0.5 and hub_by_d.get(r["dis"]) is not None]
        ys = np.array([x[0] for x in rows])
        ps = np.array([x[1] for x in rows])
        cut = np.percentile(ps, 90)
        top, rest = ys[ps >= cut], ys[ps < cut]
        a, b, c, d = int(top.sum()), int(len(top) - top.sum()), int(rest.sum()), int(len(rest) - rest.sum())
        ratio = (a / (a + b)) / (c / (c + d))
        se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)) if a and c else float("nan")
        within = collections.defaultdict(list)
        for yy, pp, dd in rows:
            within[dd].append((yy, pp))
        wa = [roc_auc_score([q[0] for q in v], [q[1] for q in v]) for v in within.values() if 0 < sum(q[0] for q in v) < len(v)]
        print(f"  no-direct-support pairs, {label}: n={len(rows)} approved={int(ys.sum())} top-decile {a}/{a + b} vs rest {c}/{c + d} RR={ratio:.2f} [{math.exp(math.log(ratio) - 1.96 * se):.2f},{math.exp(math.log(ratio) + 1.96 * se):.2f}] pooled AUROC={roc_auc_score(ys, ps):.3f} within-disease AUROC={np.mean(wa):.3f} over {len(wa)} diseases")
        success[f"coverage_{label}"] = {"n": len(rows), "approved": int(ys.sum()), "top": f"{a}/{a + b}", "rest": f"{c}/{c + d}", "rr": ratio, "lo": math.exp(math.log(ratio) - 1.96 * se), "hi": math.exp(math.log(ratio) + 1.96 * se), "pooled_auroc": float(roc_auc_score(ys, ps)), "within_auroc": float(np.mean(wa)), "within_n": len(wa)}

    coverage_test(G_CUR, "curated")
    coverage_test(G_STR, "string")

json.dump({"seeds": seed_table, "entry": rows_out, "success": success}, open(OUT, "w", encoding="utf8"), indent=1, default=float)
