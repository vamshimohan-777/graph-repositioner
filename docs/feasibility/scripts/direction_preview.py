"""Preview the candidate space: untried drug-NDD pairs with a directly targeted curated gene, by direction of effect.

Direction comes from Gene2Phenotype evidence in the Open Targets release, only for the same disease group or for the generic
neurodevelopmental disorder branch. Drug action comes from the mechanism table. This is a planning preview, not a recommendation list.

Usage: python -I -X utf8 direction_preview.py <ot_root> <assoc_dir> <out_json>
"""
import collections
import json
import sys

import duckdb

OT, ASSOC_DIR, OUT = sys.argv[1:4]
con = duckdb.connect()
for name in ["clinical_report", "drug_molecule", "drug_mechanism_of_action", "disease", "evidence_gene2phenotype"]:
    con.execute(f"create view {name} as select * from read_parquet('{OT}/{name}/data.parquet')")
con.execute(f"create view assoc as select * from read_parquet('{ASSOC_DIR}/*.parquet')")

ROOTS = {
    "ASD": "MONDO_0005258", "ADHD": "MONDO_0007743", "ID": "HP_0001249", "GDD": "HP_0001263",
    "Tourette": "MONDO_0007661", "FragileX": "MONDO_0010383", "Rett": "MONDO_0010726", "Angelman": "MONDO_0007113",
    "PhelanMcDermid": "MONDO_0011652", "PraderWilli": "MONDO_0008300", "Down": "MONDO_0008608", "TSC": "MONDO_0001734",
    "Dravet": "MONDO_0100135", "LGS": "MONDO_0016532", "CDKL5": "MONDO_0100039", "22q11": "MONDO_0018923", "Williams": "MONDO_0008678",
}
GENERIC = "MONDO_0700092"
desc = {r[0]: set(r[1] or []) for r in con.execute("select id, descendants from disease").fetchall()}
group_ids = {g: {root} | desc.get(root, set()) for g, root in ROOTS.items()}
generic_ids = {GENERIC} | desc.get(GENERIC, set())

parent, name_of = {}, {}
for did, pid, name, dtype, stage in con.execute("select id, parentId, name, drugType, maximumClinicalStage from drug_molecule").fetchall():
    parent[did] = pid or did
    name_of[did] = name
stage_of = {r[0]: r[1] for r in con.execute("select id, maximumClinicalStage from drug_molecule").fetchall()}
type_of = {r[0]: r[1] for r in con.execute("select id, drugType from drug_molecule").fetchall()}

NEG = {"INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR", "NEGATIVE MODULATOR", "INVERSE AGONIST", "ANTISENSE INHIBITOR", "RNAI INHIBITOR", "DEGRADER", "ALLOSTERIC ANTAGONIST", "DISRUPTING AGENT"}
POS = {"AGONIST", "PARTIAL AGONIST", "ACTIVATOR", "OPENER", "POSITIVE ALLOSTERIC MODULATOR", "POSITIVE MODULATOR", "STABILISER", "EXOGENOUS PROTEIN", "EXOGENOUS GENE", "RELEASING AGENT"}
target_drugs = collections.defaultdict(lambda: collections.defaultdict(set))  # target -> drug -> signs
for chembl_ids, targets, action in con.execute("select chemblIds, targets, actionType from drug_mechanism_of_action").fetchall():
    sign = -1 if action in NEG else (1 if action in POS else 0)
    for c in chembl_ids or []:
        for t in targets or []:
            target_drugs[t][parent.get(c, c)].add(sign)

symbols = {}
for line in open(sys.argv[2] + "/../assoc.jsonl", encoding="utf8"):
    r = json.loads(line)
    symbols[r["target"]["id"]] = r["target"]["approvedSymbol"]

CURATED = ("gene2phenotype", "genomics_england", "orphanet", "clingen", "eva", "uniprot_variants", "uniprot_literature", "gene_burden", "gwas_credible_sets")
src_sql = ",".join(f"'{x}'" for x in CURATED)
seeds = {}
for g, ids in group_ids.items():
    id_sql = ",".join(f"'{x}'" for x in ids)
    seeds[g] = {r[0]: r[1] for r in con.execute(f"select targetId, max(associationScore) from assoc where aggregationValue in ({src_sql}) and diseaseId in ({id_sql}) group by 1").fetchall() if r[1] >= 0.5}

dir_same = collections.defaultdict(lambda: collections.defaultdict(set))
dir_generic = collections.defaultdict(set)
for tid, did, dt in con.execute("select targetId, diseaseId, directionOnTarget from evidence_gene2phenotype where directionOnTarget is not null").fetchall():
    for g, ids in group_ids.items():
        if did in ids:
            dir_same[g][tid].add(dt)
    if did in generic_ids:
        dir_generic[tid].add(dt)

tested = collections.defaultdict(set)
for drugs, diseases in con.execute("select drugs, diseases from clinical_report where origin='CLINICAL_TRIAL'").fetchall():
    ds = {d["diseaseId"] for d in (diseases or []) if d["diseaseId"]}
    for g, ids in group_ids.items():
        if ds & ids:
            tested[g] |= {parent.get(x["drugId"], x["drugId"]) for x in (drugs or []) if x["drugId"]}

print(f"{'group':15}{'seeds':>6}{'drugT':>6}{'dirKnown':>9}{'candPairs':>10}{'concord':>9}{'DISCORD':>9}{'mixedDir':>9}{'unknown':>9}")
out = {}
examples = []
for g in ROOTS:
    drugs_seen = collections.defaultdict(lambda: {"conc": 0, "disc": 0, "mixed": 0, "unk": 0, "genes": set()})
    with_drug = [t for t in seeds[g] if t in target_drugs]
    known = 0
    for t in with_drug:
        d = dir_same[g].get(t) or dir_generic.get(t) or set()
        known += bool(d)
        for drug, signs in target_drugs[t].items():
            if drug in tested[g]:
                continue
            rec = drugs_seen[drug]
            rec["genes"].add(symbols.get(t, t))
            if len(d) != 1:
                rec["mixed" if len(d) > 1 else "unk"] += 1
                continue
            need = 1 if "LoF" in d else -1  # LoF implies restoring function; GoF implies reducing it
            effective = {s for s in signs if s}
            if not effective:
                rec["unk"] += 1
            elif effective == {need}:
                rec["conc"] += 1
            elif need in effective:
                rec["mixed"] += 1
            else:
                rec["disc"] += 1
    def klass(r):
        if r["disc"] and not r["conc"]:
            return "disc"
        if r["conc"] and not r["disc"]:
            return "conc"
        if r["conc"] and r["disc"] or r["mixed"]:
            return "mixed"
        return "unk"
    counts = collections.Counter(klass(r) for r in drugs_seen.values())
    out[g] = {"seeds": len(seeds[g]), "with_drug": len(with_drug), "dir_known": known, "cand": len(drugs_seen), **counts}
    print(f"{g:15}{len(seeds[g]):>6}{len(with_drug):>6}{known:>9}{len(drugs_seen):>10}{counts['conc']:>9}{counts['disc']:>9}{counts['mixed']:>9}{counts['unk']:>9}")
    if g in {"ASD", "Rett", "FragileX", "Dravet"}:
        rows = []
        for drug, r in drugs_seen.items():
            rows.append((klass(r), stage_of.get(drug) or "", name_of.get(drug) or drug, sorted(r["genes"])[:3]))
        rows.sort(key=lambda x: (x[0] != "disc", x[1] != "APPROVAL", x[2]))
        print("   discordant, approved examples:", [(n, gs) for k, s, n, gs in rows if k == "disc" and s == "APPROVAL"][:14])
        print("   concordant, approved examples:", [(n, gs) for k, s, n, gs in rows if k == "conc" and s == "APPROVAL"][:14])

print("\nASD seed genes that have drug targets, with direction evidence")
for t in sorted((t for t in seeds["ASD"] if t in target_drugs), key=lambda x: -seeds["ASD"][x]):
    d = dir_same["ASD"].get(t, set())
    gd = dir_generic.get(t, set())
    signs = collections.Counter(s for ss in target_drugs[t].values() for s in ss)
    print(f"  {symbols.get(t, t):10} score={seeds['ASD'][t]:.2f} asd_dir={sorted(d)} ndd_dir={sorted(gd)} drugs={len(target_drugs[t])} neg={signs[-1]} pos={signs[1]} other={signs[0]}")
total = collections.Counter()
for v in out.values():
    for k in ("cand", "conc", "disc", "mixed", "unk"):
        total[k] += v.get(k, 0)
print("\ntotals across groups (a drug can count once per group):", dict(total))
json.dump(out, open(OUT, "w", encoding="utf8"), indent=1)
