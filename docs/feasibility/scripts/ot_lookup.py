"""Inspect Open Targets clinical tables and resolve NDD names to disease IDs. Usage: python -I ot_lookup.py <ot_root>"""
import sys

import duckdb

root = sys.argv[1]
con = duckdb.connect()
con.execute(f"create view rep as select * from read_parquet('{root}/clinical_report/data.parquet')")
con.execute(f"create view ind as select * from read_parquet('{root}/clinical_indication/data.parquet')")
con.execute(f"create view dis as select * from read_parquet('{root}/disease/data.parquet')")
con.execute(f"create view prec as select * from read_parquet('{root}/evidence_clinical_precedence/data.parquet')")
con.execute(f"create view moa as select * from read_parquet('{root}/drug_mechanism_of_action/data.parquet')")


def show(title, sql, limit=40):
    print(f"\n--- {title}")
    for row in con.execute(sql).fetchall()[:limit]:
        print("  ", row)


for col in ["type", "source", "origin", "provider", "clinicalStage", "trialPhase", "trialStudyType", "trialPrimaryPurpose", "trialOverallStatus"]:
    show(f"clinical_report.{col}", f"select {col}, count(*) c from rep group by 1 order by c desc", 20)
show("clinical_report sample ids", "select id, type, source, url, year, trialStartDate from rep where source ilike '%clinicaltrials%' or id ilike 'NCT%' limit 5")
show("clinical_report non-trial sample", "select id, type, source, url, year from rep where not (id ilike 'NCT%') limit 8")
show("stop reason categories", "select c, count(*) n from (select unnest(trialStopReasonCategories) c from rep) group by 1 order by n desc", 25)
show("qualityControls", "select c, count(*) n from (select unnest(qualityControls) c from rep) group by 1 order by n desc", 15)
show("clinical_indication.maxClinicalStage", "select maxClinicalStage, count(*) c from ind group by 1 order by c desc")
show("clinical_report year range for trials", "select min(year), max(year), count(*) filter (where year is null), count(*) filter (where trialStartDate is null) from rep where id ilike 'NCT%'")
show("precedence by stage: score", "select clinicalStage, count(*), round(min(score),3), round(max(score),3), round(avg(score),3) from prec group by 1 order by 2 desc")
show("precedence direction fields", "select directionOnTarget, directionOnTrait, count(*) from prec group by 1,2 order by 3 desc", 10)
show("moa action types", "select actionType, count(*) c from moa group by 1 order by c desc", 30)

NAMES = ["autism spectrum disorder", "autism", "attention deficit hyperactivity disorder", "intellectual disability", "neurodevelopmental disorder",
         "global developmental delay", "Tourette syndrome", "tic disorder", "fragile X syndrome", "Rett syndrome", "Angelman syndrome", "Phelan-McDermid syndrome",
         "Prader-Willi syndrome", "Down syndrome", "tuberous sclerosis", "Dravet syndrome", "Lennox-Gastaut syndrome", "CDKL5 deficiency disorder",
         "22q11.2 deletion syndrome", "DiGeorge syndrome", "Williams syndrome", "developmental coordination disorder", "dyslexia", "specific learning disability",
         "language disorder", "developmental language disorder", "speech sound disorder", "fetal alcohol spectrum disorder", "cerebral palsy", "stuttering"]
print("\n--- disease ID lookup")
for name in NAMES:
    rows = con.execute(
        "select id, name, len(descendants), len(children) from dis where lower(name)=lower(?) "
        "or list_contains(list_transform(exactSynonyms, lambda x: lower(x)), lower(?)) order by (lower(name)=lower(?)) desc limit 3",
        [name, name, name],
    ).fetchall()
    print(f"  {name!r}: {rows}")
