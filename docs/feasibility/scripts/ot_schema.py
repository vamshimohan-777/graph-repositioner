import sys, duckdb
root = sys.argv[1]
con = duckdb.connect()
for d in ["clinical_report","clinical_indication","clinical_target","evidence_clinical_precedence","drug_molecule","drug_mechanism_of_action","disease","evidence_gene2phenotype"]:
    p = f"{root}/{d}/data.parquet"
    n = con.execute(f"select count(*) from read_parquet('{p}')").fetchone()[0]
    print(f"\n=== {d} rows={n}")
    for row in con.execute(f"describe select * from read_parquet('{p}')").fetchall():
        print(f"  {row[0]}: {str(row[1])[:150]}")
