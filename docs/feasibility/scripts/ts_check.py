"""Inspect the association timeseries column. Usage: python -I -X utf8 ts_check.py <assoc_dir>"""
import sys
import duckdb
d = sys.argv[1]
c = duckdb.connect()
c.execute(f"create view a as select * from read_parquet('{d}/*.parquet')")
print([ (r[0], str(r[1])[:200]) for r in c.execute("describe a").fetchall()])
print("rows", c.execute("select count(*) from a").fetchone())
print("aggTypes", c.execute("select aggregationType, count(*) from a group by 1").fetchall())
print("sources", c.execute("select aggregationValue, count(*) c, count(*) filter (where len(timeseries)>0) with_ts from a where aggregationType='datasourceId' group by 1 order by c desc").fetchall())
print("\nCHD8 x ASD rows")
for r in c.execute("select aggregationValue, round(associationScore,3), evidenceCount, timeseries, currentNovelty from a where diseaseId='MONDO_0005258' and targetId='ENSG00000100888' and aggregationType='datasourceId'").fetchall():
    print(" ", r[0], r[1], r[2], str(r[3])[:420], r[4])
print("\nDRD2 x ASD rows")
for r in c.execute("select aggregationValue, round(associationScore,3), evidenceCount, timeseries, currentNovelty from a where diseaseId='MONDO_0005258' and targetId='ENSG00000149295' and aggregationType='datasourceId'").fetchall():
    print(" ", r[0], r[1], r[2], str(r[3])[:420], r[4])
print("\nyear span in timeseries by source")
print(c.execute("""select aggregationValue, min(u.year), max(u.year), count(*) from (select aggregationValue, unnest(timeseries) u from a where aggregationType='datasourceId' and len(timeseries)>0) group by 1 order by 4 desc""").fetchall())
