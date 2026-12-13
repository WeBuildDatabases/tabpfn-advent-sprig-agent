"""Day-0: pair intakes with outcomes into stays, then weekly snapshots with 7-day adoption labels."""
import sys, duckdb, pandas as pd
D = sys.argv[1]  # data dir
con = duckdb.connect()
con.execute(f"""
create table i as select "Animal ID" id, try_strptime("DateTime", '%m/%d/%Y %I:%M:%S %p') t,
  "Intake Type" itype, "Intake Condition" icond, "Animal Type" atype, "Sex upon Intake" sex, "Age upon Intake" age, Breed breed, Color color, Name name
  from read_csv_auto('{D}/austin_intakes_2026-12-13.csv', all_varchar=true);
create table o as select "Animal ID" id, try_strptime(substr("DateTime",1,19), ['%m/%d/%Y %I:%M:%S %p','%Y-%m-%dT%H:%M:%S']) t,
  "Outcome Type" otype from read_csv_auto('{D}/austin_outcomes_2026-12-13.csv', all_varchar=true);
""")
print(con.execute("select count(*), count(t), min(t), max(t) from i").fetchall(), con.execute("select count(*), count(t), min(t), max(t) from o").fetchall())
# stays: each intake gets the first outcome after it and before the animal's next intake
con.execute("""
create table s as
with ii as (select *, lead(t) over (partition by id order by t) next_in, row_number() over (partition by id order by t) stay_n from i where t is not null)
select ii.*, (select min(o.t) from o where o.id=ii.id and o.t>=ii.t and (ii.next_in is null or o.t<ii.next_in)) out_t
from ii""")
con.execute("create table s2 as select s.*, (select any_value(otype) from o where o.id=s.id and o.t=s.out_t) otype from s")
print(con.execute("select count(*), count(out_t), avg(datediff('day',t,out_t)) from s2").fetchall())
END = con.execute("select max(t) from i").fetchall()[0][0]
# weekly snapshots, Wednesday noon, from 2016 to END-7d
snaps = pd.date_range('2016-01-06 12:00', END - pd.Timedelta(days=8), freq='7D')
con.register('snaps', pd.DataFrame({'d': snaps}))
df = con.execute("""
select snaps.d, s2.id, s2.stay_n, s2.itype, s2.icond, s2.atype, s2.sex, s2.age, s2.breed, s2.color, (s2.name is not null and s2.name<>'') has_name,
  datediff('hour', s2.t, snaps.d)/24.0 days_in_care, month(snaps.d) mon,
  case when s2.out_t is not null and s2.out_t <= snaps.d + interval 7 day and s2.otype in ('Adoption','Rto-Adopt') then 1 else 0 end y,
  case when s2.out_t is not null and s2.out_t <= snaps.d + interval 7 day then s2.otype else null end out7
from snaps join s2 on s2.t <= snaps.d and (s2.out_t is null or s2.out_t > snaps.d)
where datediff('day', s2.t, snaps.d) <= 365
""").df()
df.to_parquet('snapshots.parquet')
print(len(df), df.y.mean(), df.d.min(), df.d.max())
print(df.out7.value_counts(dropna=False).head(8))
