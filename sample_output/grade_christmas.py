"""Grade the 11 Dec 2026 Christmas forecast against Sonoma County's later records. Free: no TabPFN credits.

    python fetch_sonoma.py                       # downloads today's table to data_sonoma.csv
    python sample_output/grade_christmas.py data_sonoma.csv
"""
import sys
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
old = pd.read_csv(here.parent / "data" / "sonoma_2026-12-13.csv", low_memory=False)
new = pd.read_csv(sys.argv[1], low_memory=False)
forecast = pd.read_csv(here / "christmas2026_forecast.csv")

waiting = old[old.outcome_date.isna()][["id", "impound_number", "kennel_number"]]
later = new[["id", "impound_number", "outcome_date", "outcome_type"]]
g = forecast.merge(waiting, on="id").merge(later, on=["id", "impound_number"], how="left")
g = g[~g.kennel_number.isin(["FREEZER", "COOLER"])].drop(columns=["impound_number", "kennel_number"])  # died before the forecast
g["outcome_date"] = pd.to_datetime(g.outcome_date).dt.strftime("%Y-%m-%d")
late = g.outcome_date > "2026-12-25"
g.loc[late, ["outcome_date", "outcome_type"]] = None
g["adopted"] = (g.outcome_type == "ADOPTION").astype(int)
g = g.sort_values(["p_tabpfn", "id"], ascending=[False, True]).reset_index(drop=True)
g.to_csv(here / "christmas2026_graded.csv", index=False)

def auc(p):
    r, a = p.rank(), g.adopted.sum()
    return (r[g.adopted == 1].sum() - a * (a + 1) / 2) / (a * (len(g) - a))

print(f"{len(g)} animals in care. TabPFN-4 expected {g.p_tabpfn.sum():.1f} adoptions. {g.adopted.sum()} happened.")
print(f"AUC: TabPFN-4 {auc(g.p_tabpfn):.3f}, LightGBM {auc(g.p_lgbm):.3f}")
g["quarter"] = pd.qcut(range(len(g)), 4, labels=["highest odds", "second", "third", "lowest odds"])
print(g.groupby("quarter", observed=True).agg(animals=("id", "size"), expected=("p_tabpfn", "sum"), adopted=("adopted", "sum")).round(1).to_string())
h = len(g) - len(g) // 2
print(f"top half {g.adopted[:h].sum()} of {h}, bottom half {g.adopted[h:].sum()} of {len(g) - h}")
