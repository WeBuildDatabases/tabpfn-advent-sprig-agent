# First TabPFN-4 run (Austin)

Our first test, before Sonoma: Austin Animal Center intakes and outcomes (City of Austin Open Data), paired into stays, weekly snapshots, adopted within 7 days.

```
python build.py DATA_DIR     # expects austin_intakes_2026-12-13.csv and austin_outcomes_2026-12-13.csv in DATA_DIR
python fit.py                # free LightGBM check
python tabrun.py             # TabPFN-4, needs TABPFN_ACCESS_TOKEN
```

Result (`tabpfn_result.json`): TabPFN-4 AUC 0.721, LightGBM 0.733, on 3,651 test rows.
