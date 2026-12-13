# Sonoma forecast test

Will an animal be adopted within 14 days? Weekly snapshots of the animals still waiting, trained on 2014 to Nov 2024, tested on Dec 2024 to Nov 2026 (17,061 animal-weeks), TabPFN-4 against LightGBM.

```
python ../fetch_sonoma.py && mv data_sonoma.csv sonoma.csv
python snap.py            # builds sonoma_snaps.parquet (free)
python backtest.py        # TabPFN-4 and LightGBM; needs TABPFN_ACCESS_TOKEN; quotes the cost first and stops above 80,000 credits
```

| File | What it is |
|---|---|
| `result.json` | The reported run: TabPFN-4 AUC 0.761, Brier skill +6.6%; LightGBM AUC 0.758, +8.6% |
| `backtest_no_age.py`, `result_no_age.json` | The same with animal age removed: TabPFN-4 AUC 0.697, so age stays in |

The snapshot date is fixed at 11 Dec 2026 in `snap.py`; change `END` to rerun on newer data. The live model here trains on 101,191 rows. The agent's own forecast (`sprig/forecast.py`) builds its snapshots slightly differently and trains on 102,017 rows on the same data.
