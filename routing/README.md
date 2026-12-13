# Routing test

77 questions with a known right route (lookup, predict, clarify or missing): 61 on `shelter_2024.csv` (Austin Animal Center, 2024, treated as if today were 18 Dec 2024) and 16 on two small invented toy-workshop tables (`toys_sales.csv`, `toys_stock.csv`).

| File | What it is |
|---|---|
| `questions.py` | Writes `questions.json`, the labelled questions, each tagged plain, implicit, ambiguous, failure or flip |
| `router.py` | The data check plus four routers: keyword rule, Jev, Claude, Jev with Claude fallback |
| `evalr.py` | Runs every router on every question and writes `results.json` |
| `jev2.py` | Re-runs Jev with the final prompt over `results2.json` and writes `results3.json`, the final results |
| `scores.json` | Accuracy per router and per question tag, from `results3.json` |

Run from this folder with `ANTHROPIC_API_KEY` and `TYPESAFE_API_KEY` set:

```
python questions.py && python evalr.py && python jev2.py
```

Result: Jev with Claude fallback gets 69 of 77 right (90%) and calls Claude on 34. Claude alone with the data check gets 91%.
