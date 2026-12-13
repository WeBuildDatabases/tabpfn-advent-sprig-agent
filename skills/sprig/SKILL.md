---
name: sprig
description: Answer a question about a CSV of stays (intake/outcome, tickets, subscriptions) by checking the records first and calling TabPFN-4 only when the answer is a forecast. Use when someone asks "will…", "how likely…", "which … will…", or any question about a table where the answer may not have happened yet.
---

# Sprig: lookup or TabPFN-4 forecast

Sprig decides whether a question about a table is a lookup, a forecast, ambiguous, or unanswerable, and runs the right thing.

## Run

From the repository root, with `ANTHROPIC_API_KEY` and `TABPFN_ACCESS_TOKEN` set (`TYPESAFE_API_KEY` is optional):

```
python -m sprig <file.csv> "<question>" --json
```

- Add `--engine lgbm` to test without spending TabPFN credits.
- `--budget N` stops before any TabPFN-4 run whose free quote is over N credits (default 60,000). Tell the person the quote and ask before raising it.
- `--max-train N` uses only the most recent N training rows, which makes the run cheaper.

## Read the trace

The `--json` output has:
- `route.explanation`: why Sprig chose the route, from the data check and Jev's or Claude's decision. Quote it.
- `result.sql` for lookups. Show it.
- For forecasts, `result.fit_check` (task type, rows, features, warnings), `result.credit_quote`, `result.rows[].p` (TabPFN-4 odds), `result.rows[].p_check_model` (second opinion), `result.rows[].why` (features that moved the odds, from the check model), and `result.count_interval` (expected count with a 90% range for group questions).
- `answer`: the plain-language reply.

TabPFN-4's odds ran about 30% high in our Sonoma backtest, so present them as a ranking.
