# Sprig: a shelter agent that knows when to ask TabPFN-4

Ask a question about a shelter's records. Sprig decides whether the answer is already in the table or has to be forecast, and hands forecasts to **TabPFN-4**.

**[Watch the 3-minute video](#video)** · **[Try the demo page](https://webuilddatabases.github.io/tabpfn-advent-sprig-agent/)** · Entry for the Prior Labs Advent of TabPFN, door 10 (Best Predictive Agent)

![Spot carries the question "Will Lanxton be adopted before Christmas?" from Start to Jev to TabPFN-4 to the answer](docs/walkthrough.gif)

**Why "Santa's Second List"?** Santa has a list of children waiting for presents. Sprig, an elf who helps shelter animals find homes, has a second list: the animals waiting for a family two weeks before Christmas. Some questions about that list are lookups and some are forecasts, and the same animal can need either depending on the date.

## The same dog, three different routes

Real routing decisions on Sonoma County's shelter data, which runs through 11 Dec 2026 (full traces in [`sample_output/demo6.json`](sample_output/demo6.json)):

| Question | Route | Who decided | Why |
|---|---|---|---|
| Will Lanxton be adopted before Christmas? | **Forecast** with TabPFN-4 | Jev, 93% sure | Christmas is after the data's last date and Lanxton is still waiting. |
| Was Lanxton adopted in November? | **Look it up** with SQL | Claude (Jev was only 37% sure) | November is past, so the answer is already in the records. No forecast, no credits spent. |
| Will Luna be adopted soon? | **Ask you first** | Claude (Jev 77% sure) | 201 animals are called Luna and 3 are still waiting. Sprig asks which one instead of guessing. |

## Headline results

- **Routing:** 90% right on 77 labelled questions (69 of 77), with Claude called on only 34 of them. Claude alone scored 91%, so the hybrid keeps the accuracy with less than half the Claude calls.
- **Forecasting:** on two years TabPFN-4 never saw (Dec 2024 to Nov 2026), it ranked animals by their chance of adoption within 14 days with an AUC of **0.761**, level with a tuned LightGBM (0.758).

## Run it

```
pip install -r requirements.txt          # Python 3.10+
python fetch_sonoma.py                   # saves Sonoma County's public table to data_sonoma.csv
export ANTHROPIC_API_KEY=... TABPFN_ACCESS_TOKEN=...      # see the key table below
python -m sprig data_sonoma.csv "Which dogs are most likely to go home before Christmas?"
python -m sprig data_sonoma.csv "How many animals were adopted in November 2026?"
python -m sprig data_sonoma.csv "Will Luna be adopted soon?"
```

| Key | What it is for | Needed? | Where to get it |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Claude writes the SQL, sets up each forecast and writes the answer | Yes | [console.anthropic.com](https://console.anthropic.com) |
| `TABPFN_ACCESS_TOKEN` | TabPFN-4 forecasts | Yes, unless you pass `--engine lgbm` | [Prior Labs](https://ux.priorlabs.ai) |
| `TYPESAFE_API_KEY` | Jev, the fast first-pass router | No. Without it, Claude routes every question (91% in our test). | [typesafe.ai](https://typesafe.ai) |

Options:

- `--engine lgbm` swaps TabPFN-4 for a free offline LightGBM stand-in, so you can test without TabPFN credits.
- `--max-train N` caps the training rows to bound TabPFN credits. A full Sonoma forecast costs about 27,000 credits and takes about 8 seconds.
- `--json` prints the full trace: the data check, Jev's confidence, Claude's reason, the SQL or forecast set-up, and the answer.
- Forecasts are cached in `.sprig_cache/`, so asking the same question of the same file again costs no TabPFN credits. Routing and the answer still call Jev and Claude.

The Sonoma feed updates daily, so animals in the examples (like Lanxton) will leave the shelter and the answers will change. Names in this README are as of 11 Dec 2026. The forecast Sprig made that day for every waiting animal is in [`sample_output/christmas2026_forecast.csv`](sample_output/christmas2026_forecast.csv).

## What happens to a question

1. **Data check (no model).** Sprig reads the file's last date, which it treats as "today", and the column list. It looks up every name and animal ID in the question and turns phrases like "Christmas" or "1 December" into dates before or after today.
2. **Route.** [Jev](https://typesafe.ai), a small, fast decision model from TypeSafe, picks one of four routes in about 0.2 s: *look it up*, *make a prediction*, *ask you first*, or *say what's missing*. It returns a probability for each. When Jev is under 80% sure, Claude reviews the question and decides, and gives a one-sentence reason.
3. **Act.**
   - *Look it up*: Claude writes one read-only DuckDB query. Sprig refuses anything that is not a SELECT, runs it and keeps the SQL.
   - *Make a prediction*: Claude sets up the forecast: the target, the horizon in days, which records to score, and which columns to leave out because they are filled in after the outcome. Sprig turns the history into weekly snapshots of the animals still waiting and asks TabPFN-4 for each animal's odds.
   - *Ask you first* / *say what's missing*: Sprig asks one specific question, or says what data would answer it.
4. **Answer.** Claude writes the reply from the results only, with the odds and the engine named.

![How Sprig handles a question](docs/predictive_agent_sketch.png)

### Checks before TabPFN-4 runs

- The forecast set-up lists every dropped column with a reason, and the trace shows it.
- Training rows can be capped with `--max-train`, and `sprig/forecast.py` has an `estimate()` helper that asks the TabPFN API for the credit cost before fitting.
- Categorical columns are limited to their 40 most common values, and missing dates are filled with the median so a blank can't stand in for the outcome.
- Sprig calls TabPFN-4 through the `tabpfn-client` Python SDK, not the TabPFN MCP server. The SDK gives access to TabPFN-4 and categorical feature handling.

## Full results

**Routing test** ([`routing/`](routing/)). 77 questions with a known right route: 61 on a year of Austin Animal Center records and 16 on two small invented toy-workshop tables. The set includes plain questions, implicit predictions with no future words ("Who needs a spotlight post the most?"), ambiguous ones, unanswerable ones, and "flip pairs" where the same wording needs a different route depending on the date.

| Router | Right |
|---|---|
| Keyword rule | 53% |
| Jev, question only | 70% |
| Jev with the data check | 86% |
| Claude with the data check | 91% |
| **Sprig: Jev first, Claude when Jev is under 80% sure** | **90%** (Claude called on 34 of 77) |

**Forecast test** ([`sonoma_backtest/`](sonoma_backtest/)). Sonoma County, will an animal be adopted within 14 days. Trained on 2014 to Nov 2024 and tested on Dec 2024 to Nov 2026: 17,061 animal-weeks, where an animal-week is one row per animal per week it was still waiting.

| Model | AUC | Brier skill |
|---|---|---|
| TabPFN-4 (default settings) | 0.761 | +6.6% |
| LightGBM | 0.758 | +8.6% |

AUC is the chance that a randomly picked adopted animal is ranked above one that wasn't (0.5 is a coin flip). Brier skill is how much better the probabilities are than always guessing the average adoption rate; higher is better. TabPFN-4 ranks slightly better, but LightGBM's probabilities are better calibrated: TabPFN-4 predicted 3,360 adoptions in the test period and 2,585 happened. So Sprig presents TabPFN-4's odds as a ranking.

**Leaks we found and removed.** Our first run scored an AUC of 0.81, which was too good. Sonoma fills in spay/neuter status, staff-given names and intake condition after an animal leaves, so those columns gave the answer away. Sprig now leaves them out. Missing birth dates still carry a small signal, but removing age entirely made the model worse (AUC 0.70, in [`sonoma_backtest/result_no_age.json`](sonoma_backtest/result_no_age.json)).

**First test on Austin** ([`austin_first_run/`](austin_first_run/)). Before Sonoma, we tried Austin Animal Center data with a 7-day horizon: TabPFN-4 AUC 0.721 against LightGBM 0.733.

## Scope

The forecast path handles stay-style tables: a start date, an end date that is blank while the stay is open, and an outcome. That covers shelters, hospital stays, support tickets and subscriptions. Lookups, clarifying questions and "what's missing" work on any CSV.

## Repo map

| Path | What it is |
|---|---|
| `sprig/` | The agent: `check.py` (data check), `route.py` (Jev and Claude), `lookup.py` (SQL), `forecast.py` (snapshots and TabPFN-4), `agent.py` (ties them together), `llm.py` (API clients) |
| `fetch_sonoma.py` | Downloads the Sonoma table |
| `routing/` | The 77-question routing test and its scores |
| `sonoma_backtest/` | The two-year forecast test |
| `austin_first_run/` | The first TabPFN-4 run, on Austin data |
| `sample_output/` | Saved routing traces and the 11 Dec 2026 Christmas forecast |
| `docs/` | The demo page (served by GitHub Pages), the video script, images |

## Video

Video link coming soon. The script and shot list are in [`docs/video-script.md`](docs/video-script.md).

## Data

- Sonoma County Animal Shelter Intake and Outcome, Sonoma County Open Data (dataset [924a-vesw](https://data.sonomacounty.ca.gov/Government/Animal-Shelter-Intake-and-Outcome/924a-vesw)).
- Austin Animal Center Intakes and Outcomes, City of Austin Open Data. `routing/shelter_2024.csv` is a 2024 extract.

MIT licensed. Fonts in `docs/` are Libre Caslon Text and Pinyon Script, both under the SIL Open Font License.
