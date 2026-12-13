# Three-minute video: script and shot list

**0:00–0:20 Cold open (page cover, Spot on the trail).**
"Ask a chatbot whether a shelter dog will be home for Christmas and it will make something up. Sprig checks the records first, and when the answer hasn't happened yet, it asks TabPFN-4."

**0:20–0:50 The problem (page, six question cards).**
"Some questions are lookups and some are forecasts. The same animal can need either, depending on the date. Watch."
Tap "Will Lanxton be adopted before Christmas?" Spot hops from Start to Jev to TabPFN-4 to Answer. Pause on the request card: 14 days, 101,191 past animal-weeks, leaky columns left out.

**0:50–1:10 Same dog, past date.**
Tap "Was Lanxton adopted in November?" Jev is 37% sure, so Spot goes to Claude, and the TabPFN-4 stop greys out. "The answer is already in the records, so no forecast and no credits spent."

**1:10–1:30 Ask first.**
Tap "Will Luna be adopted soon?" "There are 201 Lunas. Sprig asks which one instead of guessing."

**1:30–2:10 It's real (terminal).**
Run `python -m sprig data/sonoma_2026-12-13.csv "Which dogs are most likely to go home before Christmas?"`. Show the trace lines: data check, Jev 88%, the forecast set-up and the dropped columns, TabPFN-4 trained on 102,017 rows in 8 s, then the answer.
Then run the November lookup and show the SQL.

**2:10–2:40 Honest results (page, results tab).**
TabPFN-4 0.761 AUC against LightGBM 0.758 on two unseen years. It runs high, so the odds are shown as a ranking. "Our first run scored 0.81. Too good: Sonoma fills in spay/neuter status after adoption. Sprig now leaves those columns out."

**2:40–3:00 Close.**
"On 26 December we'll check Sprig's Christmas list against what actually happened." Spot wags. Show the repo link.

Record: page at 1280×800, terminal at 110 columns with a large font. Run each terminal question once beforehand so the cache makes the take smooth (tell viewers the first run took 8 s).

Note on the two row counts: the page's request card shows 101,191 (from the backtest script in `sonoma_backtest/`), while the agent's terminal trace shows 102,017 (the agent builds its weekly snapshots slightly differently). Either say "about 100,000" in both shots or explain the difference in one line. Hide API keys before recording the terminal.
