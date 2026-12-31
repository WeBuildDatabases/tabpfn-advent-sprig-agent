# Video narration

The video is a filmed tour of the demo page. The page replays real recorded calls. The voice is AI-generated.

## 0:00 Opening

Will this shelter dog have a home by Christmas? Ask a chatbot and it may just make something up.

This is Sprig. He checks the shelter's records first. If the answer hasn't happened yet he asks TabPFN-4.

We asked him two weeks before Christmas. Now Christmas is over. Let's see how he did.


## 0:21 The forecast question

This is a real shelter in Sonoma County. Its records stop on December 11 with 165 animals in care.

Meet Lanxton. A husky mix puppy. Will Lanxton be adopted before Christmas?

Spot the Dalmatian carries the question. This is a replay of real calls.

First stop is Jev. It's a small model that picks the route. It is 93 percent sure this needs a forecast.

So Spot runs to TabPFN-4. It learns from about 100,000 weekly snapshots of past animals.

Six and a half seconds later we have an answer. Lanxton has a 49 percent chance. That beats nearly nine in ten animals there.


## 1:07 The lookup and the vague question

Same dog. New date. Was Lanxton adopted in November?

Now Jev is only 37 percent sure. So Claude steps in.

November is already in the records. The answer is no. Sprig skips the forecast and saves the credits.

One more. Will Luna be adopted soon?

The records hold 201 animals called Luna. Sprig doesn't guess. He asks which one.


## 1:33 Four routes

So Sprig has four moves. Look it up. Predict it. Ask first. Or say what's missing.

We tested that choice on 77 questions. He got 90 percent right.


## 1:45 Is the forecast any good?

Are the forecasts any good? We tested TabPFN-4 on two years it had never seen.

Our first score was too good. The shelter fills in some columns after an animal leaves. They gave the answer away.

We threw those columns out. The honest score is 0.76. That is level with LightGBM.


## 2:06 Christmas, graded

Then came the real exam. Every dot is one of those 165 animals. Further right means better odds.

Now watch the days go by. Each gold dot is an adoption.

TabPFN-4 expected about 35 adoptions. There were 30.

The top half of the list had 23. The bottom half had seven. The lowest quarter had none.

But it was too hopeful at the very top. Its three favorite dogs were all still waiting.

So was Lanxton.


## 2:42 Close

That is why Sprig gives odds and not promises. It's also why someone has to keep checking the second list.

The code and every forecast are in the repo. Bring your own table and give Spot something to fetch.

Note on row counts: the page's forecast learned from 101,191 rows (the script in `sonoma_backtest/`). The agent's own trace shows 102,017 because it builds its weekly snapshots slightly differently. The video says "about 100,000".
