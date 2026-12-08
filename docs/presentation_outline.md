# Presentation outline (5 minute talk)

Seven slides, about 3 minutes 20 seconds, then about 90 seconds of live Time Machine demo (the end of `demo_script.md`).
Keep each slide to a title, one picture or table, and at most three short lines.
Every number below comes from the saved results in `data/processed/` (`validation.json`, `forecast_eval.json`,
`eda_summary.json`, `replay_index.json`). If the pipeline is rerun, check them again.

The story in one line: **LogPulse is a working end to end system with honest evaluation.** It cuts alert noise
well, explains incidents with evidence, and never claims more than it can prove. Predicting failures before any
error appears is hard on this data; we show exactly how far we got and where it stops.

## Slide 1: On call engineers drown in alerts (0:00 to 0:30)

On the slide:
- BGL supercomputer log: 4,747,963 lines, 7 months, 348,460 alert lines.
- One screenshot of raw log lines, too small to read on purpose.

Speaker notes:
- This is one machine's log for seven months. Nobody reads it.
- Most alerting fires when something is already broken, and much of it is noise, so people stop trusting it.
- We wanted three things: less noise, an explanation with evidence, and a clear next step.

## Slide 2: What LogPulse does (0:30 to 1:10)

On the slide:
- The architecture diagram from the README, with each agent tagged: statistics, rules, ML or LLM.

Speaker notes:
- Reader, Doctor and Skeptic turn lines into a short list of checked anomalies: regex, Drain3, an embedding
  model, a robust z score, an Isolation Forest and four rules.
- Detective, Forecaster and Recommender explain, warn and suggest: statistics, a graph, one supervised model and
  a hand written playbook.
- The Advisor is the only LLM, and it is optional. LangGraph runs all seven agents in order, in about 85 seconds
  once Day 1 has run.

## Slide 3: Detection works (1:10 to 1:40)

On the slide (TEST range: the last 20% of the time, 43 days, never used to tune the forecast):

| | Doctor alone | After the Skeptic | Skeptic, confirmed only |
|---|---|---|---|
| Incidents caught | 94% | 87% | 75% |
| Flags that were real | 61% | 66% | 73% |
| False alarms a day | 1.49 | 1.05 | 0.65 |

- 4.7 million lines become 680 confirmed anomalies: one for every 6,982 lines.

Speaker notes:
- The Doctor catches almost every incident. The Skeptic trades a little recall for fewer false alarms: confirmed
  only cuts false alarms by 56%.
- Over all seven months the Doctor alone catches 95% of incidents with 67% of its flags real. We show the TEST
  range numbers, but be precise if asked: the Day 1 settings were picked while looking at the whole log, so even
  these are not a fully blind test. The forecast numbers on slide 5 are.
- One honest caveat, on the slide in small print: every BGL alert line is FATAL or FAILURE, so detecting an
  incident while it happens partly measures the labels. That is why the next question matters.

## Slide 4: Every claim has evidence (1:40 to 2:15)

On the slide:
- An Advisor answer with its citations, and next to it the same check rejecting an answer that mentions INC-9999.
- "If an ID is not in the evidence, the answer is thrown away."

Speaker notes:
- The code picks the evidence first; the LLM only puts it into words. Every incident, anomaly, forecast and action
  has an ID you can open in the dashboard.
- We found this the hard way: a small local model copied an example ID from its own instructions. Now any answer
  that mentions an ID it was not given, or cites nothing, is replaced by a plain rules answer.
- So the Advisor only says what it can prove, and it still answers with no LLM and no internet.

## Slide 5: Predicting before any error appears is hard (2:15 to 2:50)

On the slide (TEST range, 89 incidents, a warning counts if it comes up to 60 minutes before the onset):

| At 3 alerts a day | Incidents warned | Alerts that were right |
|---|---|---|
| Our forecast | 18 of 89 (1 in 5) | 12% |
| Alerts at random moments (30 runs) | 11 of 89 (1 in 8) | 9% |
| "An incident in the last 6 hours" | 3 of 89 | |

Speaker notes:
- We warn 1 in 5 test incidents, against 1 in 8 for alarms at random moments. A real but small gain.
- At 5 alerts a day the simple rule "an incident happened in the last 6 hours" is about as good as our model
  (24% against 28%, within noise), and on the validation range it was better.
- For 11 of the 18 incidents we warned, the top reason for the alert was the time of day: application incidents
  cluster in the afternoon and evening. That is a pattern, not an early sign in the log. We say it because we
  would want to know it.
- Do not quote the 28 minute median lead time as a result: an alarm at a random moment that lands in the hour
  before an onset also gets about 30 minutes.

## Slide 6: How we kept it honest, and why this fits Bosch (2:50 to 3:20)

On the slide:
- Strict time split 60 / 20 / 20, never random. Labels only grade, except the Forecaster, which learns from TRAIN only.
- Compared against simple rules and against random alarms, at the same alert budget.
- Runs on one laptop or in Docker. Local LLM by default; cloud only if you add a key.

Speaker notes:
- A random split would leak the future into training, so we split by time. Thresholds come from the validation
  range; the TEST range is used once.
- The training incidents are 76% kernel, the test incidents 73% application / job, so the test is harder than
  it looks; we report results per category.
- Plant, test bench and vehicle logs often cannot leave the site. A new log source is one new adapter file, and
  the team picks how many warnings a day it accepts.

## Slide 7: Time Machine, live (3:20 to 5:00)

On the slide:
- Only the title "What did the system know, and when?" Switch to the dashboard.

Speaker notes:
- INC-0440, 23 November 2005, 03:31, from the TEST range. Rewind to 60 minutes before. Risk is Low.
- At 03:15 the risk goes High, pointing at midplane R62-M0, where the incident later starts. Reasons include a
  learned precursor ("debugger died" lines). The Recommender says: check free memory and process limits on the
  I/O node. 16.5 minutes of warning.
- Then INC-0478, 4 December 2005: a large kernel incident. Risk stays Low the whole hour. No warning. Most test
  incidents look like this one.
- Last line: "It cuts the noise, it shows its evidence, and when it cannot see a failure coming, it says so."
