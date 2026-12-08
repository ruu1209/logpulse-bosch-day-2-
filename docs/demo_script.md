# Demo script (5 minutes)

A live walk through the dashboard: Home -> Explore -> Anomalies -> Incidents -> Risk -> Ask Advisor -> Time Machine.
Times are from the start of the demo. "Click" is what the presenter does, "Say" is what we say, more or less word for word.
All numbers come from the saved results in `data/processed/`; if the pipeline is rerun, check them again.

If the talk uses slides first (see `presentation_outline.md`), skip to the Time Machine part at 3:40 and use about 90 seconds.

The framing: a working end to end system with honest evaluation. Lead with detection, evidence and the Time Machine.
Prediction is presented as hard, with a real but small gain. **Do not quote the 28 minute median lead time as a
result**: an alarm at a random moment gets about 30 minutes too.

## Before the demo (10 minutes earlier)

- Run the full pipeline once: `python -m src.day1.run_day1`, then `python -m src.day2.run_day2`. Do not use test mode.
- LLM: this laptop only has `gemma3:270m`, which is too small. Either run `ollama pull llama3.2:3b` and ask the
  Advisor one question to warm it up, or set `LOGPULSE_LLM_PROVIDER=rules` in `.env`. Rules answers are plainer but
  cite the same evidence. Whatever runs, the answer shows "Answered by: ..." so say what it is.
- Start the dashboard: `streamlit run app/Home.py`. Open http://localhost:8501, zoom the browser to about 125%,
  close other tabs.
- On the Risk page set the alert budget to 3 per day.
- Demo incidents (both from the TEST range):
  - Warned: **INC-0440**, onset 2005-11-23 03:31. Alert at 03:15 on R62-M0, **16.5 minutes** before onset.
  - Missed: **INC-0478**, onset 2005-12-04 18:31, a kernel incident with 1,036 alert lines. Risk stays Low;
    **no warning (lead time 0)**.
- Keep a screen recording of the whole demo in case the laptop fails.

## 0:00 to 0:30, Home

Click: nothing, the Home page is already open.

Say:
- "On call engineers drown in alerts. This is the log of the Blue Gene/L supercomputer: 4.7 million lines over
  seven months, 348,000 of them alert lines. Nobody reads that."
- "LogPulse turns it into a short list, explains each problem with evidence, and says what to do. It runs on one
  laptop, with a local LLM if you want one, so the data can stay on premise."
- Point at the forecast table: "We also tried to warn before incidents start. We will show you honestly how far
  that got."

## 0:30 to 1:00, Explore

Click: `1 Explore` in the sidebar. Scroll to "2. From raw line to structured data".

Say:
- "The Reader agent cleans every line with regex, Drain3 groups the lines into 1,125 templates, and a small
  embedding model, MiniLM, merges templates that mean the same thing. That leaves 336 event types."
- "This is rules plus a pretrained embedding model. No LLM is needed for this part."

## 1:00 to 1:40, Anomalies

Click: `2 Anomalies`. Show the timeline, then pick one confirmed anomaly under "Look inside one anomaly".

Say:
- "The Doctor flags unusual 5 minute windows with two methods: a robust z score against recent history, and an
  Isolation Forest. On the test period it catches 94% of incidents."
- "Then the Skeptic, four plain rules, checks every flag. The grey dots are what it threw away. Keeping only what
  it confirms cuts false alarms from 1.5 to 0.65 a day, and still catches three quarters of incidents."
- "Every anomaly has an ID and the real log lines behind it, so an engineer can check us."

## 1:40 to 2:10, Incidents

Click: `3 Incidents`. Range "test", pick **INC-0440**.

Say:
- "The Detective explains an incident: the timeline of event types around the onset, how it spread across
  midplanes, and how many nodes were hit."
- "This is the root cause candidate: 'debugger died' on R62-M0, 18 minutes before the onset, an event 4.7 times
  more common before past incidents than in normal time. We call it a candidate on purpose, confidence 0.41."
- "To be fair: this is one of the good ones. For 83% of incidents the candidate is the first alert line itself,
  so it re-describes the incident more than it explains it, and the page says so."
- "And these are the Recommender's actions, from a playbook, with how long similar bursts lasted in the past."

## 2:10 to 2:50, Risk

Click: `4 Risk`. Point at the chart, then move the slider from 3 to 5 and back to 3.

Say:
- "The Forecaster predicts whether a NEW incident starts in the next 60 minutes. It trained on the first 60% of
  the time; these are the last 20%, which it never saw."
- "At 3 alerts a day it warns 18 of 89 test incidents, about 1 in 5. Alarms at random moments would warn about
  1 in 8. So it is a real gain, but a small one. Predicting failure before any error appears is hard."
- "The grey bars are those random alarms. And the simple rule 'an incident happened in the last 6 hours' is
  about as good as our model at 5 alerts a day. We show that on purpose."

## 2:50 to 3:40, Ask Advisor

Click: `5 Ask Advisor`. Click "What should I do now?" and then "Ask". Then scroll to "The guard against made up evidence".

Say:
- "The Advisor answers in plain English. First the code looks up the records, then the LLM only words them, and
  every claim cites an ID you can open."
- Point at "Answered by": say whether it is the local LLM or the rules fallback.
- At the guard: "Here is the check that every LLM answer goes through. This sample answer slips in INC-9999,
  which does not exist. It is rejected, and the engineer gets the rules answer instead. We built this after a
  small model copied an example ID from its own instructions. The Advisor only says what it can prove."

## 3:40 to 5:00, Time Machine

Click: `6 Time Machine`. Pick **INC-0440**. Set the slider to -60.

Say:
- "We pick a real incident from the test period and go back in time. Every agent only sees what had happened up
  to this moment."
- At -60 minutes (02:31): "Risk is Low. Some severe lines earlier, nothing the model trusts."
- Step to -20 (03:11): "Still Low."
- Step to -15 (03:16): "Now an alert fires. Risk High, pointing at midplane R62-M0. The reasons: activity
  concentrated on one midplane, and 'debugger died' lines, a precursor the Detective learned from past incidents.
  The Recommender says: check free memory and process limits on the I/O node. The Advisor says the same, with
  the forecast and the action as evidence."
- Step to 0 (03:31): "And here the incident really starts, on R62-M0. That was 16.5 minutes of warning."
- Switch the incident to **INC-0478**, slider to -30, then -5: "Now the honest part. This is a large kernel
  incident. Risk stays Low the whole hour. No warning at all. Most test incidents look like this one."
- Close: "LogPulse cuts the noise, shows its evidence for everything, and when it cannot see a failure coming, it
  says so. Thank you."

## If someone asks

- "Does it always warn?" No. At 3 alerts a day it misses 71 of 89 test incidents (80%). Show INC-0478.
- "Is 1 in 5 better than chance?" Yes, a little: random alarms at the same budget warn about 11 of 89 (between 7
  and 14 in 30 runs); we warn 18. 12% of our alerts are followed by an incident, against 9% for random ones.
- "What about the lead time?" The median is 28 minutes, but random alarms also get about 30, because a warning
  counts anywhere in the hour before onset. It is not evidence of skill by itself.
- "Did you train on the test data?" No. Strict time split 60 / 20 / 20. Labels only grade, except the Forecaster,
  which trains on the TRAIN range only. Thresholds and calibration use the validation range.
- "Is the root cause real?" It is a candidate. BGL has no repair records from the operators.
- "Why does the test set look different?" Train incidents are 76% kernel, test incidents 73% application / job.
  Results per category: application / job 13 of 65 warned, kernel 3 of 22.
- "Isn't detection easy here?" Partly, yes: every BGL alert line is FATAL or FAILURE, so severity overlaps with the
  labels. We say so in the README and the reports.
