# Overnight log

(Summary goes here at the end.)

## Decisions and notes (one line of reasoning each)

### Setup
- Real Day 1 code was in the OneDrive copy; D drive had 0 byte placeholders. Copied the code into the empty files only, nothing overwritten.
- `origin` now points to Lakshan-Chandrasekar/bosch-ftw, old remote kept as `old-bsgwin`. Pushed once (Stage A) on request. No pushes overnight.
- Commit messages shortened before the first push; old history kept on local branch `backup/before-reword`.
- Added `.gitattributes` marking PDFs binary, because git's CRLF conversion would corrupt them.
- Test mode via env var `LOGPULSE_TEST_LINES=100000` instead of editing `max_lines` in config: outputs go to `data/processed_test/`, so a test run can never overwrite the full results.

### Stage A
- Doctor baseline = previous 288 ACTIVE windows: 77% of windows are silent, so a 24 h baseline was 0 and any burst looked huge (12,279 of 14,494 active windows had a zero baseline).
- Removed volume and entropy from the z score: only 18% and 12% of windows they flagged had a real alert; the Isolation Forest still sees all ten features.
- Isolation Forest fit on active windows, contamination 0.10 of active windows (about 1,450, close to the old 1,237).
- Skeptic: single window passes persistence with 10+ severe lines (63% of incidents are one 5 minute window). Picked 10 without tuning: 75% of active windows have 0 severe lines.
- Skeptic noise rule never rejects a window with severe lines: it was hiding 54 FATAL alert lines inside 4,000 routine lines.
- Kept the two huge merged events (352 and 301 templates): every member is a memory dump or float register dump line.
- TOO GOOD TO BE TRUE CHECK: every BGL alert line is FATAL (348,398) or FAILURE (62). Our severity features partly measure the labels themselves. Stated openly in README and reports.

### Day 2
- Incidents: 525 total; train 337 (to 2005-10-10 18:40), validation 99 (to 2005-11-22 17:20), test 89 (to 2006-01-04 16:00).
- DISTRIBUTION SHIFT: train incidents are 76% kernel, test incidents are 73% application / job. The Forecaster learns mostly kernel incidents and is tested mostly on application ones. Reported per category.
- Day 1 on the TEST range only (the untouched number): confirmed + downgraded precision 0.664, incident recall 0.865; confirmed only precision 0.731, recall 0.753.
- Data formats for all Day 2 files fixed up front in `docs/DATA_CONTRACTS.md` so parallel agents code against the same shapes.
- Forecaster "time since last incident" uses the last FATAL/FAILURE line, not the labels, so no label is ever a model input at test time; only the "recent incident" baseline uses labels (that is what it means).
- Forecaster first run (no precursors) had a bug: isotonic calibration squashed scores into a few steps, so budgets 1, 3 and 5 alerts/day all fired the same. Switched to sigmoid (Platt) calibration, which keeps score order. Bug fix, not tuning on test.
- From that point on, model choices were judged on VALIDATION recall only; test numbers are reported but never used to choose.
- Weak early result (no precursors): 60 min PR AUC 0.093 vs base rate 0.088; validation recall at 3/day equals the recent incident baseline (0.10). Predicting onset on BGL is hard.
- Alerts use a cooldown equal to the horizon (one page, then quiet for 60 min), so a slow build up does not page twelve times.
- Docker is NOT installed on this machine: Dockerfile and docker-compose.yml are written but UNTESTED. Dockerfile uses Python 3.12 (numpy 2.5 needs it), not 3.11.
- The old prototype (app.py, run_day1.py, src/sentinel.py, src/pathologist.py, src/graph.py, outputs/) is kept, not imported by new code. Left in place (deleting is your call).
- Top precursors (lift 2.8 to 5.4, support 5 to 21 train incidents) are service actions and restarts: EndServiceAction, BGLMaster / ciodb / SystemController restarts, debugger died. Plausible: maintenance and restarts come before alert bursts. All have severe_share 0, so they are not early alerts in disguise.
- Precursor features: validation recall at 3/day improved 0.10 -> 0.12 but at 5/day dropped 0.28 -> 0.20. Kept them (the brief asks for them, and 3/day is the default). Did not tune further to avoid fitting to noise.
- Forecaster (60 min, test, 3 alerts/day): warns 20% of test incidents (18 of 89), median lead 28 min, 3.1 false alarms/day. Baselines at the same budget: severe count 1%, recent incident 3%. At 5/day: model 28%, recent incident 24%. PR AUC 0.092 vs base rate 0.088: weak ranking overall; the value is only at the very top of the ranking. Test recall is higher than validation (0.12), which with 89 incidents (1 incident = 1.1%) is within noise.
- Detective: 1,392 items (525 incidents + 867 anomalies), 19.8 s. Root cause candidate found for 97% of incidents, BUT for 83% the candidate is the onset alert event itself (only 17% come before the onset, median confidence 0). On BGL the "root cause" mostly re-describes the incident; it is always labelled a candidate. Weak point, stated in the reports.
- Detective: median blast radius 1 rack, 1 midplane, 2 nodes; long incidents look big because every severe line until the end is counted (p90 116 midplanes).
- Detective honesty check: log is only slightly busier before onsets (26% of pre-onset windows have logs vs 20.6% normal); 12 of the top 20 precursors keep lift >= 2 when only active windows count.
- Detective constants left in code (LIFT_WEIGHT, EARLINESS_WEIGHT 0.5 each, FULL_SCORE_LIFT 10): small scoring weights, documented in the file; not moved to config to avoid churn overnight.

### Day 2 morning (2026-12-08)
- Advisor: the code picks the evidence, the LLM only words it. An LLM answer that mentions any id not in the evidence (even without brackets) or cites nothing is thrown away and the rules answer is used. Found because a tiny local model copied "INC-0042" from the prompt example.
- Advisor auto mode uses a cloud LLM only when its key is in .env; Ollama only when the configured model is downloaded (this machine has only gemma3:270m, too small to be useful).
- Anthropic default model changed to claude-opus-5-5 (low effort, server side refusal fallback; Haiku 5.5 has no fallback).
- Forecaster now saves probabilities at full precision: rounding to 4 decimals made windows tie, so the Risk page slider could not reproduce the thresholds. Results unchanged (same recall, lead, false alarms).
- Preventive actions: 79% used the generic playbook rule when actions were written for every High window; after limiting actions to fired alerts (278) it is 68%. Weak point, stated in the reports.
- Evidence Store: recommendation records kept "kind" = reactive / preventive, which hid that they are recommendations; moved to "rec_kind".
- Orchestrator replay crashed on numpy booleans in a prediction row (row_as_dict); fixed, found by the Time Machine page test.
- Random alarm baseline added to forecast_eval.json (30 seeds, same budget and cooldown). At 3 alerts a day it warns about 11 of 89 (range 7 to 14) with a median lead of about 30 min, so the 28 min lead time is not a skill on its own. Our 18 is above all 30 runs.
- For 11 of the 18 warned test incidents the top alert reason is the time of day.
- Preventive actions now only for windows where an alert fires at the default budget (278 alerts, 555 actions); before, every High window got actions (2,036 windows, 4,030 actions). The Time Machine replay now shows actions only after a real alert.
- Evidence Store lookahead fixed: a forecast for window W is only visible from W + 5 min (when it is made).
- Reports: docs/make_reports.py builds the three PDFs from the saved JSON. Hyphens are checked; only IDs, rule names and verbatim log text may contain them.
