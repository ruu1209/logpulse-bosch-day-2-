# Resume here (paused 2026-12-08, about 00:25)

Paste this into Claude Code from `D:\BSGWin`:
`Read docs/RESUME_TOMORROW.md and docs/OVERNIGHT_LOG.md, then continue from "Next steps".`

## State at pause
* Last local commit: see `git log --oneline -3` (WIP commit "Pause: save Day 2 work in progress"). Nothing pushed since Stage A.
  `origin` = Lakshan-Chandrasekar/bosch-ftw has only up to "Fix noisy Doctor and Skeptic rules".
* Full data outputs in `data/processed/` are current for: Day 1, incidents, Detective (correlations, precursors,
  evidence graphs), Forecaster (forecast_features, predictions, forecast_eval, models), Recommender (recovery_stats,
  recommendations, produced before predictions existed, so NO preventive recommendations yet).
* pytest: 54 passed, 1 skipped (Advisor tests skip until advisor_agent.py exists).

| Part | File | Status |
|---|---|---|
| Stage A fixes | src/day1/doctor_agent.py, skeptic_agent.py, metrics.py | done |
| Incidents | src/day2/incidents.py | done (525 incidents: 337 train / 99 val / 89 test) |
| Detective | src/day2/detective_agent.py | done, full run 20 s |
| Forecaster | src/day2/forecaster_agent.py, src/evaluation/forecast_metrics.py | done |
| Playbook + Recommender | config/playbook.yaml, src/day2/recommender_agent.py | written (agent stopped while polishing one wording); rerun needed after predictions to add preventive items |
| Evidence store | src/day2/evidence_store.py | written (643 lines), not yet reviewed |
| Advisor | src/day2/advisor_agent.py, src/day2/prompts/advisor.md | advisor_agent.py EMPTY (agent stopped before writing it); prompt file exists |
| Orchestrator | src/orchestrator/graph.py, src/day2/run_day2.py | written, replay tested; full batch run not yet done (needs advisor) |
| Docker, README, demo script, slide outline | Dockerfile, docker-compose.yml, README.md, docs/*.md | written; Docker NOT installed here, untested; placeholders to fill |
| Tests | tests/ | 54 pass; my no lookahead + replay tests pass |
| Dashboard | app/Home.py done (AppTest OK); 1_Explore, 2_Anomalies from Day 1 | 3_Incidents, 4_Risk, 5_Ask_Advisor, 6_Time_Machine EMPTY |
| Reports | docs/make_reports.py | not started |

## Update 2026-12-08 morning (commit "Add the Advisor and the last four dashboard pages", pushed)
Done: steps 1 to 5 below. Advisor written (rules + Ollama / Anthropic / OpenAI, rejects answers that
mention ids not in the evidence), Recommender rerun (4,030 preventive actions), full pipeline 60 s,
pages 3 to 6 written and AppTest clean, Risk slider matches forecast_eval.json exactly. 67 tests pass.

## Next steps (in order)
1. ~~Review evidence_store.py and recommender_agent.py~~ done.
2. ~~Write advisor_agent.py~~ done.
3. ~~Rerun the Recommender~~ done.
4. ~~Full batch run~~ done (python -m src.day2.run_day2 --from detective, 60 s).
5. ~~Dashboard pages 3 to 6~~ done.
6. ~~Time Machine examples~~ done: INC-0440 warned 16.5 min ahead, INC-0478 missed.
7. ~~docs/make_reports.py~~ done (python docs/make_reports.py rebuilds all three PDFs from the JSON files): (reportlab, Times, black text, thin black table borders, NO hyphens, assert it):
   Milestone2 regenerated, Milestone3_Predict_and_Recommend, End_to_End_Demonstration, numbers read from JSON.
8. ~~Fill placeholders~~ done, with the honest framing (see the forecast table in README.md).
9. Left: deliverables checklist, summary at top of OVERNIGHT_LOG.md, push ONLY after the user confirms the remote.

## Key numbers so far (full log)
* Day 1 Doctor flags 3.4% of windows. Confirmed + downgraded: precision 0.696, incident recall 0.857 (test range 0.664 / 0.865).
* Forecaster, 60 min ahead, test range, 3 alerts/day: 18 of 89 incidents warned (20%), median lead 28 min,
  3.1 false alarms/day. Baselines at the same budget: severe count 1%, recent incident 3%. At 5/day: 28% vs 24%.
  PR AUC 0.092 vs base rate 0.088 (weak ranking overall).
