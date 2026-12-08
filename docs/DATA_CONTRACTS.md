# Data contracts (Day 2)

Every agent writes its own files in `data/processed/` (paths are in `config/config.yaml`, key in brackets).
Every other agent, the Advisor and the dashboard read them. This page is the agreement on what is inside.
All times are text in the form `2005-11-14 10:35:00` (no time zone, same as the raw log).
IDs come from `src/common/schemas.py` and look like `INC-0042`, `ANOM-0137`, `PRED-2005-11-14T10:35`, `REC-INC-0042-1`.

Columns or keys starting with `gt_` come from the BGL labels. They are for grading only, never a model input.

## Day 1 files Day 2 reads

* `features` (features.parquet): one row per 5 minute window, columns `window`, `n_lines`, `n_severe`, `severe_rate`, `n_warning`, `n_events`, `n_new_events`, `event_entropy`, `top_event_share`, `n_midplanes`, `top_midplane_share`, `n_nodes`, `top_event`, `top_midplane`, `gt_alert_lines`, `gt_has_alert`.
* `parsed` (parsed.parquet): one row per log line, sorted by time. Columns `label`, `is_alert` (label, grading only), `timestamp`, `node`, `rack`, `midplane`, `component`, `level`, `content`, `clean_content`, `template_id`, `event_id`.
* `templates` (templates.json): `{"templates": [...], "events": [{"event_id", "representative", "line_count", "n_templates", "severe_share", "member_template_ids"}]}`.
* `verified` (verified.json): `{"summary": {...}, "findings": [Finding]}`; a Finding has `anomaly_id` (ANOM-0001 is the earliest), `window_start`, `window_end`, `scope`, `score`, `detectors`, `reasons`, `evidence`, `verdict` (confirmed / downgraded / rejected), `skeptic_notes`, `peak_window`.
* `validation` (validation.json): Day 1 scores, plus `test_range` (same scores on the TEST range only).

## incidents (incidents.parquet), written by src/day2/incidents.py

One row per real incident (alert windows less than 60 minutes apart, built from the labels).

| column | meaning |
|---|---|
| incident_id | INC-0001 is the earliest |
| start, end | first and last alert line (timestamps); `start` is the ONSET |
| duration_minutes, n_alert_lines, n_alert_windows | size |
| alert_types (list), top_alert_type, category | what kind (category from `alert_categories` in config) |
| components (list) | software parts that logged the alerts |
| racks, midplanes (lists), n_racks, n_midplanes, n_nodes, first_midplane, nodes_sample (list) | where |
| minutes_since_prev | quiet time before this incident (empty for the first) |
| split | train / validation / test (by onset time, see `src/common/timesplit.py`) |

## correlations (correlations.json), written by the Detective

```
{"generated_at": "...", "split": {"start","train_end","val_end","end"},
 "items": {
   "INC-0042": {
     "id": "INC-0042", "kind": "incident" | "anomaly",
     "start": "...", "end": "...", "lookback_start": "...",       # lookback_start = start - 120 min
     "category": "kernel / compute node", "top_alert_type": "KERNDTLB",  # incidents only
     "verdict": "confirmed", "scope": "R23-M0",                    # anomalies only
     "timeline": [ {"event_id": 12, "event": "representative text", "first_seen": "...",
                    "minutes_from_start": -35.0,     # negative = before onset
                    "node": "...", "rack": "R23", "midplane": "R23-M0", "component": "KERNEL",
                    "level": "FATAL", "count": 140, "severe": true,
                    "lift": 4.2 | null, "unusual": true, "alert_category": "kernel / compute node" | null} ],
     "spread_path": [ {"midplane": "R23-M0", "first_severe_at": "...", "lag_minutes": 0.0} ],
     "blast_radius": {"racks": 1, "midplanes": 2, "node_cards": 3, "nodes": 40,
                      "rack_list": [...], "midplane_list": [...]},
     "root_cause_candidate": {"event_id": 12, "event": "...", "midplane": "R23-M0", "first_seen": "...",
                              "minutes_before_onset": 35.0, "lift": 4.2, "confidence": 0.71,
                              "label": "candidate", "why": "plain English"} | null
   } } }
```
Items exist for every incident and for every confirmed or downgraded anomaly.

## precursors (precursors.json), written by the Detective (TRAIN range only)

```
{"generated_at": "...", "train_range": ["start", "train_end"], "precursor_minutes": 60,
 "n_train_incidents": 300,
 "top": [ {"event_id": 7, "event": "...", "lift": 5.1, "support_incidents": 40,
           "pre_onset_rate": 0.31, "normal_rate": 0.06, "component": "KERNEL", "severe_share": 0.0} ],
 "all_lifts": {"7": 5.1, "12": 0.8, ...}}
```
Rates are the share of 5 minute windows that contain the event, in the 60 minutes before an onset vs in normal time.

## evidence_graphs (evidence_graphs.json), written by the Detective

`{"INC-0042": <networkx node_link_data>, "ANOM-0137": ...}`. Node attributes: `kind` ("event" or "location"), `label`.
Edge attributes: `relation` ("preceded_by" with `lag_minutes`, or "occurred_at").

## predictions (predictions.parquet), written by the Forecaster

One row per 5 minute window in the VALIDATION and TEST ranges.

| column | meaning |
|---|---|
| window, prediction_id (PRED-...), split | which window |
| prob_30, level_30, prob_60, level_60 | calibrated probability and High / Medium / Low |
| reasons (list of 3 strings) | plain English "why" |
| evidence (list of strings) | numbers behind the reasons |
| top_midplane | busiest midplane in the window (where to look) |
| tte_minutes_low, tte_minutes_mid, tte_minutes_high | time to failure ESTIMATE (High windows only, else empty) |
| gt_onset_30, gt_onset_60, gt_in_incident | labels, grading only |

## forecast_eval (forecast_eval.json), written by the Forecaster

`{"split": {...}, "horizons": {"60": {"pr_auc": ..., "thresholds": {...}, "budgets": {"1": {...}, "3": {...}, "5": {...}},
"baselines": {"severe_count": {...}, "recent_incident": {...}}, "per_category": {...}}, "30": {...}}, "feature_importance": [...]}`.
A budget entry has `recall` (share of TEST incidents warned before onset), `median_lead_minutes`, `lead_q1`, `lead_q3`,
`false_alarms_per_day`, `alerts_per_day`.

## recovery_stats (recovery_stats.json), written by the Recommender (TRAIN incidents only)

`{"n_train_incidents": N, "by_category": {"kernel / compute node": {"n": .., "median_duration_min": .., "p75_duration_min": ..,
"recurrence_24h_share": .., "median_midplanes": .., "median_nodes": ..}}, "overall": {...}}`.

## recommendations (recommendations.json), written by the Recommender

```
{"generated_at": "...", "items": [
  {"rec_id": "REC-PRED-2005-11-14T10:35-1", "target_id": "PRED-..." | "ANOM-..." | "INC-...",
   "kind": "preventive" | "reactive", "rank": 1, "action": "Drain node card R23-M0-N4",
   "why": "plain English", "evidence_ids": ["PRED-...", "INC-0042"], "confidence": 0.72,
   "expected_impact": "...", "expected_recovery_minutes": 45, "urgency": "now" | "soon" | "watch",
   "source": "playbook rule PB-KERN-01" | "learned from 37 past incidents", "scope": "R23-M0",
   "time": "..."} ]}
```
