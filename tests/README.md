# Tests

Run every test from the project folder:

```
python -m pytest -q
```

The tests never read `data/raw` or `data/processed`. They use:

* `tests/fixtures/bgl_tiny.log`: 40 hand written synthetic BGL lines over 3 hours (2005-06-03 15:00 to 18:00).
  38 good lines, 1 broken short line, 1 line with a non numeric timestamp, 1 line from node `NULL`,
  and two alert bursts (5 KERNDTLB lines at 15:45, 4 APPSEV lines at 17:20, 87 minutes apart).
  The readable date and time columns match the unix seconds column, so each line can be checked by eye.
* `tmp_path`: a fresh temporary folder per test. The `cfg` fixture in `conftest.py` points every data
  path in `config.yaml` there, and `day2_outputs` writes tiny Day 2 files there (see `docs/DATA_CONTRACTS.md`).

| file | what it checks |
|---|---|
| test_adapter.py | parse_lines: good / bad lines, alerts, rack and midplane, timestamps; clean_messages masking |
| test_incidents.py | group_incidents: the 60 minute gap rule, start / end, empty input |
| test_timesplit.py | time_split and split_name: order, 5 minute boundaries, 60 / 20 / 20 shares |
| test_ids.py | INC-, ANOM-, PRED-, REC- ids and ID_PREFIXES |
| test_evidence_store.py | lookups by id, unknown id gives None, missing files, replay `as_of` |
| test_advisor.py | rules mode answers, cited ids exist, "I don't have evidence for that.", replay `as_of` |

The Evidence Store and Advisor tests are skipped automatically if those modules are not written yet.

## TODO for the main agent

* **No lookahead in forecast features**: for a window W, the Forecaster's features must only use lines
  before the end of W (for example, change a line after W and check the features of W do not change).
* **Orchestrator replay**: replay at time T only shows incidents, anomalies, predictions and
  recommendations up to T, and moves in 5 minute steps.
