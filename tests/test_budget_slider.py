# tests/test_budget_slider.py
# The Risk page has a slider that re-grades the saved forecasts at any alert budget.
# It must give EXACTLY the numbers the Forecaster wrote in forecast_eval.json, or the
# dashboard and the reports would disagree. Uses the real outputs, so it is skipped
# when the pipeline has not been run yet.

import pandas as pd
import pytest

from src.common.config import load_config
from src.common.storage import read_json
from src.evaluation.forecast_metrics import evaluate_budget

cfg = load_config()
paths = cfg["paths"]
if not (paths["predictions"].exists() and paths["forecast_eval"].exists()):
    pytest.skip("run the Day 2 pipeline first", allow_module_level=True)


@pytest.mark.parametrize("horizon", cfg["forecaster"]["horizons_minutes"])
@pytest.mark.parametrize("budget", cfg["forecaster"]["budgets_per_day"])
def test_slider_matches_forecast_eval(horizon, budget):
    ev = read_json(paths["forecast_eval"])
    predictions = pd.read_parquet(paths["predictions"])
    onsets = pd.read_parquet(paths["incidents"]).set_index("incident_id")["start"]
    mine = evaluate_budget(predictions, onsets, ev["split"], budget, horizon,
                           cfg["features"]["window_minutes"])
    saved = ev["horizons"][str(horizon)]["budgets"][str(budget)]
    for key in ["warned", "alerts", "false_alarms", "median_lead_minutes", "threshold"]:
        assert mine[key] == saved[key], key
