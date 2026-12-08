# tests/test_replay.py
# Replay mode ("what did the system know at time T?") must never show anything after T.
# We swap the orchestrator's saved data for a tiny hand made version and ask each agent
# what it knew at a time between two incidents.

import pandas as pd

from src.common.config import load_config
from src.orchestrator import graph


def tiny_data():
    windows = pd.date_range("2005-12-01 10:00", periods=48, freq="5min")
    features = pd.DataFrame({"n_lines": 10, "n_severe": 1}, index=windows)
    features.index.name = "window"
    anomalies = pd.DataFrame({
        "anomaly_id": ["ANOM-0001", "ANOM-0002"],
        "window_start": pd.to_datetime(["2005-12-01 10:30", "2005-12-01 13:00"]),
        "window_end": pd.to_datetime(["2005-12-01 10:40", "2005-12-01 13:10"]),
        "verdict": ["confirmed", "confirmed"],
    })
    incidents = pd.DataFrame({
        "incident_id": ["INC-0001", "INC-0002"],
        "start": pd.to_datetime(["2005-12-01 10:45", "2005-12-01 13:20"]),
    })
    predictions = pd.DataFrame({
        "prediction_id": [f"PRED-{w:%Y-%m-%dT%H:%M}" for w in windows],
        "prob_60": 0.1, "level_60": "Low", "reasons": [["x"]] * len(windows), "top_midplane": "R01-M0",
    }, index=windows)
    return {"cfg": load_config(), "features": features, "anomalies": anomalies,
            "incidents": incidents, "predictions": predictions}


def test_replay_only_sees_data_up_to_T(monkeypatch):
    """At 12:00, the 13:00 anomaly and the 13:20 incident do not exist yet."""
    monkeypatch.setattr(graph, "_replay_data", tiny_data)
    T = pd.Timestamp("2005-12-01 12:00")
    assert graph.run_agent_replay("doctor", T)["anomalies_so_far"] == 1
    assert graph.run_agent_replay("detective", T)["incidents_so_far"] == 1
    assert graph.run_agent_replay("detective", T)["last_incident"] == "INC-0001"
    # The newest forecast is for the window that ENDED by 12:00 (11:55 to 12:00).
    assert graph.run_agent_replay("forecaster", T)["prediction_id"] == "PRED-2005-12-01T11:55"


def test_replay_before_everything_is_empty(monkeypatch):
    """Before the first window ends, no agent has anything to say."""
    monkeypatch.setattr(graph, "_replay_data", tiny_data)
    T = pd.Timestamp("2005-12-01 10:00")
    assert graph.run_agent_replay("doctor", T)["anomalies_so_far"] == 0
    assert graph.run_agent_replay("forecaster", T)["prediction_id"] is None
