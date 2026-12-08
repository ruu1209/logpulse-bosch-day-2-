# app/utils.py
# Small helpers shared by every dashboard page.
# The pages only read the small files the pipeline already saved,
# so nothing heavy ever runs inside the UI.

import json
import sys
from pathlib import Path

# Make "src" importable no matter where streamlit is started from.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.common.config import load_config


@st.cache_resource
def get_cfg() -> dict:
    return load_config()


def get_path(key: str) -> Path:
    """Return a path from config.yaml. Stop the page with a clear message if the file is missing."""
    path = get_cfg()["paths"][key]
    if not path.exists():
        st.error(f"{path.name} not found. Run the Day 1 pipeline first: python -m src.day1.run_day1")
        st.stop()
    return path


# The modification time is part of the cache key, so a re-run of the pipeline shows fresh data.
@st.cache_data
def _read_json(path: str, mtime: float):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _read_parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_json(key: str):
    path = get_path(key)
    return _read_json(str(path), path.stat().st_mtime)


def load_parquet(key: str) -> pd.DataFrame:
    path = get_path(key)
    return _read_parquet(str(path), path.stat().st_mtime)


def has_file(key: str) -> bool:
    """True when the pipeline has already written this output."""
    return get_cfg()["paths"][key].exists()


def load_json_optional(key: str):
    """Like load_json, but returns None (instead of stopping the page) when the file is missing."""
    path = get_cfg()["paths"][key]
    return _read_json(str(path), path.stat().st_mtime) if path.exists() else None


def load_parquet_optional(key: str):
    path = get_cfg()["paths"][key]
    return _read_parquet(str(path), path.stat().st_mtime) if path.exists() else None


def headline_numbers() -> dict:
    """The three numbers of the pitch, always computed from saved files (never typed by hand).

    1. lead time: median minutes of warning before an incident, TEST range, default budget
    2. alert reduction: raw log lines -> confirmed anomalies -> forecast alerts per day
    3. false alarms per day on the TEST range: Doctor alone vs after the Skeptic
    """
    cfg = get_cfg()
    val = load_json("validation")
    eda = load_json("eda_summary")
    ev = load_json_optional("forecast_eval")
    test = val["test_range"]
    days = (pd.Timestamp(eda["last_timestamp"]) - pd.Timestamp(test["from"])).total_seconds() / 86400
    rows = {r["name"]: r for r in test["rows"]}
    out = {
        "raw_lines": eda["total_lines"],
        "confirmed": next(r for r in val["rows"] if r["name"] == "Skeptic: confirmed only")["episodes"],
        "doctor_false_per_day": rows["Doctor (all flagged)"]["false_episodes"] / days,
        "skeptic_false_per_day": rows["Skeptic: confirmed only"]["false_episodes"] / days,
        "test_days": days,
    }
    if ev:
        b = ev["horizons"][str(cfg["forecaster"]["main_horizon"])]["budgets"][str(cfg["forecaster"]["default_budget"])]
        out.update(lead=b["median_lead_minutes"], recall=b["recall"], warned=b["warned"],
                   incidents=b["incidents"], alerts_per_day=b["alerts_per_day"],
                   forecast_false_per_day=b["false_alarms_per_day"])
    return out
