# tests/conftest.py
# Shared helpers for every test file. pytest loads this file by itself, before any test.
#
# What lives here and why:
#   1) bgl_tiny_path / bgl_tiny_lines: the tiny hand written BGL log in tests/fixtures/.
#      40 synthetic lines, so the tests run in a second and never need the real 700 MB file.
#   2) make_cfg / cfg: the real config/config.yaml, but with every data file moved into a
#      temporary folder (tmp_path). A test can never read or overwrite data/processed or data/raw.
#   3) day2_outputs: writes tiny Day 2 output files (incidents, anomalies, events, predictions,
#      recommendations) into that temporary folder, following docs/DATA_CONTRACTS.md exactly.
#      The Evidence Store and Advisor tests read these instead of the real outputs.
#
# Story of the tiny data (the same in the log fixture and in the Day 2 files), 2005-06-03:
#   15:00 to 15:44  normal lines, a few WARNING / ERROR
#   15:45 to 15:52  burst 1: KERNDTLB FATAL lines on R02-M1  -> INC-0001 and ANOM-0001
#   16:00 to 17:15  quiet again (we use 16:30 as "a time between the two incidents")
#   17:20 to 17:27  burst 2: APPSEV FATAL lines on R10-M0    -> INC-0002 and ANOM-0002
#   17:35 to 18:00  normal lines

from pathlib import Path

import pandas as pd
import pytest

from src.common import schemas as S
from src.common.config import load_config, TEST_ENV
from src.common.storage import write_json, write_parquet

# Folder that holds the hand written test files.
FIXTURES_DIR = Path(__file__).parent / "fixtures"

# These two paths are hand written inputs that are part of the code, not data,
# so they keep pointing at the real project files. Everything else moves to tmp_path.
KEEP_REAL_PATHS = {"playbook", "advisor_prompt"}


@pytest.fixture
def bgl_tiny_path():
    """Full path of the tiny synthetic BGL log."""
    return FIXTURES_DIR / "bgl_tiny.log"


@pytest.fixture
def bgl_tiny_lines(bgl_tiny_path):
    """The tiny log as a list of raw lines, the same input parse_lines gets from the Reader."""
    with open(bgl_tiny_path, "r", encoding="utf-8") as f:
        return f.readlines()


def make_cfg(tmp_path):
    """Load the real settings, then point every data file at tmp_path."""
    cfg = load_config()
    for key, path in cfg["paths"].items():
        if key in KEEP_REAL_PATHS:
            continue
        # e.g. data/processed/incidents.parquet -> <tmp_path>/incidents.parquet
        cfg["paths"][key] = tmp_path / path.name
    # The output folder itself is tmp_path, so every file sits side by side in it.
    cfg["paths"]["processed_dir"] = tmp_path
    return cfg


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A config whose data files all live in a fresh, empty temporary folder."""
    # Switch off quick test mode, so load_config() behaves the same on every machine.
    monkeypatch.delenv(TEST_ENV, raising=False)
    return make_cfg(tmp_path)


# ---------- Tiny Day 2 output files (shapes from docs/DATA_CONTRACTS.md) ----------

def _incidents_table() -> pd.DataFrame:
    """Two real incidents, INC-0001 (kernel) and INC-0002 (application)."""
    rows = [
        {"incident_id": S.incident_id(1),
         "start": pd.Timestamp("2005-06-03 15:45:10"), "end": pd.Timestamp("2005-06-03 15:52:30"),
         "duration_minutes": 7.3, "n_alert_lines": 5, "n_alert_windows": 2,
         "alert_types": ["KERNDTLB"], "top_alert_type": "KERNDTLB", "category": "kernel / compute node",
         "components": ["KERNEL"], "racks": ["R02"], "midplanes": ["R02-M1"],
         "n_racks": 1, "n_midplanes": 1, "n_nodes": 4, "first_midplane": "R02-M1",
         "nodes_sample": ["R02-M1-N0-C:J12-U11", "R02-M1-N0-C:J12-U01",
                          "R02-M1-N1-C:J12-U11", "R02-M1-N2-C:J04-U01"],
         "minutes_since_prev": None, "split": "validation"},
        {"incident_id": S.incident_id(2),
         "start": pd.Timestamp("2005-06-03 17:20:00"), "end": pd.Timestamp("2005-06-03 17:27:15"),
         "duration_minutes": 7.2, "n_alert_lines": 4, "n_alert_windows": 2,
         "alert_types": ["APPSEV"], "top_alert_type": "APPSEV", "category": "application / job",
         "components": ["APP"], "racks": ["R10"], "midplanes": ["R10-M0"],
         "n_racks": 1, "n_midplanes": 1, "n_nodes": 3, "first_midplane": "R10-M0",
         "nodes_sample": ["R10-M0-N8-C:J17-U01", "R10-M0-N8-C:J16-U01", "R10-M0-N9-C:J17-U01"],
         "minutes_since_prev": 87.5, "split": "test"},
    ]
    return pd.DataFrame(rows)


def _verified() -> dict:
    """Two Doctor anomalies checked by the Skeptic, built with the real Finding class."""
    findings = [
        S.Finding(window_start="2005-06-03 15:45:00", window_end="2005-06-03 15:55:00",
                  scope="R02-M1", score=7.5, detectors=["zscore", "iforest"],
                  reasons=["5 severe lines, the normal level is 0"],
                  evidence=["KERNDTLB R02-M1-N0-C:J12-U11 KERNEL FATAL data TLB error interrupt"],
                  verdict=S.CONFIRMED, skeptic_notes=["lasted 2 windows"],
                  peak_window="2005-06-03 15:45:00", anomaly_id=S.anomaly_id(1)),
        S.Finding(window_start="2005-06-03 17:20:00", window_end="2005-06-03 17:30:00",
                  scope="R10-M0", score=4.1, detectors=["zscore"],
                  reasons=["4 severe lines, the normal level is 0"],
                  evidence=["APPSEV R10-M0-N8-C:J17-U01 APP FATAL ciod: Error loading /bgl/apps/test/a.out"],
                  verdict=S.DOWNGRADED, skeptic_notes=["only one detector agreed"],
                  peak_window="2005-06-03 17:20:00", anomaly_id=S.anomaly_id(2)),
    ]
    summary = {"candidates": 2, "confirmed": 1, "downgraded": 1, "rejected": 0}
    return {"summary": summary, "findings": [f.to_dict() for f in findings]}


def _templates() -> dict:
    """Three templates, each its own event (same keys the template miner and merge step write)."""
    texts = [
        ("instruction cache parity error corrected", 12, 0.0),
        ("data TLB error interrupt", 5, 1.0),
        ("ciod: Error reading message prefix after LOGIN_MESSAGE on CioStream socket to <IP>, "
         "Link has been severed", 2, 1.0),
    ]
    templates, events = [], []
    for number, (text, count, severe_share) in enumerate(texts):
        templates.append({"template_id": number, "template": text, "line_count": count,
                          "unique_messages": 1, "example": text, "event_id": number})
        events.append({"event_id": number, "representative": text, "line_count": count,
                       "n_templates": 1, "severe_share": severe_share,
                       "member_template_ids": [number]})
    return {"total_lines": 19, "total_templates": 3, "templates": templates,
            "total_events": 3, "events": events}


def _predictions() -> pd.DataFrame:
    """Six forecast windows: three before INC-0001, three before INC-0002, risk rising each time."""
    plan = [
        # window, split, prob_30, prob_60, level, top_midplane
        ("2005-06-03 15:30", "validation", 0.05, 0.10, "Low", "R02-M1"),
        ("2005-06-03 15:35", "validation", 0.20, 0.35, "Medium", "R02-M1"),
        ("2005-06-03 15:40", "validation", 0.70, 0.80, "High", "R02-M1"),
        ("2005-06-03 17:05", "test", 0.08, 0.15, "Low", "R10-M0"),
        ("2005-06-03 17:10", "test", 0.40, 0.55, "Medium", "R10-M0"),
        ("2005-06-03 17:15", "test", 0.85, 0.90, "High", "R10-M0"),
    ]
    rows = []
    for window, split, p30, p60, level, midplane in plan:
        window = pd.Timestamp(window)
        high = level == "High"
        rows.append({
            "window": window, "prediction_id": S.prediction_id(window), "split": split,
            "prob_30": p30, "level_30": level, "prob_60": p60, "level_60": level,
            "reasons": ["severe lines rising", "ddr errors on " + midplane, "busy midplane"],
            "evidence": [f"prob_60={p60}"],
            "top_midplane": midplane,
            "tte_minutes_low": 5.0 if high else None,
            "tte_minutes_mid": 10.0 if high else None,
            "tte_minutes_high": 20.0 if high else None,
            "gt_onset_30": high, "gt_onset_60": high, "gt_in_incident": False,
        })
    return pd.DataFrame(rows)


def _recommendation(target_id, kind, action, scope, time, evidence_ids):
    """One recommendation item with every key the contract lists."""
    return {"rec_id": S.recommendation_id(target_id, 1), "target_id": target_id, "kind": kind,
            "rank": 1, "action": action, "why": "test data", "evidence_ids": evidence_ids,
            "confidence": 0.7, "expected_impact": "fewer failed jobs",
            "expected_recovery_minutes": 30, "urgency": "now",
            "source": "playbook rule PB-TEST-01", "scope": scope, "time": time}


def _recommendations() -> dict:
    """One preventive action for a prediction and one reactive action per incident."""
    pred = S.prediction_id(pd.Timestamp("2005-06-03 15:40"))
    items = [
        _recommendation(pred, "preventive", "Drain node card R02-M1-N0", "R02-M1",
                        "2005-06-03 15:40:00", [pred]),
        _recommendation("INC-0001", "reactive", "Reboot node card R02-M1-N0", "R02-M1",
                        "2005-06-03 15:45:10", ["INC-0001", "ANOM-0001"]),
        _recommendation("INC-0002", "reactive", "Resubmit the failed job on R10-M0", "R10-M0",
                        "2005-06-03 17:20:00", ["INC-0002", "ANOM-0002"]),
    ]
    return {"generated_at": "2005-06-03 18:00:00", "items": items}


@pytest.fixture
def day2_outputs(cfg):
    """Write the tiny Day 2 files into tmp_path and return the config that points at them."""
    # Written with the project's own safe writers, so the format matches the real agents.
    # correlations, precursors and the other Detective files are left out on purpose:
    # the Evidence Store must not crash when a file is missing.
    write_parquet(_incidents_table(), cfg["paths"]["incidents"])
    write_json(_verified(), cfg["paths"]["verified"])
    write_json(_templates(), cfg["paths"]["templates"])
    write_parquet(_predictions(), cfg["paths"]["predictions"])
    write_json(_recommendations(), cfg["paths"]["recommendations"])
    return cfg
