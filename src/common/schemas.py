# src/common/schemas.py
# Defines the column names and the finding format every agent agrees on.
# If a column name changes, it changes here only.

from dataclasses import dataclass, field, asdict
from typing import List

# ---------- Parsed log columns (Reader output) ----------
# Filled by the BGL adapter:
COL_LABEL = "label"          # "-" means normal, anything else is the BGL alert type
COL_IS_ALERT = "is_alert"    # True when label is not "-" (used only for validation)
COL_TIMESTAMP = "timestamp"  # real datetime of the event
COL_NODE = "node"            # full node id, e.g. R02-M1-N0-C:J12-U11
COL_RACK = "rack"            # first part of node, e.g. R02
COL_MIDPLANE = "midplane"    # first two parts of node, e.g. R02-M1
COL_COMPONENT = "component"  # software part that logged it, e.g. KERNEL, APP
COL_LEVEL = "level"          # severity: INFO, WARNING, ERROR, FATAL...
COL_CONTENT = "content"      # the raw message text

# Added by the Reader and template steps:
COL_CLEAN = "clean_content"  # message after regex cleaning (numbers, ids masked)
COL_TEMPLATE_ID = "template_id"  # id of the template this line belongs to
COL_EVENT_ID = "event_id"    # id of the merged group (several templates with the same meaning)
SEVERE_LEVELS = ["ERROR", "FATAL", "SEVERE", "FAILURE"]  # levels we count as serious

# ---------- Skeptic verdicts ----------
CONFIRMED = "confirmed"      # anomaly passed all checks
DOWNGRADED = "downgraded"    # probably real but weak
REJECTED = "rejected"        # judged to be noise


@dataclass
class Finding:
    """One anomaly the Doctor flagged and the Skeptic checked."""
    window_start: str                 # start time of the 5 minute window
    window_end: str                   # end time of the window
    scope: str                        # where it happened, e.g. a midplane or "system"
    score: float                      # how strong the anomaly is (higher = worse)
    detectors: List[str]              # which methods flagged it, e.g. ["zscore", "iforest"]
    reasons: List[str]                # why the Doctor flagged it, in plain words
    evidence: List[str] = field(default_factory=list)  # sample log lines as proof
    verdict: str = ""                 # filled by the Skeptic: confirmed/downgraded/rejected
    skeptic_notes: List[str] = field(default_factory=list)  # why the Skeptic decided that
    peak_window: str = ""             # the single worst window inside this anomaly
    anomaly_id: str = ""              # stable id like ANOM-0137, given by the Skeptic

    def to_dict(self) -> dict:
        """Turn the finding into a plain dict so it can be saved as JSON."""
        return asdict(self)


# ---------- Stable IDs (Day 2) ----------
# Every agent, the Advisor and the dashboard refer to things by these IDs,
# so they are made in ONE place and always look the same.

def incident_id(number: int) -> str:
    """Real incident number 42 -> 'INC-0042' (numbered in time order)."""
    return f"INC-{number:04d}"


def anomaly_id(number: int) -> str:
    """Doctor/Skeptic anomaly number 137 -> 'ANOM-0137' (numbered in time order)."""
    return f"ANOM-{number:04d}"


def prediction_id(window_start) -> str:
    """Forecast for the window starting 2005-11-14 10:35 -> 'PRED-2005-11-14T10:35'."""
    return "PRED-" + window_start.strftime("%Y-%m-%dT%H:%M")


def recommendation_id(target_id: str, rank: int) -> str:
    """Second recommendation for INC-0042 -> 'REC-INC-0042-2'."""
    return f"REC-{target_id}-{rank}"


# Prefix of each ID kind, so code can tell what an ID points to.
ID_PREFIXES = {"INC-": "incident", "ANOM-": "anomaly", "PRED-": "prediction", "REC-": "recommendation"}
