# src/day2/evidence_store.py
# One place where the Advisor (and the dashboard) look things up by ID.
#
# What it does: loads the files the other agents wrote (incidents, anomalies, forecasts,
# timelines, recommendations, event templates) and answers small questions such as
# "give me INC-0042" or "what was the risk at 10:35?". Every answer is a plain dict
# (JSON safe) with an "id" and the "source_file" it came from, so it can be cited.
#
# Why a separate store: the Advisor must never invent facts. It may only talk about
# records this store returns, and every record can be traced back to a file on disk.
#
# Replay ("time machine"): when as_of is set, the store pretends it is that moment.
# Anything that starts after as_of is invisible. An incident that is still going on at
# as_of shows only what was known by then (no end time, no duration, no final size).
#
# Missing files: other agents may not have written their file yet. A loader then returns
# empty data and adds a plain English note to self.notes. Nothing ever crashes.

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.schemas import ID_PREFIXES
from src.common.storage import read_json

# ---------- Settings that are not in config.yaml (could move there later) ----------
TOP_RISK_LOOKBACK_MINUTES = 60   # top_risks() ranks the forecasts of the last 60 minutes
RECENT_HOURS = 24                # overview(): "recent" means the last 24 hours
SEARCH_MAX_RESULTS = 10          # search_events() returns at most 10 event types

# ---------- Extra ID kinds made by this store (the official ones are in schemas.py) ----------
EVENT_PREFIX = "EVT-"            # one event type from templates.json, e.g. EVT-12
WINDOW_PREFIX = "WIN-"           # one 5 minute window, e.g. WIN-2005-11-14T10:35
OVERVIEW_ID = "OVERVIEW"         # the counts summary made by overview()

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"   # how every time is written (same as DATA_CONTRACTS.md)
ID_TIME_FORMAT = "%Y-%m-%dT%H:%M"   # how a time is written inside an ID

# Who writes each file, so a "missing file" note says which agent we are waiting for.
PRODUCERS = {
    "incidents": "src/day2/incidents.py", "verified": "the Skeptic (Day 1)",
    "features": "the Day 1 feature step", "templates": "the Day 1 template step",
    "correlations": "the Detective", "precursors": "the Detective",
    "evidence_graphs": "the Detective", "predictions": "the Forecaster",
    "forecast_eval": "the Forecaster", "recovery_stats": "the Recommender",
    "recommendations": "the Recommender",
}

# Incident columns that are only known once the incident is over.
# In replay, an incident still going on at as_of shows none of them.
ONGOING_HIDDEN = ["end", "duration_minutes", "n_alert_lines", "n_alert_windows", "alert_types",
                  "components", "racks", "midplanes", "n_racks", "n_midplanes", "n_nodes",
                  "nodes_sample"]


# ======================= small helpers (no state) =======================

def to_time(value):
    """Turn text, a datetime or None into a pandas Timestamp. Bad or empty input gives None."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if pd.isna(ts):
        return None
    # BGL times have no time zone; drop one if a caller passed it, so comparisons work.
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def time_text(value):
    """Any time -> '2005-11-14 10:35:00' (None stays None)."""
    ts = to_time(value)
    return ts.strftime(TIME_FORMAT) if ts is not None else None


def clean(value):
    """Make a value JSON safe: times -> text, numpy -> plain Python, NaN -> None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [clean(v) for v in list(value)]
    if isinstance(value, (datetime, np.datetime64)):     # pd.Timestamp is a datetime too
        return time_text(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if value is None or isinstance(value, str):
        return value
    if value is pd.NaT:
        return None
    return str(value)          # anything odd (Timedelta, Path...) becomes readable text


def without_labels(row: dict) -> dict:
    """Drop gt_ columns: they come from the BGL labels and are for grading only."""
    return {k: v for k, v in row.items() if not str(k).startswith("gt_")}


def as_list(value) -> list:
    """A list column from parquet (numpy array), a list or None -> plain list."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    return list(value) if isinstance(value, (list, tuple, np.ndarray, pd.Series)) else [value]


# A file is read once and shared by every store. It is read again only when it changes
# on disk (new modified time), so files other agents write later are picked up.
_FILE_CACHE = {}


def read_cached(path: Path):
    """Read a JSON or parquet file, or return None when it does not exist."""
    if not path.exists():
        return None
    stamp = path.stat().st_mtime
    cached = _FILE_CACHE.get(str(path))
    if cached and cached[0] == stamp:
        return cached[1]
    content = pd.read_parquet(path) if path.suffix == ".parquet" else read_json(path)
    _FILE_CACHE[str(path)] = (stamp, content)
    return content


# ======================= the store =======================

class EvidenceStore:
    """Looks up incidents, anomalies, forecasts, timelines and actions by ID, as of a replay time."""

    def __init__(self, cfg=None, as_of=None):
        self.cfg = cfg or load_config()
        self.paths = self.cfg["paths"]
        self.as_of = to_time(as_of)             # None = see everything
        self.window = pd.Timedelta(minutes=self.cfg["features"]["window_minutes"])
        self.notes = []                          # plain English notes about missing files
        self._views = {}                         # filtered data, built once on first use

    # ---------------- loading ----------------

    def _note(self, text: str) -> None:
        """Remember a note once (the same missing file is reported only one time)."""
        if text not in self.notes:
            self.notes.append(text)

    def file_name(self, key: str) -> str:
        """'correlations' -> 'correlations.json' (used as source_file in every record)."""
        return Path(self.paths.get(key, key)).name

    def _load(self, key: str):
        """Content of the file cfg['paths'][key], or None plus a note if missing or broken."""
        if key not in self.paths:
            self._note(f"no path for '{key}' in config.yaml")
            return None
        path = Path(self.paths[key])
        try:
            content = read_cached(path)
        except Exception as error:          # a half written file must not crash the Advisor
            self._note(f"{path.name} could not be read ({type(error).__name__})")
            return None
        if content is None:
            self._note(f"{path.name} not found yet (written by {PRODUCERS.get(key, 'another agent')})")
        return content

    def has_file(self, key: str) -> bool:
        """True when the file exists and could be read."""
        return self._load(key) is not None

    def missing_note(self, key: str):
        """The plain English 'not found yet' note for a file, or None when the file is there."""
        if self.has_file(key):
            return None
        name = self.file_name(key)
        return next((n for n in self.notes if n.startswith(name)), f"{name} is not available")

    def _view(self, name: str, build):
        """Build a filtered view once per store, then reuse it."""
        if name not in self._views:
            self._views[name] = build()
        return self._views[name]

    # ---------------- replay rules ----------------

    def _visible(self, when) -> bool:
        """In replay, only things that started at or before as_of can be seen."""
        if self.as_of is None:
            return True
        ts = to_time(when)
        return ts is not None and ts <= self.as_of

    def _ongoing(self, end) -> bool:
        """True when something visible had not ended yet at the replay time."""
        end_ts = to_time(end)
        return self.as_of is not None and end_ts is not None and end_ts > self.as_of

    def _now(self, at_time=None, latest=None):
        """The time a question is about: at_time, else as_of, else the latest data. Never after as_of."""
        t = to_time(at_time) or self.as_of or to_time(latest) or to_time(self.latest_time())
        if self.as_of is not None and t is not None and t > self.as_of:
            t = self.as_of               # replay: the future is not known yet
        return t

    def _id_visible(self, some_id: str) -> bool:
        """Is the thing this ID points to visible at the replay time?"""
        kind = self.kind_of(some_id)
        if self.as_of is None or kind is None:
            return True
        if kind == "incident":
            return some_id in self._view("incident_ids", lambda: set(self._incident_table()["incident_id"]))
        if kind == "anomaly":
            return some_id in self._anomaly_map()
        if kind == "prediction":       # a forecast is made at the END of its 5 minute window
            start = self._time_from_id(some_id)
            return start is not None and self._visible(start + self.window)
        if kind == "window":
            return self._visible(self._time_from_id(some_id))
        return True

    @staticmethod
    def _time_from_id(some_id: str):
        """'PRED-2005-11-14T10:35' or 'WIN-2005-11-14T10:35' -> Timestamp."""
        text = some_id.split("-", 1)[1] if "-" in some_id else ""
        try:
            return pd.Timestamp(datetime.strptime(text, ID_TIME_FORMAT))
        except ValueError:
            return None

    # ---------------- filtered views of each file ----------------

    def _incident_table(self) -> pd.DataFrame:
        """incidents.parquet, only incidents that started by as_of, in time order."""
        def build():
            df = self._load("incidents")
            if df is None or df.empty:
                return pd.DataFrame({"incident_id": pd.Series(dtype=str),
                                     "start": pd.Series(dtype="datetime64[ns]"),
                                     "end": pd.Series(dtype="datetime64[ns]")})
            df = df.assign(start=pd.to_datetime(df["start"]), end=pd.to_datetime(df["end"]))
            if self.as_of is not None:
                df = df[df["start"] <= self.as_of]
            return df.sort_values("start").reset_index(drop=True)
        return self._view("incidents", build)

    def _anomaly_map(self) -> dict:
        """verified.json findings by ID, only those whose window started by as_of, in time order."""
        def build():
            data = self._load("verified") or {}
            findings = [f for f in data.get("findings", []) if self._visible(f.get("window_start"))]
            findings.sort(key=lambda f: str(f.get("window_start")))
            return {f["anomaly_id"]: f for f in findings if f.get("anomaly_id")}
        return self._view("anomalies", build)

    def _prediction_table(self) -> pd.DataFrame:
        """predictions.parquet, only forecasts already made by as_of (a forecast is made at the END of
        its 5 minute window), in time order."""
        def build():
            df = self._load("predictions")
            if df is None or df.empty or "window" not in df.columns:
                return pd.DataFrame({"window": pd.Series(dtype="datetime64[ns]"),
                                     "prediction_id": pd.Series(dtype=str),
                                     "prob_60": pd.Series(dtype=float),
                                     "top_midplane": pd.Series(dtype=str)})
            df = df.assign(window=pd.to_datetime(df["window"]))
            if "prediction_id" not in df.columns:
                df = df.assign(prediction_id="PRED-" + df["window"].dt.strftime(ID_TIME_FORMAT))
            if self.as_of is not None:
                df = df[df["window"] + self.window <= self.as_of]
            return df.sort_values("window").reset_index(drop=True)
        return self._view("predictions", build)

    def _feature_table(self) -> pd.DataFrame:
        """features.parquet indexed by window, only windows at or before as_of."""
        def build():
            df = self._load("features")
            if df is None or df.empty:
                return pd.DataFrame(index=pd.DatetimeIndex([], name="window"))
            df = df.assign(window=pd.to_datetime(df["window"]))
            if self.as_of is not None:
                df = df[df["window"] <= self.as_of]
            return df.set_index("window").sort_index()
        return self._view("features", build)

    def _correlation_map(self) -> dict:
        """correlations.json items, only those whose incident / anomaly is visible."""
        def build():
            data = self._load("correlations") or {}
            items = data.get("items", {}) if isinstance(data, dict) else {}
            return {k: v for k, v in items.items() if self._id_visible(k)}
        return self._view("correlations", build)

    def _recommendation_map(self) -> dict:
        """recommendations.json items grouped by target ID, hidden when made after as_of."""
        def build():
            data = self._load("recommendations") or {}
            grouped = {}
            for item in data.get("items", []) if isinstance(data, dict) else []:
                if item.get("time") and not self._visible(item["time"]):
                    continue
                if not self._id_visible(str(item.get("target_id", ""))):
                    continue
                grouped.setdefault(item.get("target_id"), []).append(item)
            for items in grouped.values():
                items.sort(key=lambda r: r.get("rank", 99))
            return grouped
        return self._view("recommendations", build)

    def _event_map(self) -> dict:
        """templates.json events by event_id (int)."""
        def build():
            data = self._load("templates") or {}
            return {int(e["event_id"]): e for e in data.get("events", [])}
        return self._view("events", build)

    def _precursor_info(self) -> tuple:
        """precursors.json as (top precursor by event_id, lift of every event). Empty when missing."""
        def build():
            data = self._load("precursors") or {}
            top = {int(p["event_id"]): p for p in data.get("top", [])}
            lifts = {int(k): v for k, v in data.get("all_lifts", {}).items()}
            return top, lifts
        return self._view("precursors", build)

    # ---------------- turning rows into records ----------------

    def _incident_record(self, row: dict) -> dict:
        """One incident row -> record. An incident still going on at as_of hides its future."""
        rec = {"id": row["incident_id"], "kind": "incident", "source_file": self.file_name("incidents")}
        rec.update(clean(without_labels(row)))
        if self._ongoing(row.get("end")):
            for col in ONGOING_HIDDEN:
                rec.pop(col, None)
            rec["status"] = "ongoing"
            rec["hidden_note"] = (f"still going on at {time_text(self.as_of)}: end, duration "
                                  "and final size are not known yet")
        else:
            rec["status"] = "ended"
        return rec

    def _anomaly_record(self, finding: dict) -> dict:
        """One Skeptic finding -> record. Still going on at as_of: no end time yet."""
        rec = {"id": finding["anomaly_id"], "kind": "anomaly", "source_file": self.file_name("verified")}
        rec.update(clean(finding))
        if self._ongoing(finding.get("window_end")):
            rec["window_end"] = None
            rec["status"] = "ongoing"
        return rec

    def _prediction_record(self, row: dict) -> dict:
        """One forecast row -> record (label columns removed)."""
        rec = {"id": row["prediction_id"], "kind": "prediction", "source_file": self.file_name("predictions")}
        rec.update(clean(without_labels(row)))
        return rec

    def _recommendation_record(self, item: dict) -> dict:
        """One Recommender item -> record."""
        rec = clean(item)
        # The item's own "kind" (reactive / preventive) moves to "rec_kind", so "kind" means the same
        # thing in every record of this store.
        rec["rec_kind"] = rec.pop("kind", None)
        rec.update({"id": item.get("rec_id"), "kind": "recommendation",
                    "source_file": self.file_name("recommendations")})
        return rec

    def _event_record(self, event: dict) -> dict:
        """One event type from templates.json, plus what precursors.json knows about it."""
        event_id = int(event["event_id"])
        top, lifts = self._precursor_info()
        precursor = top.get(event_id)
        rec = {"id": f"{EVENT_PREFIX}{event_id}", "kind": "event", "source_file": self.file_name("templates"),
               "event_id": event_id, "event": event.get("representative"),
               "line_count": clean(event.get("line_count")), "severe_share": clean(event.get("severe_share")),
               "n_templates": clean(event.get("n_templates")),
               "lift": clean(lifts.get(event_id)),
               "precursor": clean(precursor) if precursor else None}
        if precursor or event_id in lifts:
            rec["source_file"] += " + " + self.file_name("precursors")
        return rec

    # ---------------- lookups by ID ----------------

    @staticmethod
    def kind_of(some_id) -> str:
        """'INC-0042' -> 'incident', 'EVT-12' -> 'event'. None when the ID shape is unknown."""
        text = str(some_id or "").strip().upper()
        for prefix, kind in ID_PREFIXES.items():
            if text.startswith(prefix):
                return kind
        if text.startswith(EVENT_PREFIX):
            return "event"
        if text.startswith(WINDOW_PREFIX):
            return "window"
        if text == OVERVIEW_ID:
            return "overview"
        return None

    def get(self, some_id):
        """Any ID -> its record (None when it does not exist or is after the replay time)."""
        lookups = {"incident": self.get_incident, "anomaly": self.get_anomaly,
                   "prediction": self.get_prediction, "recommendation": self.get_recommendation,
                   "event": self.get_event, "window": self._get_window,
                   "overview": lambda _id: self.overview()}
        kind = self.kind_of(some_id)
        return lookups[kind](str(some_id).strip()) if kind else None

    def get_incident(self, incident_id):
        """INC-0042 -> incident record, or None."""
        df = self._incident_table()
        rows = df[df["incident_id"] == str(incident_id).strip().upper()]
        return self._incident_record(rows.iloc[0].to_dict()) if len(rows) else None

    def get_anomaly(self, anomaly_id):
        """ANOM-0137 -> anomaly record (with the Skeptic's verdict), or None."""
        finding = self._anomaly_map().get(str(anomaly_id).strip().upper())
        return self._anomaly_record(finding) if finding else None

    def get_prediction(self, prediction_id):
        """PRED-2005-11-14T10:35 -> forecast record, or None."""
        df = self._prediction_table()
        rows = df[df["prediction_id"] == str(prediction_id).strip()]
        return self._prediction_record(rows.iloc[0].to_dict()) if len(rows) else None

    def get_recommendation(self, rec_id):
        """REC-INC-0042-1 -> one recommendation record, or None."""
        for items in self._recommendation_map().values():
            for item in items:
                if item.get("rec_id") == str(rec_id).strip():
                    return self._recommendation_record(item)
        return None

    def get_recommendations(self, target_id) -> list:
        """All actions suggested for an incident / anomaly / forecast, best (rank 1) first."""
        items = self._recommendation_map().get(str(target_id).strip(), [])
        return [self._recommendation_record(item) for item in items]

    def get_event(self, event_ref):
        """EVT-12 (or 12) -> event type record, or None."""
        try:
            event_id = int(str(event_ref).upper().replace(EVENT_PREFIX, ""))
        except ValueError:
            return None
        event = self._event_map().get(event_id)
        return self._event_record(event) if event else None

    def get_timeline(self, some_id):
        """What happened around an incident / anomaly (from the Detective), or None.

        For an incident still going on at as_of, later timeline entries, the end time and
        the final blast radius are hidden."""
        item = self._correlation_map().get(str(some_id).strip().upper())
        if item is None:
            return None
        rec = clean(item)
        rec.update({"id": item.get("id", some_id), "record": "timeline",
                    "source_file": self.file_name("correlations")})
        if self._ongoing(item.get("end")):
            rec["end"] = None
            rec["blast_radius"] = None
            rec["timeline"] = [e for e in rec.get("timeline") or [] if self._visible(e.get("first_seen"))]
            rec["spread_path"] = [s for s in rec.get("spread_path") or []
                                  if self._visible(s.get("first_severe_at"))]
            rc = rec.get("root_cause_candidate")
            if rc and not self._visible(rc.get("first_seen")):
                rec["root_cause_candidate"] = None
            rec["status"] = "ongoing"
        return rec

    # ---------------- risk (Forecaster) ----------------

    def get_risk(self, at_time=None, scope=None):
        """Latest forecast at or before at_time; with scope (R23-M0 or R23), the latest pointing there."""
        df = self._prediction_table()
        if df.empty:
            return None
        t = self._now(at_time, latest=df["window"].max() + self.window)
        rows = df[df["window"] + self.window <= t]       # forecasts already made by t
        if scope:
            rows = rows[self._scope_mask(rows["top_midplane"], scope)]
        if rows.empty:
            return None
        rec = self._prediction_record(rows.iloc[-1].to_dict())
        rec["asked_time"] = time_text(t)
        made_at = rows.iloc[-1]["window"] + self.window
        rec["minutes_before_asked_time"] = round((t - made_at).total_seconds() / 60, 1)
        return rec

    def top_risks(self, at_time=None, n=5) -> list:
        """The n forecasts with the highest prob_60 in the last 60 minutes before at_time."""
        df = self._prediction_table()
        if df.empty or "prob_60" not in df.columns:
            return []
        t = self._now(at_time, latest=df["window"].max() + self.window)
        since = t - pd.Timedelta(minutes=TOP_RISK_LOOKBACK_MINUTES)
        made_at = df["window"] + self.window
        recent = df[(made_at > since) & (made_at <= t)]
        top = recent.sort_values("prob_60", ascending=False).head(n)
        return [self._prediction_record(row) for row in top.to_dict("records")]

    def recent_alert_actions(self, at_time=None, minutes=60) -> list:
        """Actions of the latest ALERT (preventive recommendations exist only for windows where an
        alert fired) that is known in the last `minutes` before at_time. Empty when no alert fired."""
        t = self._now(at_time)
        if t is None:
            return []
        known_by = self.window                       # an alert is known once its window has ended
        latest, found = None, []
        for target_id, items in self._recommendation_map().items():
            if not str(target_id).startswith("PRED-") or not items:
                continue
            fired = to_time(items[0].get("time"))
            if fired is None or not (t - pd.Timedelta(minutes=minutes) <= fired + known_by <= t):
                continue
            if latest is None or fired > latest:
                latest, found = fired, items
        return [self._recommendation_record(item) for item in found]

    @staticmethod
    def _scope_mask(column: pd.Series, scope: str) -> pd.Series:
        """Rows whose midplane matches: R23-M0 exactly, or every midplane of rack R23."""
        scope = scope.strip().upper()
        if "-" in scope:
            return column == scope
        return column.astype(str).str.startswith(scope + "-")

    # ---------------- search and windows ----------------

    def search_events(self, text) -> list:
        """Event types whose text contains `text` (any case), most frequent first, with precursor info."""
        needle = str(text or "").strip().lower()
        if not needle:
            return []
        hits = [e for e in self._event_map().values()
                if needle in str(e.get("representative", "")).lower()]
        hits.sort(key=lambda e: e.get("line_count", 0), reverse=True)
        return [self._event_record(e) for e in hits[:SEARCH_MAX_RESULTS]]

    def explain_window(self, time):
        """The 5 minute window holding `time`: its features plus any anomaly, forecast or
        incident overlapping it. None when the time is unknown or after the replay time."""
        t = to_time(time)
        if t is None or not self._visible(t):
            return None
        start = t.floor(self.window)
        end = start + self.window
        features = self._window_features(start)
        anomalies = [self._anomaly_record(a) for a in self._anomaly_map().values()
                     if to_time(a["window_start"]) < end and to_time(a["window_end"]) > start]
        table = self._incident_table()
        overlapping = table[(table["start"] < end) & (table["end"] >= start)]
        incidents = [self._incident_record(row) for row in overlapping.to_dict("records")]
        prediction = self.get_prediction("PRED-" + start.strftime(ID_TIME_FORMAT))
        if features is None and not anomalies and not incidents and prediction is None:
            return None
        return {"id": WINDOW_PREFIX + start.strftime(ID_TIME_FORMAT), "kind": "window",
                "source_file": self.file_name("features"), "window": time_text(start),
                "window_end": time_text(end), "features": features, "anomalies": anomalies,
                "prediction": prediction, "incidents": incidents}

    def _window_features(self, start):
        """Feature numbers of one window (labels removed, top event as readable text)."""
        df = self._feature_table()
        if start not in df.index:
            return None
        row = clean(without_labels(df.loc[start].to_dict()))
        event = self._event_map().get(row.get("top_event"))
        row["top_event_text"] = event.get("representative") if event else None
        return row

    def _get_window(self, window_id):
        """WIN-2005-11-14T10:35 -> explain_window of that time."""
        return self.explain_window(self._time_from_id(window_id))

    # ---------------- lists and helpers ----------------

    def list_incidents(self, split=None) -> list:
        """Every visible incident (oldest first), optionally only train / validation / test."""
        df = self._incident_table()
        if split and "split" in df.columns:
            df = df[df["split"] == split]
        return [self._incident_record(row) for row in df.to_dict("records")]

    def incidents_between(self, start, end) -> list:
        """Incidents whose onset is in [start, end), oldest first."""
        df = self._incident_table()
        lo, hi = to_time(start), to_time(end)
        df = df[(df["start"] >= lo) & (df["start"] < hi)]
        return [self._incident_record(row) for row in df.to_dict("records")]

    def ongoing_incidents(self, at_time=None) -> list:
        """Incidents going on at at_time (started, not ended yet)."""
        t = self._now(at_time)
        if t is None:
            return []
        df = self._incident_table()
        df = df[(df["start"] <= t) & (df["end"] >= t)]
        return [self._incident_record(row) for row in df.to_dict("records")]

    def incidents_at(self, scope, at_time=None) -> list:
        """Incidents that touched a midplane (R23-M0) or rack (R23), latest first."""
        scope = str(scope).strip().upper()
        t = self._now(at_time)
        column = "midplanes" if "-" in scope else "racks"
        found = []
        for row in self._incident_table().to_dict("records"):
            if t is not None and row["start"] > t:
                continue
            ongoing = self._ongoing(row.get("end"))
            # An ongoing incident's full location list is future knowledge: use the first midplane only.
            places = [row.get("first_midplane", "")] if ongoing else as_list(row.get(column))
            if any(str(p) == scope or str(p).startswith(scope + "-") for p in places):
                found.append(self._incident_record(row))
        return found[::-1]

    def anomalies_between(self, start, end, verdicts=("confirmed", "downgraded")) -> list:
        """Anomalies (by default only those the Skeptic kept) that started in [start, end), oldest first."""
        lo, hi = to_time(start), to_time(end)
        return [self._anomaly_record(a) for a in self._anomaly_map().values()
                if lo <= to_time(a["window_start"]) < hi and (not verdicts or a.get("verdict") in verdicts)]

    def anomalies_at(self, scope, at_time=None, verdicts=("confirmed", "downgraded")) -> list:
        """Kept anomalies on a midplane or rack, latest first."""
        scope = str(scope).strip().upper()
        t = self._now(at_time)
        found = [self._anomaly_record(a) for a in self._anomaly_map().values()
                 if (str(a.get("scope")) == scope or str(a.get("scope")).startswith(scope + "-"))
                 and (t is None or to_time(a["window_start"]) <= t)
                 and (not verdicts or a.get("verdict") in verdicts)]
        return found[::-1]

    def overview(self, at_time=None) -> dict:
        """Counts for "what is going on?": incidents and anomalies so far and in the last 24 hours."""
        t = self._now(at_time)
        if t is None:                     # no data files at all: nothing to count
            return {"id": OVERVIEW_ID, "kind": "overview", "source_file": None, "time": None,
                    "incidents_so_far": 0, "anomaly_candidates": 0, "notes": list(self.notes)}
        recent_from = t - pd.Timedelta(hours=RECENT_HOURS)
        df = self._incident_table()
        so_far = df[df["start"] <= t]
        anomalies = [a for a in self._anomaly_map().values() if to_time(a["window_start"]) <= t]
        recent = [a for a in anomalies if to_time(a["window_start"]) >= recent_from]
        kept = [a for a in anomalies if a.get("verdict") in ("confirmed", "downgraded")]
        return {"id": OVERVIEW_ID, "kind": "overview",
                "source_file": f"{self.file_name('incidents')} + {self.file_name('verified')}",
                "time": time_text(t),
                "incidents_so_far": int(len(so_far)),
                "incidents_last_24h": int((so_far["start"] >= recent_from).sum()),
                "latest_incident_id": so_far["incident_id"].iloc[-1] if len(so_far) else None,
                "anomaly_candidates": len(anomalies),
                "anomalies_by_verdict": {v: sum(a.get("verdict") == v for a in anomalies)
                                         for v in ("confirmed", "downgraded", "rejected")},
                "anomalies_kept_last_24h": sum(a.get("verdict") in ("confirmed", "downgraded") for a in recent),
                "latest_kept_anomaly_id": kept[-1]["anomaly_id"] if kept else None,
                "forecasts_available": not self._prediction_table().empty,
                "notes": list(self.notes)}

    def latest_time(self):
        """The 'now' of this store as text: as_of in replay, else the end of the last 5 minute window."""
        if self.as_of is not None:
            return time_text(self.as_of)
        features = self._feature_table()
        if len(features.index):
            return time_text(features.index.max() + self.window)
        incidents = self._incident_table()
        return time_text(incidents["start"].max()) if len(incidents) else None
