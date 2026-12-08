# src/day2/recommender_agent.py
# Stage D: the Recommender. Turns "something is wrong" into "here is what to do".
#
# What it does, in order:
#   1. Loads the operator playbook (config/playbook.yaml): our hand written rules
#      "this kind of problem -> these actions".
#   2. Learns simple numbers from the TRAIN incidents only (recovery_stats.json):
#      how long a burst usually lasts, how often it comes back on the same midplane
#      within 24 hours, and how many midplanes and nodes it usually touches.
#   3. Writes REACTIVE recommendations (something already went wrong) for every
#      incident and every confirmed or downgraded anomaly.
#   4. Writes PREVENTIVE recommendations (a failure is predicted) for every forecast window
#      where an ALERT FIRES at the default alert budget (about 3 per day), once the Forecaster
#      (Stage C) has written predictions.parquet. Not for every High window: a slow build up
#      stays High for many windows in a row, but the engineer is paged only once per hour.
#   All of it goes to recommendations.json, in the format of docs/DATA_CONTRACTS.md.
#
# Why rules + learned numbers and not a model: BGL has no record of what operators
# actually did, so there is nothing to train an "action" model on. The playbook gives
# the actions, the data gives the numbers (how long, how likely to come back).
#
# Run:  python -m src.day2.recommender_agent
#       python -m src.day2.recommender_agent --demo-forecast   (tries the preventive path on a fake row)

import math
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S
from src.common.storage import read_json, write_json
from src.evaluation.forecast_metrics import alert_windows

log = get_logger("recommender")

# ---------- Settings that are not in config.yaml (candidates to move there) ----------
# How strongly a playbook rule fits a problem (0 to 1). The order is what matters:
# alert type (from the labels) > words in the log events > category only > generic fallback.
STRENGTH_TOP_ALERT_TYPE = 0.9     # the rule lists the incident's MAIN alert type
STRENGTH_OTHER_ALERT_TYPE = 0.75  # the rule lists one of its other alert types
STRENGTH_KEYWORD = 0.6            # a rule keyword appears in the event text
STRENGTH_CATEGORY = 0.35          # only the plain category matches
STRENGTH_GENERIC = 0.15           # nothing matched, generic fallback rule

MIN_INCIDENTS_FOR_STATS = 5       # a group needs 5+ TRAIN incidents before its numbers are trusted
MIN_RECURRENCE_SHARE_TO_WATCH = 0.2  # add the learned "watch for a repeat" action only if 20%+ came back
DOWNGRADED_CONFIDENCE_FACTOR = 0.7   # a downgraded anomaly is weaker evidence, so lower confidence
MAX_RELATED_IDS = 4               # extra ids listed in evidence_ids (keeps the list readable)
RECENT_EVENTS_PER_WINDOW = 5      # severe events of the last hour read for each forecast warning

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # the time format every Day 2 file uses
# Scopes that do not name one midplane (Day 1 writes "system-wide", the Forecaster writes "none").
NOT_ONE_MIDPLANE = {"", "unknown", "system-wide", "none", "nan"}


# ======================= small helpers =======================

def as_list(value) -> list:
    """Turn a parquet list cell (numpy array), a list, or an empty cell into a plain list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):        # parquet gives list cells back as numpy arrays
        return value.tolist()
    if isinstance(value, float) and math.isnan(value):
        return []
    return [value]


def is_missing(value) -> bool:
    """True for None or NaN (an empty cell)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def as_time_text(value) -> str:
    """Timestamp or text -> '2005-11-14 10:35:00' (the format in DATA_CONTRACTS.md)."""
    if isinstance(value, str):
        return value
    return pd.Timestamp(value).strftime(TIME_FORMAT)


def is_one_midplane(scope) -> bool:
    """True when the scope names one midplane (like R23-M0), not 'system-wide' or 'unknown'."""
    return scope is not None and str(scope).lower() not in NOT_ONE_MIDPLANE


# ======================= 1) the playbook =======================

def load_playbook(cfg) -> dict:
    """Read config/playbook.yaml and check it a little, so a typo shows up early."""
    with open(cfg["paths"]["playbook"], "r", encoding="utf-8") as f:
        playbook = yaml.safe_load(f)

    known_categories = set(cfg["alert_categories"].values())
    for rule in playbook["rules"]:
        if not rule.get("actions"):
            raise ValueError(f"Playbook rule {rule.get('id')} has no actions")
        # A category that is not in config.yaml would never match, so warn about it.
        for category in (rule.get("match") or {}).get("categories") or []:
            if category not in known_categories:
                log.warning(f"Playbook rule {rule['id']}: category '{category}' is not in alert_categories")
    log.info(f"Playbook: {len(playbook['rules'])} rules")
    return playbook


def score_rule(rule, category, alert_types, texts) -> tuple:
    """How strongly one rule fits: returns (strength, number of event texts it matched)."""
    match = rule.get("match") or {}
    rule_types = set(match.get("alert_types") or [])
    keywords = [k.lower() for k in match.get("event_keywords") or []]

    # Count the event texts that contain at least one keyword (used to break ties).
    hits = sum(1 for text in texts if any(k in text for k in keywords))

    if alert_types and alert_types[0] in rule_types:
        return STRENGTH_TOP_ALERT_TYPE, hits
    if any(t in rule_types for t in alert_types):
        return STRENGTH_OTHER_ALERT_TYPE, hits
    if hits > 0:
        return STRENGTH_KEYWORD, hits
    if category and category in (match.get("categories") or []):
        return STRENGTH_CATEGORY, hits
    return 0.0, hits


def match_rules(category, alert_types, event_texts, playbook) -> list:
    """Return [(rule, strength 0..1)], best first. The generic rule only if nothing else fits."""
    alert_types = [str(t) for t in as_list(alert_types)]
    texts = [str(t).lower() for t in as_list(event_texts) if t]

    scored = []        # (strength, hits, rule)
    fallback = None
    for rule in playbook["rules"]:
        if rule.get("fallback"):
            fallback = rule
            continue
        strength, hits = score_rule(rule, category, alert_types, texts)
        if strength > 0:
            scored.append((strength, hits, rule))

    # Best strength first; on a tie, the rule that matched more event texts.
    # sorted() is stable, so equal rules keep their playbook order.
    scored = sorted(scored, key=lambda s: (s[0], s[1]), reverse=True)
    matches = [(rule, strength) for strength, hits, rule in scored]
    if not matches and fallback is not None:
        matches = [(fallback, STRENGTH_GENERIC)]
    return matches


def rule_phrase(rule, strength) -> str:
    """Plain words for which rule was chosen and why, used inside the 'why' sentence."""
    if rule.get("fallback"):
        return f"matches no specific playbook rule, so the generic rule {rule['id']} is used"
    if strength >= STRENGTH_TOP_ALERT_TYPE:
        reason = "its main alert type"
    elif strength >= STRENGTH_OTHER_ALERT_TYPE:
        reason = "one of its alert types"
    elif strength >= STRENGTH_KEYWORD:
        reason = "words in its log events"
    else:
        reason = "its category only"
    return f"fits playbook rule {rule['id']} '{rule['name']}' by {reason}"


# ======================= 2) learn from TRAIN incidents =======================
# BGL has NO repair tickets: nobody wrote down when a problem was fixed.
# So "recovery time" here = how long the alert burst lasted (first to last alert line).
# It is a proxy: a burst can end before the fix, or the node can stay broken but quiet.

def load_train_incidents(cfg) -> pd.DataFrame:
    """TRAIN incidents only, in time order. Validation and test are never used to learn."""
    incidents = pd.read_parquet(cfg["paths"]["incidents"])
    train = incidents[incidents["split"] == "train"]
    return train.sort_values("start").reset_index(drop=True)


def came_back_flags(incidents: pd.DataFrame, hours: float) -> list:
    """For each incident: did another incident touch an overlapping midplane within `hours` after it ended?"""
    starts = incidents["start"].tolist()
    ends = incidents["end"].tolist()
    places = [set(as_list(m)) for m in incidents["midplanes"]]
    limit = pd.Timedelta(hours=hours)

    flags = []
    for i in range(len(incidents)):
        came_back = False
        j = i + 1
        # Incidents are in time order, so stop as soon as one starts after the time limit.
        while j < len(incidents) and starts[j] <= ends[i] + limit:
            if places[i] & places[j]:      # at least one midplane in common
                came_back = True
                break
            j += 1
        # An incident with no known midplane can not be matched to a place, so it counts as False.
        flags.append(came_back)
    return flags


def summarise(group: pd.DataFrame) -> dict:
    """The numbers we keep for one group of incidents."""
    if len(group) == 0:
        return {"n": 0, "median_duration_min": None, "p75_duration_min": None,
                "recurrence_24h_share": None, "median_midplanes": None, "median_nodes": None}
    return {
        "n": int(len(group)),
        "median_duration_min": round(float(group["duration_minutes"].median()), 1),
        "p75_duration_min": round(float(group["duration_minutes"].quantile(0.75)), 1),
        "recurrence_24h_share": round(float(group["came_back"].mean()), 3),
        "median_midplanes": float(group["n_midplanes"].median()),   # typical blast radius
        "median_nodes": float(group["n_nodes"].median()),
    }


def learn_recovery_stats(cfg) -> dict:
    """Learn duration, recurrence and blast radius from TRAIN incidents; write recovery_stats.json."""
    hours = cfg["recommender"]["recurrence_hours"]
    train = load_train_incidents(cfg)
    # Only TRAIN incidents are searched for the repeat too, so nothing leaks in from validation.
    train["came_back"] = came_back_flags(train, hours)

    by_category = {name: summarise(g) for name, g in train.groupby("category")}
    by_type = {name: summarise(g) for name, g in train.groupby("top_alert_type")
               if len(g) >= MIN_INCIDENTS_FOR_STATS}

    stats = {
        "generated_at": datetime.now().strftime(TIME_FORMAT),
        "note": ("BGL has no repair tickets, so recovery time = how long the alert burst lasted "
                 "(first to last alert line), a proxy. recurrence_24h_share = share of incidents followed "
                 f"by another incident on an overlapping midplane within {hours} hours after the end."),
        "recurrence_hours": hours,
        "min_incidents_per_group": MIN_INCIDENTS_FOR_STATS,
        "n_train_incidents": int(len(train)),
        "by_category": by_category,
        "by_top_alert_type": by_type,      # only alert types with 5+ TRAIN incidents
        "overall": summarise(train),
    }
    write_json(stats, cfg["paths"]["recovery_stats"])
    log.info(f"Recovery stats from {len(train)} TRAIN incidents: overall {stats['overall']}")
    return stats


def pick_stats(stats, top_alert_type=None, category=None) -> tuple:
    """Most specific trusted numbers: alert type, then category, then all incidents.
    Returns (name of the group, its numbers)."""
    by_type = stats.get("by_top_alert_type", {})
    by_category = stats.get("by_category", {})
    if top_alert_type and by_type.get(top_alert_type, {}).get("n", 0) >= MIN_INCIDENTS_FOR_STATS:
        return top_alert_type, by_type[top_alert_type]
    if category and by_category.get(category, {}).get("n", 0) >= MIN_INCIDENTS_FOR_STATS:
        return category, by_category[category]
    return "all types", stats["overall"]


def expected_minutes(entry) -> int | None:
    """Expected recovery time = median burst length, rounded UP to whole minutes (at least 1).
    Many bursts are a single line (0 minutes); '0 minutes to recover' would read wrong."""
    median = entry.get("median_duration_min")
    if median is None:
        return None
    return max(1, int(math.ceil(median)))


# ======================= 3) build recommendation records =======================

def playbook_steps(matches, preventive_only=False) -> list:
    """Flatten the matched rules into one list of actions, best rule first, no repeated sentence."""
    steps, seen = [], set()
    for rule, strength in matches:
        for step in rule["actions"]:
            if preventive_only and not step.get("preventive", False):
                continue                      # e.g. "collect the core dump" makes no sense before a failure
            if step["action"] in seen:
                continue
            seen.add(step["action"])
            steps.append({"rule": rule, "strength": strength, "step": step})
    return steps


def learned_watch(entry, group_name, scope, hours) -> dict | None:
    """A LEARNED action: watch the place for a repeat, if past incidents of this kind often came back."""
    share = entry.get("recurrence_24h_share")
    if not is_one_midplane(scope) or share is None or share < MIN_RECURRENCE_SHARE_TO_WATCH:
        return None
    n = entry["n"]
    return {
        "action": f"Watch {scope} closely for the next {hours} hours and act early if alerts return.",
        "why": (f"{share:.0%} of {n} past TRAIN incidents ({group_name}) came back on an overlapping "
                f"midplane within {hours} hours."),
        "confidence": round(float(share), 3),   # the share that came back = how likely the repeat is
        "expected_impact": "Catches a repeat failure early instead of after jobs crash again.",
        "source": f"learned from {n} past incidents",
    }


def finish(target_id, candidates, max_n) -> list:
    """Sort by confidence (ties keep their order), cut to max_n, give rank and rec_id."""
    ranked = sorted(candidates, key=lambda c: c["confidence"], reverse=True)[:max_n]
    for rank, rec in enumerate(ranked, start=1):
        rec["rank"] = rank
        rec["rec_id"] = S.recommendation_id(target_id, rank)
    return ranked


def record(target_id, kind, action, why, evidence_ids, confidence, expected_impact,
           recovery_minutes, urgency, source, scope, time_text) -> dict:
    """One recommendation, with exactly the keys of DATA_CONTRACTS.md (rank and rec_id come in finish())."""
    return {"rec_id": None, "target_id": target_id, "kind": kind, "rank": None,
            "action": action, "why": why, "evidence_ids": list(evidence_ids),
            "confidence": round(float(confidence), 3), "expected_impact": expected_impact,
            "expected_recovery_minutes": recovery_minutes, "urgency": urgency,
            "source": source, "scope": str(scope), "time": time_text}


def reactive_recs(target_id, matches, stats_pick, scope, time_text, evidence_ids,
                  describe, cfg, confidence_factor=1.0) -> list:
    """Shared by incidents and anomalies: playbook actions + one learned action, ranked.
    `describe` is the start of the 'why' sentence, e.g. 'INC-0042 (KERNMC alerts on 1 midplane)'."""
    max_n = cfg["recommender"]["max_per_target"]
    hours = cfg["recommender"]["recurrence_hours"]
    group_name, entry = stats_pick
    minutes = expected_minutes(entry)

    watch = learned_watch(entry, group_name, scope, hours)
    # Keep one slot for the learned action when there is one; the playbook fills the rest.
    n_playbook = max_n - 1 if watch else max_n

    candidates = []
    for item in playbook_steps(matches)[:n_playbook]:
        rule, step = item["rule"], item["step"]
        why = (f"{describe} {rule_phrase(rule, item['strength'])}; similar past bursts "
               f"({group_name}, {entry['n']} TRAIN incidents) lasted a median of "
               f"{entry.get('median_duration_min')} min.")
        candidates.append(record(target_id, "reactive", step["action"], why, evidence_ids,
                                 item["strength"] * confidence_factor, step["expected_impact"],
                                 minutes, "now", f"playbook rule {rule['id']}", scope, time_text))
    if watch:
        candidates.append(record(target_id, "reactive", watch["action"], watch["why"], evidence_ids,
                                 watch["confidence"] * confidence_factor, watch["expected_impact"],
                                 minutes, "now", watch["source"], scope, time_text))
    return finish(target_id, candidates, max_n)


def correlation_texts(item, until=None) -> list:
    """Event texts from a Detective correlation item: root cause candidate first, then the
    severe or unusual timeline events. `until` (time text) keeps only events seen up to then."""
    if not item:
        return []
    texts = []
    root = item.get("root_cause_candidate")
    if root and root.get("event") and (until is None or str(root.get("first_seen", "")) <= until):
        texts.append(root["event"])
    timeline = [e for e in item.get("timeline") or []
                if until is None or str(e.get("first_seen", "")) <= until]
    important = [e for e in timeline if e.get("severe") or e.get("unusual")]
    texts += [e.get("event", "") for e in (important or timeline)]
    return texts


def main_category(item) -> str | None:
    """Most common alert category in a correlation timeline (None if there is none)."""
    names = [e.get("alert_category") for e in (item or {}).get("timeline") or [] if e.get("alert_category")]
    return Counter(names).most_common(1)[0][0] if names else None


def first_category(matches) -> str | None:
    """First category listed by the best rule: used to pick recovery numbers when we know no category."""
    for rule, strength in matches:
        categories = (rule.get("match") or {}).get("categories") or []
        if categories:
            return categories[0]
    return None


# ======================= 3a) REACTIVE: incidents and anomalies =======================

def recommend_reactive_incident(incident: dict, playbook, stats, cfg,
                                correlation=None, related_ids=None) -> list:
    """Actions for one real incident.
    NOTE: incidents are built from the BGL labels, so these are for DISPLAY and EXPLANATION
    only (the dashboard and the Advisor show what an operator would have done). They are never graded."""
    target_id = incident["incident_id"]
    alert_types = as_list(incident["alert_types"])
    category = incident["category"]
    matches = match_rules(category, alert_types, correlation_texts(correlation), playbook)
    stats_pick = pick_stats(stats, incident["top_alert_type"], category)

    scope = incident.get("first_midplane") or "unknown"    # where it started
    describe = (f"{target_id} ({incident['top_alert_type']} alerts on "
                f"{incident['n_midplanes']} midplane(s), {incident['n_nodes']} node(s))")
    evidence = [target_id] + list(related_ids or [])[:MAX_RELATED_IDS]
    return reactive_recs(target_id, matches, stats_pick, scope, as_time_text(incident["start"]),
                         evidence, describe, cfg)


def recommend_reactive_anomaly(finding: dict, playbook, stats, cfg, correlation=None,
                               peak_event_text=None, related_ids=None) -> list:
    """Actions for one confirmed or downgraded Day 1 anomaly.
    With a Detective correlation item: use its root cause candidate and timeline event texts.
    Without it: use the anomaly's reasons and scope, plus the most common event in its peak window."""
    target_id = finding["anomaly_id"]
    if correlation:
        texts = correlation_texts(correlation)
        # alert_category comes from the labels: used only as a WEAK hint (category match) and
        # to pick recovery numbers. Alert TYPES are never used for anomalies.
        category = main_category(correlation)
    else:
        texts = list(finding.get("reasons") or []) + ([peak_event_text] if peak_event_text else [])
        category = None

    matches = match_rules(category, [], texts, playbook)
    stats_pick = pick_stats(stats, None, category or first_category(matches))

    verdict = finding.get("verdict", "")
    factor = DOWNGRADED_CONFIDENCE_FACTOR if verdict == S.DOWNGRADED else 1.0
    root = (correlation or {}).get("root_cause_candidate") or {}
    describe = f"{target_id} ({verdict} anomaly, scope {finding.get('scope')}"
    describe += f", root cause candidate '{root['event'][:60]}')" if root.get("event") else ")"
    evidence = [target_id] + list(related_ids or [])[:MAX_RELATED_IDS]
    return reactive_recs(target_id, matches, stats_pick, finding.get("scope", "unknown"),
                         as_time_text(finding["window_start"]), evidence, describe, cfg, factor)


# ======================= 3b) PREVENTIVE: forecast windows =======================
# Finished after Stage C: the Forecaster writes predictions.parquet. Until then this code
# is tested with a hand made row (see demo_forecast() at the bottom).

def urgency_from_tte(tte_minutes, cfg, default="watch") -> str:
    """Minutes until the expected onset -> 'now' / 'soon' / 'watch' (limits from config)."""
    if is_missing(tte_minutes):
        return default            # no time estimate: use the rule's default urgency
    limits = cfg["recommender"]["urgency_minutes"]
    if tte_minutes <= limits["now"]:
        return "now"
    if tte_minutes <= limits["soon"]:
        return "soon"
    return "watch"


def related_anomaly(window_text, midplane, correlations) -> dict | None:
    """The Detective item of an anomaly that was open at this window, same midplane preferred.
    Anomalies come from Day 1 detection (no labels), so this is fair to use at forecast time."""
    if not correlations:
        return None
    other = None
    for item in correlations.get("items", {}).values():
        if item.get("kind") != "anomaly":
            continue
        if not (str(item.get("start", "")) <= window_text <= str(item.get("end", ""))):
            continue
        if item.get("scope") == midplane:
            return item
        other = other or item
    return other


def combine_with_forecast(prediction_row, cfg, playbook, stats, correlations=None,
                          window_texts=None) -> list:
    """PREVENTIVE actions for one forecast window (finished after Stage C).
    confidence = forecast_weight x forecast probability + playbook_weight x playbook match strength.
    `prediction_row` is a dict with the predictions.parquet columns from DATA_CONTRACTS.md."""
    rec_cfg = cfg["recommender"]
    row = dict(prediction_row)
    target_id = row["prediction_id"]
    window_text = as_time_text(row["window"])
    prob = 0.0 if is_missing(row.get("prob_60")) else float(row["prob_60"])
    scope = row.get("top_midplane") or "unknown"

    # Text to match the playbook on: the Forecaster's reasons and evidence, the event texts of an
    # anomaly open at that moment (only events seen UP TO this window, never later ones),
    # and `window_texts` (one text or a list per window, e.g. the severe events of the last hour).
    texts = as_list(row.get("reasons")) + as_list(row.get("evidence"))
    anomaly = related_anomaly(window_text, scope, correlations)
    texts += correlation_texts(anomaly, until=window_text)
    if window_texts:
        texts += as_list(window_texts.get(window_text))

    # No category and no alert types: the future incident has no label yet.
    matches = match_rules(None, [], texts, playbook)
    group_name, entry = pick_stats(stats, None, first_category(matches))
    default_urgency = matches[0][0].get("default_urgency", "watch") if matches else "watch"
    urgency = urgency_from_tte(row.get("tte_minutes_mid"), cfg, default_urgency)

    reasons = as_list(row.get("reasons"))
    top_reason = f" (top reason: {reasons[0]})" if reasons else ""
    place = f"near {scope}" if is_one_midplane(scope) else "with no single midplane to point at"
    evidence = [target_id] + ([anomaly["id"]] if anomaly and anomaly.get("id") else [])

    candidates = []
    for item in playbook_steps(matches, preventive_only=True)[:rec_cfg["max_per_target"]]:
        rule, step = item["rule"], item["step"]
        confidence = rec_cfg["forecast_weight"] * prob + rec_cfg["playbook_weight"] * item["strength"]
        why = (f"The Forecaster gives a {prob:.0%} chance of a new incident within 60 minutes {place}"
               f"{top_reason}; the warning {rule_phrase(rule, item['strength'])}.")
        candidates.append(record(target_id, "preventive", step["action"], why, evidence, confidence,
                                 step["expected_impact"], expected_minutes(entry), urgency,
                                 f"playbook rule {rule['id']}", scope, window_text))
    return finish(target_id, candidates, rec_cfg["max_per_target"])


# ======================= 4) run everything =======================

def load_correlations(cfg) -> dict | None:
    """The Detective's correlations.json, or None if it is not written yet (we still run)."""
    path = cfg["paths"]["correlations"]
    if not path.exists():
        log.info("correlations.json not found: anomalies use their reasons and peak window event instead")
        return None
    return read_json(path)


def load_event_texts(cfg) -> dict:
    """event_id -> representative text of that event (Day 1 template catalog)."""
    events = read_json(cfg["paths"]["templates"])["events"]
    return {e["event_id"]: e["representative"] for e in events}


def load_window_event_texts(cfg, text_of) -> dict:
    """Window start text -> text of the most common event in that window (Day 1 features, no labels)."""
    features = pd.read_parquet(cfg["paths"]["features"], columns=["window", "top_event"])
    windows = features["window"].dt.strftime(TIME_FORMAT)
    return {w: text_of.get(int(e), "") for w, e in zip(windows, features["top_event"]) if not is_missing(e)}


def recent_severe_texts(cfg, windows, text_of) -> dict:
    """Window start text -> texts of the most common SEVERE events in the hour up to the end of
    that window. Past only and no labels, so fair for a forecast. Without this, a warning often
    has only numbers in its reasons and the playbook can only give the generic rule."""
    minutes = cfg["detective"]["precursor_minutes"]   # 60: the same "hour before" the Detective uses
    step = pd.Timedelta(minutes=cfg["features"]["window_minutes"])
    lines = pd.read_parquet(cfg["paths"]["parsed"], columns=[S.COL_TIMESTAMP, S.COL_EVENT_ID],
                            filters=[(S.COL_LEVEL, "in", S.SEVERE_LEVELS)])
    times = lines[S.COL_TIMESTAMP].to_numpy()          # parsed.parquet is sorted by time
    event_ids = lines[S.COL_EVENT_ID].to_numpy()

    ends = pd.DatetimeIndex(windows) + step              # the forecast is made at the END of the window
    starts = ends - pd.Timedelta(minutes=minutes)
    # Binary search (same trick as incidents.py) for every window at once. astype() gives both
    # sides the same time unit: mixing ms and ns makes numpy convert all the lines on every call.
    los = np.searchsorted(times, starts.to_numpy().astype(times.dtype), side="left")
    his = np.searchsorted(times, ends.to_numpy().astype(times.dtype), side="left")

    out = {}
    for window, lo, hi in zip(windows, los, his):
        top_ids = pd.Series(event_ids[lo:hi]).value_counts().index[:RECENT_EVENTS_PER_WINDOW]
        out[as_time_text(window)] = [text_of.get(int(i), "") for i in top_ids]
    return out


def overlapping_ids(start_text, end_text, spans) -> list:
    """Ids from spans [(id, start, end)] whose time range overlaps [start_text, end_text]."""
    return [sid for sid, s, e in spans if s <= end_text and start_text <= e]


def run_recommender(cfg=None) -> dict:
    cfg = cfg or load_config()
    started = time.time()

    playbook = load_playbook(cfg)
    stats = learn_recovery_stats(cfg)
    correlations = load_correlations(cfg)
    items = (correlations or {}).get("items", {})
    text_of = load_event_texts(cfg)
    window_texts = load_window_event_texts(cfg, text_of)

    incidents = pd.read_parquet(cfg["paths"]["incidents"]).to_dict("records")
    findings = [f for f in read_json(cfg["paths"]["verified"])["findings"]
                if f.get("verdict") in (S.CONFIRMED, S.DOWNGRADED)]

    # Time ranges as text, so incidents and anomalies can point at each other in evidence_ids.
    incident_spans = [(i["incident_id"], as_time_text(i["start"]), as_time_text(i["end"])) for i in incidents]
    anomaly_spans = [(f["anomaly_id"], f["window_start"], f["window_end"]) for f in findings]

    recs = []
    for inc in incidents:
        related = overlapping_ids(as_time_text(inc["start"]), as_time_text(inc["end"]), anomaly_spans)
        recs += recommend_reactive_incident(inc, playbook, stats, cfg, items.get(inc["incident_id"]), related)
    n_incident_recs = len(recs)

    for f in findings:
        related = overlapping_ids(f["window_start"], f["window_end"], incident_spans)
        recs += recommend_reactive_anomaly(f, playbook, stats, cfg, items.get(f["anomaly_id"]),
                                           window_texts.get(f.get("peak_window", "")), related)
    n_anomaly_recs = len(recs) - n_incident_recs

    # PREVENTIVE path: only windows where an alert fires at the default budget (the same alerts
    # the Forecaster is graded on), and only once the Forecaster has run (Stage C).
    n_high = 0
    pred_path = cfg["paths"]["predictions"]
    if pred_path.exists() and cfg["paths"]["forecast_eval"].exists():
        predictions = pd.read_parquet(pred_path)
        ev = read_json(cfg["paths"]["forecast_eval"])
        fc = cfg["forecaster"]
        horizon = fc["main_horizon"]
        threshold = ev["horizons"][str(horizon)]["budgets"][str(fc["default_budget"])]["threshold"]
        fired = alert_windows(predictions, ev["split"], threshold, horizon, cfg["features"]["window_minutes"])
        high = predictions[predictions["window"].isin(fired)]
        n_high = len(high)
        # Text per warning: the window's most common event + the severe events of the last hour.
        recent = recent_severe_texts(cfg, high["window"], text_of)
        warning_texts = {w: [window_texts.get(w, "")] + texts for w, texts in recent.items()}
        for row in high.to_dict("records"):
            recs += combine_with_forecast(row, cfg, playbook, stats, correlations, warning_texts)
    else:
        log.info("predictions.parquet or forecast_eval.json not found: no preventive recommendations yet")
    n_preventive_recs = len(recs) - n_incident_recs - n_anomaly_recs

    write_json({"generated_at": datetime.now().strftime(TIME_FORMAT), "items": recs},
               cfg["paths"]["recommendations"])

    summary = {"agent": "recommender",
               "train_incidents_learned_from": stats["n_train_incidents"],
               "incidents": len(incidents), "anomalies": len(findings), "alerts_with_actions": n_high,
               "reactive_incident_recs": n_incident_recs, "reactive_anomaly_recs": n_anomaly_recs,
               "preventive_recs": n_preventive_recs, "total_recs": len(recs),
               "used_correlations": correlations is not None,
               "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {summary}")
    return summary


def demo_forecast(cfg=None) -> list:
    """Try the preventive path on a hand made prediction row (predictions.parquet does not exist yet)."""
    cfg = cfg or load_config()
    playbook = load_playbook(cfg)
    stats_path = cfg["paths"]["recovery_stats"]
    stats = read_json(stats_path) if stats_path.exists() else learn_recovery_stats(cfg)
    fake_row = {
        "window": pd.Timestamp("2005-11-14 10:35:00"), "prediction_id": "PRED-2005-11-14T10:35",
        "split": "test", "prob_60": 0.72, "level_60": "High", "prob_30": 0.55, "level_30": "High",
        "reasons": ["12 'machine check interrupt' lines in the last hour (normal 0)",
                    "severe lines rising fast over the last 60 minutes",
                    "an incident hit R23-M0 4 hours ago"],
        "evidence": ["n_severe_60 = 45", "slope_60 = 3.1", "hours_since_incident = 4.0"],
        "top_midplane": "R23-M0", "tte_minutes_low": 10.0, "tte_minutes_mid": 25.0, "tte_minutes_high": 50.0,
    }
    recs = combine_with_forecast(fake_row, cfg, playbook, stats)
    for rec in recs:
        log.info(f"{rec['rec_id']} | {rec['urgency']} | conf {rec['confidence']} | {rec['action']}")
    return recs


if __name__ == "__main__":
    if "--demo-forecast" in sys.argv:
        demo_forecast()
    else:
        run_recommender()
