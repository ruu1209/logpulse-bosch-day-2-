# tests/test_incidents.py
# Tests group_incidents(): how alert windows are grouped into real incidents.
#
# Why: the incident list is the "answer key" for Day 2. The Forecaster is graded on it,
# the Detective builds timelines around it, and every incident gets its INC-xxxx id from it.
# The rule (config: incidents.gap_minutes = 60): alert windows less than 60 minutes apart
# belong to the same incident; a longer quiet gap starts a new one.

import pandas as pd

from src.adapters.bgl_adapter import parse_lines
from src.common import schemas as S
from src.evaluation.metrics import group_incidents

GAP = 60  # minutes, same value as config.yaml


def windows_with_alerts(alert_times):
    """Five minute windows from 10:00 to 14:00, True only at the given times."""
    index = pd.date_range("2005-06-03 10:00", "2005-06-03 14:00", freq="5min")
    has_alert = pd.Series(False, index=index)
    for t in alert_times:
        has_alert[pd.Timestamp(t)] = True
    return has_alert


def test_alerts_30_minutes_apart_are_one_incident():
    """Two alerts 30 minutes apart join into one incident."""
    incidents = group_incidents(windows_with_alerts(["2005-06-03 10:00", "2005-06-03 10:30"]), GAP)
    assert len(incidents) == 1


def test_alerts_90_minutes_apart_are_two_incidents():
    """Two alerts 90 minutes apart split into two incidents."""
    incidents = group_incidents(windows_with_alerts(["2005-06-03 10:00", "2005-06-03 11:30"]), GAP)
    assert len(incidents) == 2


def test_exactly_60_minutes_still_joins():
    """A gap of exactly 60 minutes joins (only a LONGER gap splits)."""
    incidents = group_incidents(windows_with_alerts(["2005-06-03 10:00", "2005-06-03 11:00"]), GAP)
    assert len(incidents) == 1


def test_no_alerts_gives_empty_list():
    """A series with no True values gives no incidents."""
    assert group_incidents(windows_with_alerts([]), GAP) == []


def test_empty_input_gives_empty_list():
    """A completely empty series gives no incidents (and no crash)."""
    empty = pd.Series([], dtype=bool, index=pd.DatetimeIndex([]))
    assert group_incidents(empty, GAP) == []


def test_start_and_end_are_first_and_last_alert_windows():
    """Each incident runs from its first alert window to its last alert window."""
    has_alert = windows_with_alerts(["2005-06-03 10:00", "2005-06-03 10:05", "2005-06-03 10:20",
                                     "2005-06-03 12:00", "2005-06-03 12:10"])
    incidents = group_incidents(has_alert, GAP)
    assert incidents[0] == (pd.Timestamp("2005-06-03 10:00"), pd.Timestamp("2005-06-03 10:20"))
    assert incidents[1] == (pd.Timestamp("2005-06-03 12:00"), pd.Timestamp("2005-06-03 12:10"))


def test_fixture_log_has_two_incidents(bgl_tiny_lines):
    """The two alert bursts in the tiny log (87 minutes apart) become two incidents."""
    df, _ = parse_lines(bgl_tiny_lines)
    # Same as the Day 1 features: count alert lines per 5 minute window, then "more than 0".
    alert_lines = df.set_index(S.COL_TIMESTAMP)[S.COL_IS_ALERT].resample("5min").sum()
    has_alert = alert_lines > 0
    incidents = group_incidents(has_alert, GAP)
    assert incidents == [
        (pd.Timestamp("2005-06-03 15:45"), pd.Timestamp("2005-06-03 15:50")),
        (pd.Timestamp("2005-06-03 17:20"), pd.Timestamp("2005-06-03 17:25")),
    ]
