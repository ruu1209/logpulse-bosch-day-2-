# tests/test_adapter.py
# Tests the BGL adapter (parse_lines) and the Reader's message cleaning (clean_messages).
#
# Why: every later step (features, Doctor, incidents, forecasts) trusts these columns.
# If a line is split wrongly, a timestamp is lost, or an alert is missed, every number
# after it is wrong. The tiny fixture has 40 hand written lines:
#   38 good lines, 1 broken short line, 1 line with a non numeric timestamp,
#   9 alert lines (5 KERNDTLB + 4 APPSEV, all FATAL), 1 line from an unknown node (NULL).

import pandas as pd

from src.adapters.bgl_adapter import parse_lines
from src.common import schemas as S
from src.day1.reader_agent import clean_messages


def test_counts_good_and_bad_lines(bgl_tiny_lines):
    """38 lines parse, the broken line and the bad timestamp line are counted as bad."""
    df, bad = parse_lines(bgl_tiny_lines)
    assert len(bgl_tiny_lines) == 40
    assert len(df) == 38
    assert bad == 2


def test_columns_are_in_the_agreed_order(bgl_tiny_lines):
    """The adapter returns exactly the columns schemas.py defines, in a fixed order."""
    df, _ = parse_lines(bgl_tiny_lines)
    assert list(df.columns) == [S.COL_LABEL, S.COL_IS_ALERT, S.COL_TIMESTAMP, S.COL_NODE,
                                S.COL_RACK, S.COL_MIDPLANE, S.COL_COMPONENT, S.COL_LEVEL,
                                S.COL_CONTENT]


def test_is_alert_only_for_labelled_lines(bgl_tiny_lines):
    """is_alert is True for the 9 labelled lines and False for every '-' line."""
    df, _ = parse_lines(bgl_tiny_lines)
    alerts = df[df[S.COL_IS_ALERT]]
    normal = df[~df[S.COL_IS_ALERT]]
    assert len(alerts) == 9
    assert set(alerts[S.COL_LABEL]) == {"KERNDTLB", "APPSEV"}
    assert (normal[S.COL_LABEL] == "-").all()


def test_alert_lines_are_fatal(bgl_tiny_lines):
    """In the fixture (as in real BGL) every alert line has level FATAL."""
    df, _ = parse_lines(bgl_tiny_lines)
    alerts = df[df[S.COL_IS_ALERT]]
    assert (alerts[S.COL_LEVEL] == "FATAL").all()


def test_rack_and_midplane_from_node(bgl_tiny_lines):
    """Node R02-M1-N0-C:J12-U11 gives rack R02 and midplane R02-M1."""
    df, _ = parse_lines(bgl_tiny_lines)
    first = df.iloc[0]
    assert first[S.COL_NODE] == "R02-M1-N0-C:J12-U11"
    assert first[S.COL_RACK] == "R02"
    assert first[S.COL_MIDPLANE] == "R02-M1"


def test_unknown_node_gives_unknown(bgl_tiny_lines):
    """A line from node NULL gets rack and midplane 'unknown' instead of crashing."""
    df, _ = parse_lines(bgl_tiny_lines)
    null_rows = df[df[S.COL_NODE] == "NULL"]
    assert len(null_rows) == 1
    assert null_rows.iloc[0][S.COL_RACK] == "unknown"
    assert null_rows.iloc[0][S.COL_MIDPLANE] == "unknown"


def test_timestamp_comes_from_unix_seconds(bgl_tiny_lines):
    """Unix time 1117810805 becomes the datetime 2005-06-03 15:00:05."""
    df, _ = parse_lines(bgl_tiny_lines)
    assert pd.api.types.is_datetime64_any_dtype(df[S.COL_TIMESTAMP])
    assert df.iloc[0][S.COL_TIMESTAMP] == pd.Timestamp("2005-06-03 15:00:05")
    assert df.iloc[-1][S.COL_TIMESTAMP] == pd.Timestamp("2005-06-03 18:00:00")


def test_message_keeps_its_spaces(bgl_tiny_lines):
    """The message is everything after the level, spaces included."""
    df, _ = parse_lines(bgl_tiny_lines)
    assert df.iloc[0][S.COL_CONTENT] == "instruction cache parity error corrected"
    assert df.iloc[0][S.COL_COMPONENT] == "KERNEL"
    assert df.iloc[0][S.COL_LEVEL] == "INFO"


def test_clean_masks_numbers():
    """Plain numbers become <NUM>."""
    cleaned = clean_messages(pd.Series(["total of 12 ddr error(s) detected"]))
    assert cleaned.iloc[0] == "total of <NUM> ddr error(s) detected"


def test_clean_masks_hex():
    """Memory addresses like 0x0b85eee0 become <HEX>, not <NUM>."""
    cleaned = clean_messages(pd.Series(["CE sym 2, at 0x0b85eee0, mask 0x05"]))
    assert cleaned.iloc[0] == "CE sym <NUM>, at <HEX>, mask <HEX>"


def test_clean_masks_ip_address():
    """An ip address with a port, 172.16.96.116:33569, becomes one <IP>."""
    cleaned = clean_messages(pd.Series(["CioStream socket to 172.16.96.116:33569"]))
    assert cleaned.iloc[0] == "CioStream socket to <IP>"


def test_clean_masks_node_ids():
    """A full node id inside a message becomes <NODE>."""
    cleaned = clean_messages(pd.Series(["link failure on R02-M1-N0-C:J12-U11 now"]))
    assert cleaned.iloc[0] == "link failure on <NODE> now"


def test_clean_collapses_spaces():
    """Extra spaces are squeezed to one, and the ends are trimmed."""
    cleaned = clean_messages(pd.Series(["  data   TLB  error  "]))
    assert cleaned.iloc[0] == "data TLB error"


def test_clean_makes_repeated_messages_identical(bgl_tiny_lines):
    """Two 'CE sym' lines with different numbers clean to the same text (one template)."""
    df, _ = parse_lines(bgl_tiny_lines)
    ce_lines = df[df[S.COL_CONTENT].str.startswith("CE sym")]
    cleaned = clean_messages(ce_lines[S.COL_CONTENT])
    assert len(cleaned) == 2
    assert cleaned.nunique() == 1
