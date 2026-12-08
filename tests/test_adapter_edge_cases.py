# tests/test_adapter_edge_cases.py
# Edge cases for the BGL adapter (src/adapters/bgl_adapter.py) and the Reader's chunked
# file reading (read_chunks in src/day1/reader_agent.py).
#
# Why: the real BGL file was clean (0 bad lines out of 4,747,963), but the adapter is the
# door for every other dataset too. Here we feed it the strange lines a messy log can
# have and check it either parses them sensibly or counts them as bad, never crashes.
# tests/test_adapter.py covers normal lines from the fixture; this file covers odd ones.

import pandas as pd
import pytest

from src.adapters.bgl_adapter import parse_lines
from src.common import schemas as S
from src.day1.reader_agent import read_chunks

GOOD_NODE = "R02-M1-N0-C:J12-U11"


def make_line(unix_ts="1117838570", node=GOOD_NODE, level="INFO", message="cache parity error corrected",
              label="-"):
    """Build one raw BGL line. Change one field to make it odd."""
    header = f"{label} {unix_ts} 2005.06.03 {node} 2005-06-03-15.42.50.675872 {node} RAS KERNEL {level}"
    return f"{header} {message}\n" if message else f"{header}\n"


def parse_one(line):
    """Parse one odd line together with one normal line, return (odd row, bad count)."""
    df, bad = parse_lines([make_line(), line])
    return (df.iloc[1] if len(df) == 2 else None), bad


# ---- empty messages ----

def test_empty_message_is_kept_as_empty_text():
    """A line with all 9 header fields but no message is a valid line with content ''."""
    row, bad = parse_one(make_line(message=""))
    assert bad == 0
    assert row[S.COL_CONTENT] == ""


def test_message_of_only_spaces_is_empty():
    row, bad = parse_one(make_line(message="    "))
    assert bad == 0
    assert row[S.COL_CONTENT] == ""


def test_message_keeps_inner_spaces_and_tabs():
    """Only the first 9 splits are used, the message is never cut up."""
    row, _ = parse_one(make_line(message="a  b\tc"))
    assert row[S.COL_CONTENT] == "a  b\tc"


# ---- broken lines ----

@pytest.mark.parametrize("broken", [
    "",                                   # nothing at all
    "\n",                                 # empty line
    "- 1117838570 2005.06.03 R02\n",      # cut off after 4 fields
    "KERNDTLB\n",                         # just a label
])
def test_broken_line_is_counted_as_bad(broken):
    row, bad = parse_one(broken)
    assert row is None
    assert bad == 1


def test_only_bad_lines_gives_empty_table_with_columns():
    """A chunk with nothing usable returns an empty table, not an error,
    and still has the agreed columns so later code does not break."""
    df, bad = parse_lines(["\n", "broken\n"])
    assert bad == 2
    assert df.empty
    assert S.COL_CONTENT in df.columns and S.COL_TIMESTAMP in df.columns


def test_no_lines_at_all():
    df, bad = parse_lines([])
    assert bad == 0
    assert df.empty


# ---- bad timestamps ----

@pytest.mark.parametrize("ts", ["abc", "2005.06.03", "", "12:00"])
def test_unreadable_timestamp_is_counted_as_bad(ts):
    # An empty ts would shift every field left, so use a placeholder word for it.
    row, bad = parse_one(make_line(unix_ts=ts or "NaN"))
    assert row is None
    assert bad == 1


def test_fractional_seconds_are_kept():
    row, _ = parse_one(make_line(unix_ts="1117838570.5"))
    assert row[S.COL_TIMESTAMP] == pd.Timestamp("2005-06-03 22:42:50.500")


def test_adapter_does_not_judge_if_a_date_is_sensible():
    """Unix time 0 is a readable number, so it parses to 1970-01-01. The adapter does
    not reject old dates. The reader prints first and last timestamp, so a wrong date
    range is visible there."""
    row, bad = parse_one(make_line(unix_ts="0"))
    assert bad == 0
    assert row[S.COL_TIMESTAMP] == pd.Timestamp("1970-01-01")


# ---- odd node ids ----

@pytest.mark.parametrize("node, rack, midplane", [
    (GOOD_NODE, "R02", "R02-M1"),          # normal compute node
    ("R02-M1", "R02", "R02-M1"),            # midplane only
    ("R02-M1-N0", "R02", "R02-M1"),         # node card
    ("R02", "R02", "unknown"),              # rack only, no midplane part
    ("R02-X1", "R02", "unknown"),           # second part is not M<number>
    ("NULL", "unknown", "unknown"),         # BGL writes NULL when it does not know
    ("UNKNOWN_LOCATION", "unknown", "unknown"),
    ("r02-m1", "unknown", "unknown"),       # lower case is not the BGL format
    ("R-M1", "unknown", "unknown"),         # R without a rack number
    ("R02:J12", "unknown", "unknown"),      # no dash after the rack
])
def test_rack_and_midplane_from_odd_nodes(node, rack, midplane):
    row, bad = parse_one(make_line(node=node))
    assert bad == 0
    assert row[S.COL_NODE] == node          # the full node id is always kept as written
    assert row[S.COL_RACK] == rack
    assert row[S.COL_MIDPLANE] == midplane


@pytest.mark.xfail(strict=True, reason=(
    "Known bug in bgl_adapter.py: if NO node in the batch has a dash, the second part of "
    "the split is all empty (float NaN) and .str crashes. Never happens on real BGL chunks "
    "(200,000 mixed lines), but a small file of only NULL nodes would crash. "
    "When the adapter is fixed this test passes and strict=True reminds us to remove the xfail."))
def test_batch_where_no_node_has_a_dash():
    df, bad = parse_lines([make_line(node="NULL"), make_line(node="R02")])
    assert bad == 0
    assert list(df[S.COL_RACK]) == ["unknown", "R02"]


# ---- reading the file (read_chunks) ----

def test_windows_line_endings_do_not_leak_into_the_message(tmp_path):
    """The reader opens the file in text mode, so \\r\\n becomes \\n before the adapter
    sees it and the message does not end with a stray \\r."""
    path = tmp_path / "crlf.log"
    path.write_bytes(make_line().replace("\n", "\r\n").encode() * 3)
    lines = next(read_chunks(path, chunk_size=10, max_lines=None))
    df, bad = parse_lines(lines)
    assert bad == 0
    assert (df[S.COL_CONTENT] == "cache parity error corrected").all()


def test_strange_bytes_do_not_crash_the_reader(tmp_path):
    """A byte that is not valid UTF-8 becomes a replacement character instead of an error."""
    path = tmp_path / "bytes.log"
    path.write_bytes(make_line(message="bad byte \xff here").encode("latin-1"))
    lines = next(read_chunks(path, chunk_size=10, max_lines=None))
    df, bad = parse_lines(lines)
    assert bad == 0
    assert df.iloc[0][S.COL_CONTENT] == "bad byte � here"


def test_chunks_respect_size_and_max_lines(tmp_path):
    """10 lines, chunks of 4, stop after 9: chunks of 4, 4 and 1."""
    path = tmp_path / "ten.log"
    path.write_text(make_line() * 10, encoding="utf-8")
    sizes = [len(c) for c in read_chunks(path, chunk_size=4, max_lines=9)]
    assert sizes == [4, 4, 1]
