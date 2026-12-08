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

from pathlib import Path

from src.adapters import hdfs_adapter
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


# ---- the HDFS adapter must give the same shape as the BGL adapter ----
# If it does, nothing after the Reader has to change for a new dataset.

HDFS_LINES = [
    "081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: "
    "10.251.73.220:50010 is added to blk_7128370237687728475 size 67108864\n",
    "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block "
    "blk_38865049064139660 terminating\n",
    "081109 214043 2561 WARN dfs.DataNode$DataXceiver: 10.251.30.85:50010:Got exception while serving "
    "blk_-2918118818249673980 to /10.251.90.64:\n",
]
HDFS_SAMPLE_FILE = Path(__file__).parents[1] / "data/raw/hdfs/HDFS_2k.log"   # downloaded from loghub, never committed


def test_hdfs_same_columns_and_types_as_bgl(bgl_tiny_lines):
    bgl, _ = parse_lines(bgl_tiny_lines)
    hdfs, bad = hdfs_adapter.parse_lines(HDFS_LINES)
    assert bad == 0
    assert list(hdfs.columns) == list(bgl.columns)
    assert hdfs[S.COL_TIMESTAMP].dtype == bgl[S.COL_TIMESTAMP].dtype
    assert hdfs[S.COL_IS_ALERT].dtype == bool


def test_hdfs_fields():
    df, _ = hdfs_adapter.parse_lines(HDFS_LINES)
    first = df.iloc[0]
    assert first[S.COL_TIMESTAMP] == pd.Timestamp("2008-11-09 20:40:05")
    assert first[S.COL_NODE] == "10.251.73.220"       # first ip in the message, port removed
    assert first[S.COL_RACK] == "10.251"
    assert first[S.COL_MIDPLANE] == "10.251.73"
    assert first[S.COL_COMPONENT] == "dfs.FSNamesystem"
    assert first[S.COL_CONTENT].startswith("BLOCK* NameSystem.addStoredBlock")
    assert df.iloc[1][S.COL_NODE] == "unknown"          # this line has no ip
    assert df.iloc[2][S.COL_LEVEL] == "WARNING"         # HDFS WARN renamed to the BGL word


def test_hdfs_no_line_labels_by_default():
    df, _ = hdfs_adapter.parse_lines(HDFS_LINES)
    assert (df[S.COL_LABEL] == "-").all()
    assert not df[S.COL_IS_ALERT].any()


def test_hdfs_block_labels_mark_alerts():
    labels = {"blk_-2918118818249673980": "Anomaly", "blk_7128370237687728475": "Normal"}
    df, _ = hdfs_adapter.parse_lines(HDFS_LINES, block_labels=labels)
    assert list(df[S.COL_IS_ALERT]) == [False, False, True]


def test_hdfs_bad_lines_and_no_ips():
    """Broken lines and impossible times are counted as bad. A batch with no ip at all
    still works (the BGL adapter has a known bug with this, see the xfail test above)."""
    df, bad = hdfs_adapter.parse_lines(["garbage\n", "081109 999999 1 INFO a.B: x\n", HDFS_LINES[1]])
    assert bad == 2
    assert list(df[S.COL_RACK]) == ["unknown"]


@pytest.mark.skipif(not HDFS_SAMPLE_FILE.exists(), reason="HDFS_2k.log not downloaded (see docs/new_dataset_guide.md)")
def test_hdfs_2k_sample_file():
    """The real Loghub sample: 2,000 lines, all readable, 80 of them WARNING."""
    lines = next(read_chunks(HDFS_SAMPLE_FILE, chunk_size=10_000, max_lines=None))
    df, bad = hdfs_adapter.parse_lines(lines)
    assert (len(df), bad) == (2000, 0)
    assert (df[S.COL_LEVEL] == "WARNING").sum() == 80
