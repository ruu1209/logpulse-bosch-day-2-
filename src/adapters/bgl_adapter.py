# src/adapters/bgl_adapter.py
# The ONLY file that knows what a raw BGL line looks like.
# To use another dataset (HDFS, OpenStack, Bosch logs), write a new adapter
# that returns the same columns and nothing else in the project changes.
#
# A raw BGL line has 10 parts separated by spaces:
# label  unix_time  date  node  full_time  node_again  type  component  level  message...
# Example:
# - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected

import pandas as pd
from src.common import schemas as S


def parse_lines(lines):
    """Turn a list of raw BGL lines into a DataFrame. Returns (dataframe, number_of_bad_lines)."""
    rows = []
    bad = 0

    for line in lines:
        # Split on spaces, but only 9 times, so the message (which has spaces) stays in one piece.
        parts = line.rstrip("\n").split(None, 9)

        # A valid line has at least the 9 header parts. Anything shorter is broken, skip it.
        if len(parts) < 9:
            bad += 1
            continue

        # Pick only the fields we need. date, full_time, node_again and type are ignored.
        label, unix_ts, _date, node, _time, _node2, _type, component, level = parts[:9]
        content = parts[9] if len(parts) == 10 else ""  # message can be empty
        rows.append((label, unix_ts, node, component, level, content))

    df = pd.DataFrame(
        rows,
        columns=[S.COL_LABEL, "unix_ts", S.COL_NODE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT],
    )

    # Convert the unix seconds into a real datetime. Bad values become NaT (missing).
    ts = pd.to_numeric(df["unix_ts"], errors="coerce")
    df[S.COL_TIMESTAMP] = pd.to_datetime(ts, unit="s", errors="coerce")

    # Drop rows whose time could not be read, and count them as bad.
    missing_time = df[S.COL_TIMESTAMP].isna()
    bad += int(missing_time.sum())
    df = df[~missing_time].drop(columns="unix_ts")

    # BGL marks normal lines with "-". Anything else is an alert type.
    # This column is used ONLY to validate our detectors, never to train them.
    df[S.COL_IS_ALERT] = df[S.COL_LABEL] != "-"

    # Split the node id (R02-M1-N0-C:J12-U11) to get the rack and midplane.
    # These act as the "services" for correlation later.
    p0 = df[S.COL_NODE].str.split("-").str[0]   # e.g. R02
    p1 = df[S.COL_NODE].str.split("-").str[1]   # e.g. M1
    is_rack = p0.str.match(r"^R\d+$").fillna(False).astype(bool)
    is_mid = p1.str.match(r"^M\d+$").fillna(False).astype(bool)
    df[S.COL_RACK] = p0.where(is_rack, "unknown")
    df[S.COL_MIDPLANE] = (p0 + "-" + p1).where(is_rack & is_mid, "unknown")

    # Return columns in a fixed order.
    cols = [S.COL_LABEL, S.COL_IS_ALERT, S.COL_TIMESTAMP, S.COL_NODE, S.COL_RACK,
            S.COL_MIDPLANE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT]
    return df[cols].reset_index(drop=True), bad
