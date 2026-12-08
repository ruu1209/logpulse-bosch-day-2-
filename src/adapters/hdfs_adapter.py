# src/adapters/hdfs_adapter.py
# Adapter for the HDFS logs from Loghub (https://github.com/logpai/loghub, file HDFS/HDFS_2k.log).
# It returns EXACTLY the same columns as bgl_adapter.parse_lines, so the rest of LogPulse
# (cleaning, Drain3, merge, features, Doctor ...) can run on HDFS without changes.
# See docs/new_dataset_guide.md for how to switch the Reader to this adapter.
#
# A raw HDFS line has 5 parts, then the message:
# date(yymmdd) time(hhmmss) pid level component: message
# Example:
# 081109 204005 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.73.220:50010 is added to blk_7128370237687728475 size 67108864
#
# HDFS is not BGL, so some columns need a stand-in:
#   node      -> the first ip address in the message (the DataNode it talks about), else "unknown"
#   rack      -> first two parts of that ip (10.251). HDFS logs have no rack, this is a network group.
#   midplane  -> first three parts of that ip (10.251.73), a smaller group inside the "rack"
#   label     -> "-" for every line. Loghub labels HDFS per BLOCK, not per line
#                (anomaly_label.csv in the full HDFS_v1 download). Pass block_labels to use them.
#   level     -> HDFS writes WARN, BGL writes WARNING. We rename it so both use the same words.

import re

import pandas as pd
from src.common import schemas as S

# date, time, pid, level, component, message. The component ends at the first ": ".
LINE_PATTERN = re.compile(r"^(\d{6}) (\d{6}) (\d+) ([A-Z]+) ([^\s:]+): ?(.*)$")
IP_PATTERN = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")
BLOCK_PATTERN = re.compile(r"blk_-?\d+")

# HDFS level words -> the words BGL (and schemas.SEVERE_LEVELS) use.
LEVEL_NAMES = {"WARN": "WARNING"}


def parse_lines(lines, block_labels=None):
    """Turn a list of raw HDFS lines into a DataFrame. Returns (dataframe, number_of_bad_lines).

    block_labels is optional: a dict like {"blk_-123": "Anomaly", "blk_456": "Normal"}.
    When given, every line about an anomalous block gets label "Anomaly" (so is_alert is True).
    """
    rows = []
    bad = 0

    for line in lines:
        match = LINE_PATTERN.match(line.rstrip("\n"))

        # A line that does not have the 5 header parts is broken, skip it.
        if match is None:
            bad += 1
            continue

        date, time, _pid, level, component, content = match.groups()

        # node = first ip in the message, without the port. Some lines have no ip at all.
        ip = IP_PATTERN.search(content)
        node = ip.group(1) if ip else "unknown"

        # label: "-" means normal, like in BGL. Only changed when block labels are given.
        label = "-"
        if block_labels:
            block = BLOCK_PATTERN.search(content)
            if block and block_labels.get(block.group(0)) == "Anomaly":
                label = "Anomaly"

        rows.append((label, date + time, node, component, LEVEL_NAMES.get(level, level), content.strip()))

    df = pd.DataFrame(
        rows,
        columns=[S.COL_LABEL, "raw_time", S.COL_NODE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT],
    )

    # "081109" + "204005" -> 2008-11-09 20:40:05. A time that cannot be read becomes NaT.
    # Stored in whole seconds, the same type the BGL adapter gives.
    df[S.COL_TIMESTAMP] = pd.to_datetime(df["raw_time"], format="%y%m%d%H%M%S",
                                         errors="coerce").astype("datetime64[s]")

    # Drop rows whose time could not be read, and count them as bad (same as the BGL adapter).
    missing_time = df[S.COL_TIMESTAMP].isna()
    bad += int(missing_time.sum())
    df = df[~missing_time].drop(columns="raw_time")

    # Same meaning as BGL: anything that is not "-" is an alert. Used only for validation.
    df[S.COL_IS_ALERT] = df[S.COL_LABEL] != "-"

    # rack and midplane from the ip: 10.251.73.220 -> rack 10.251, midplane 10.251.73.
    # Plain python on strings, so it also works when no line in the batch has an ip.
    parts = df[S.COL_NODE].map(lambda n: n.split(".") if n != "unknown" else None)
    df[S.COL_RACK] = parts.map(lambda p: ".".join(p[:2]) if p else "unknown")
    df[S.COL_MIDPLANE] = parts.map(lambda p: ".".join(p[:3]) if p else "unknown")

    # Return columns in the same fixed order as the BGL adapter.
    cols = [S.COL_LABEL, S.COL_IS_ALERT, S.COL_TIMESTAMP, S.COL_NODE, S.COL_RACK,
            S.COL_MIDPLANE, S.COL_COMPONENT, S.COL_LEVEL, S.COL_CONTENT]
    return df[cols].reset_index(drop=True), bad
