# src/day1/reader_agent.py
# Agent 1: the READER (sentinel).
# Reads the raw log in chunks, parses it, cleans the messages with regex,
# and writes everything into one parquet file (parsed.parquet).
# Template grouping (Drain3) and meaning merge (MiniLM + DBSCAN) are the next files.

import time
from itertools import islice

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S
from src.adapters.bgl_adapter import parse_lines

log = get_logger("reader")

# Regex rules that remove the parts of a message that change every time
# but do not change the meaning. Order matters, node ids go first.
CLEAN_RULES = [
    (r"\bR\d+-M\d+(?:-[A-Z0-9]+)*(?::[A-Z0-9]+(?:-[A-Z0-9]+)*)?", "<NODE>"),  # R02-M1-N0-C:J12-U11
    (r"0x[0-9a-fA-F]+", "<HEX>"),                                              # memory addresses
    (r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>"),                         # ip addresses
    (r"\b\d+(?:\.\d+)?\b", "<NUM>"),                                           # any remaining number
    (r"\s+", " "),                                                             # collapse extra spaces
]


def clean_messages(series: pd.Series) -> pd.Series:
    """Apply every regex rule to a column of messages."""
    for pattern, replacement in CLEAN_RULES:
        series = series.str.replace(pattern, replacement, regex=True)
    return series.str.strip()


def read_chunks(path, chunk_size, max_lines):
    """Yield the file in chunks of raw lines so memory stays low."""
    # errors="replace" stops the run from crashing on odd characters in the file.
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        total = 0
        while True:
            # How many lines to take now. Respect max_lines if it is set.
            want = chunk_size if max_lines is None else min(chunk_size, max_lines - total)
            if want <= 0:
                break
            lines = list(islice(f, want))
            if not lines:  # end of file
                break
            total += len(lines)
            yield lines


def run_reader(cfg=None) -> dict:
    """Run the Reader end to end and return a small summary of what it did."""
    cfg = cfg or load_config()
    raw_path = cfg["paths"]["raw_log"]
    out_path = cfg["paths"]["parsed"]

    if not raw_path.exists():
        raise FileNotFoundError(f"Put BGL.log here first: {raw_path}")

    start = time.time()
    writer = None                 # parquet writer, created when the first chunk arrives
    lines_read = lines_bad = alert_lines = parsed_rows = 0
    first_ts = last_ts = None

    log.info(f"Reading {raw_path.name} in chunks of {cfg['reader']['chunk_size']}")

    try:
        for lines in tqdm(read_chunks(raw_path, cfg["reader"]["chunk_size"],
                                      cfg["reader"]["max_lines"]), unit="chunk"):
            lines_read += len(lines)

            # 1) split each raw line into fields
            df, bad = parse_lines(lines)
            lines_bad += bad
            if df.empty:
                continue

            # 2) clean the message text with regex
            df[S.COL_CLEAN] = clean_messages(df[S.COL_CONTENT])

            # 3) keep running totals for the summary
            parsed_rows += len(df)
            alert_lines += int(df[S.COL_IS_ALERT].sum())
            lo, hi = df[S.COL_TIMESTAMP].min(), df[S.COL_TIMESTAMP].max()
            first_ts = lo if first_ts is None else min(first_ts, lo)
            last_ts = hi if last_ts is None else max(last_ts, hi)

            # 4) append this chunk to the parquet file (no need to hold everything in memory)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    summary = {
        "agent": "reader",
        "lines_read": lines_read,
        "rows_parsed": parsed_rows,
        "lines_bad": lines_bad,
        "alert_lines": alert_lines,
        "first_timestamp": str(first_ts),
        "last_timestamp": str(last_ts),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_reader()
