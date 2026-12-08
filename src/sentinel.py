import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import pyarrow as pa
import pyarrow.parquet as pq
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

# label epoch date node full_timestamp node type component level message
LINE_RE = re.compile(
    r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\d{4}\.\d{2}\.\d{2}) (?P<node>\S+) "
    r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) (?P<node2>\S+) (?P<type>\S+) "
    r"(?P<component>\S+) (?P<level>\S+)(?: (?P<message>.*))?$"
)
TS_FMT = "%Y-%m-%d-%H.%M.%S.%f"
ERROR_LEVELS = ["FATAL", "ERROR", "SEVERE", "FAILURE"]
LEVELS = ["INFO", "WARNING"] + ERROR_LEVELS
WINDOW = "5min"
TRAIN_FRACTION = 0.6
CHUNK = 250_000

# the masking rules from the drain3.ini that ships with Drain3
DRAIN_MASKS = [
    (r"((?<=[^A-Za-z0-9])|^)(([0-9a-f]{2,}:){3,}([0-9a-f]{2,}))((?=[^A-Za-z0-9])|$)", "ID"),
    (r"((?<=[^A-Za-z0-9])|^)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})((?=[^A-Za-z0-9])|$)", "IP"),
    (r"((?<=[^A-Za-z0-9])|^)([0-9a-f]{6,} ?){3,}((?=[^A-Za-z0-9])|$)", "SEQ"),
    (r"((?<=[^A-Za-z0-9])|^)([0-9A-F]{4} ?){4,}((?=[^A-Za-z0-9])|$)", "SEQ"),
    (r"((?<=[^A-Za-z0-9])|^)(0x[a-f0-9A-F]+)((?=[^A-Za-z0-9])|$)", "HEX"),
    (r"((?<=[^A-Za-z0-9])|^)([\-\+]?\d+)((?=[^A-Za-z0-9])|$)", "NUM"),
]


def run_label(lines_read, full):
    return f"full file, {lines_read:,} lines" if full else f"first {lines_read:,} lines"


def save_parquet(df, path, lines_read):
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"lines_read"] = str(lines_read).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


def evidence_ids(line_nos):
    return "L-" + pd.Series(line_nos).astype(str).str.zfill(8).values


def fetch_lines(path, line_nos):
    want = {int(x) for x in line_nos}
    found = {}
    if not want:
        return found
    last = max(want)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if n in want:
                found[n] = line.rstrip("\r\n")
            if n >= last:
                break
    return found


def _frame(rows):
    c = pd.DataFrame(rows, columns=["line_no", "label", "ts", "node", "type", "component", "level", "message", "raw"])
    c["timestamp"] = pd.to_datetime(c["ts"], format=TS_FMT, errors="coerce")
    # some lines have no type field ("... KERNEL FATAL Kill job ..."), so every field after it is shifted by one
    odd = ~c["level"].isin(LEVELS)
    fix = odd & c["component"].isin(LEVELS)
    c.loc[fix, "message"] = (c.loc[fix, "level"] + " " + c.loc[fix, "message"]).str.strip()
    c.loc[fix, "level"] = c.loc[fix, "component"]
    c.loc[fix, "component"] = c.loc[fix, "type"]
    c.loc[fix, "type"] = "MISSING"
    c["repaired"] = fix
    bad_ts, bad_lvl = c["timestamp"].isna(), odd & ~fix
    q = pd.concat([pd.DataFrame({"line_no": c.loc[bad_ts, "line_no"], "reason": "bad_timestamp", "raw": c.loc[bad_ts, "raw"]}),
                   pd.DataFrame({"line_no": c.loc[bad_lvl & ~bad_ts, "line_no"], "reason": "fields_shifted_or_corrupt",
                                 "raw": c.loc[bad_lvl & ~bad_ts, "raw"]})])
    c = c[~bad_ts & ~bad_lvl].drop(columns=["ts", "raw"])
    for col in ["label", "node", "type", "component", "level"]:
        c[col] = c[col].astype("category")
    return c, q


def parse_logs(path, max_lines=None):
    parts, quars, rows, bad = [], [], [], []
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(itertools.islice(f, max_lines), 1):
            line = line.rstrip("\r\n")
            m = LINE_RE.match(line)
            if m:
                rows.append((n, m["label"], m["ts"], m["node"], m["type"], m["component"],
                             m["level"], m["message"] or "", line))
            else:
                bad.append((n, "regex_mismatch", line))
            if len(rows) >= CHUNK:
                c, q = _frame(rows)
                parts.append(c)
                quars.append(q)
                rows = []
    if rows:
        c, q = _frame(rows)
        parts.append(c)
        quars.append(q)
    df = pd.concat(parts, ignore_index=True)
    for col in ["label", "node", "type", "component", "level"]:
        df[col] = df[col].astype("category")
    quars.append(pd.DataFrame(bad, columns=["line_no", "reason", "raw"]))
    quar = pd.concat(quars, ignore_index=True).sort_values("line_no").reset_index(drop=True)
    quar.insert(0, "evidence_id", evidence_ids(quar["line_no"]))
    df.insert(0, "evidence_id", evidence_ids(df["line_no"]))
    return df, quar, n


def make_miner():
    cfg = TemplateMinerConfig()
    cfg.masking_instructions = [MaskingInstruction(p, m) for p, m in DRAIN_MASKS]
    cfg.profiling_enabled = False
    return TemplateMiner(config=cfg)


def mine_templates(df):
    # identical messages always land in the same cluster, so each distinct message is fed once, in file order
    miner = make_miner()
    ids = {msg: miner.add_log_message(msg)["cluster_id"] for msg in pd.unique(df["message"].values)}
    df["template_id"] = df["message"].map(ids).astype("int32")
    text = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    df["template"] = df["template_id"].map(text).astype("category")
    cat = (df.groupby("template_id", observed=True)
             .agg(count=("line_no", "size"), first_seen=("timestamp", "min"), last_seen=("timestamp", "max"))
             .reset_index())
    cat.insert(1, "template", cat["template_id"].map(text))
    return df, cat.sort_values("count", ascending=False).reset_index(drop=True)


def train_end(df):
    t0, t1 = df["timestamp"].min(), df["timestamp"].max()
    return t0 + (t1 - t0) * TRAIN_FRACTION


def build_windows(df):
    w = df["timestamp"].dt.floor(WINDOW)
    g = pd.DataFrame({"w": w, "err": df["level"].isin(ERROR_LEVELS).values,
                      "fatal": (df["level"] == "FATAL").values, "tid": df["template_id"].values})
    agg = g.groupby("w").agg(total=("err", "size"), errors=("err", "sum"), fatal=("fatal", "sum"),
                             unique_templates=("tid", "nunique"))
    new = g.groupby("tid")["w"].min().value_counts()
    idx = pd.date_range(w.min(), w.max(), freq=WINDOW)
    win = agg.reindex(idx, fill_value=0)
    win["new_templates"] = new.reindex(idx, fill_value=0).values
    win = win.astype("int64")
    win["error_rate"] = np.where(win["total"] > 0, win["errors"] / win["total"].clip(lower=1), 0.0)
    win.index.name = "window_start"
    win = win.reset_index()
    win.insert(1, "window_end", win["window_start"] + pd.Timedelta(WINDOW))
    win["split"] = np.where(win["window_start"] < train_end(df), "train", "test")
    return win[["window_start", "window_end", "total", "errors", "error_rate", "unique_templates",
                "new_templates", "fatal", "split"]]


def _counts(s):
    return {str(k): int(v) for k, v in s.value_counts().items() if v > 0}


def eda(df, quar, cat, lines_read, label):
    t0, t1 = df["timestamp"].min(), df["timestamp"].max()
    err = df["level"].isin(ERROR_LEVELS)
    alert = df["label"] != "-"
    fatal = df["level"] == "FATAL"
    te = train_end(df)
    return {
        "run": label,
        "lines_read": int(lines_read),
        "parsed_lines": int(len(df)),
        "quarantined_lines": int(len(quar)),
        "quarantine_reasons": _counts(quar["reason"]) if len(quar) else {},
        "repaired_lines_missing_type": int(df["repaired"].sum()),
        "time_start": str(t0),
        "time_end": str(t1),
        "time_range_days": round((t1 - t0) / pd.Timedelta("1D"), 2),
        "train_end": str(te),
        "unique_nodes": int(df["node"].nunique()),
        "component_counts": _counts(df["component"]),
        "level_counts": _counts(df["level"]),
        "error_like_lines": int(err.sum()),
        "alert_lines": int(alert.sum()),
        "normal_lines": int((~alert).sum()),
        "alert_categories": _counts(df.loc[alert, "label"]),
        "fatal_lines": int(fatal.sum()),
        "fatal_labelled_normal": int((fatal & ~alert).sum()),
        "error_like_labelled_normal": int((err & ~alert).sum()),
        "alert_lines_not_error_like": int((alert & ~err).sum()),
        "top_error_nodes": {str(k): int(v) for k, v in
                            df.loc[err, "node"].astype(str).value_counts().head(5).items()},
        "top_templates": {str(t): int(c) for t, c in zip(cat["template"].head(5), cat["count"].head(5))},
        "templates": int(len(cat)),
        "compression_lines_per_template": round(len(df) / max(len(cat), 1), 1),
    }


def charts(df, cat, out, label):
    out = Path(out)
    files = {}
    err = df["level"].isin(ERROR_LEVELS)
    hourly = pd.DataFrame({
        "all lines": df.set_index("timestamp").resample("1h").size(),
        "error-like lines": df.loc[err].set_index("timestamp").resample("1h").size(),
    }).fillna(0).reset_index().melt(id_vars="timestamp", var_name="series", value_name="lines")
    figs = {
        "volume_hourly": px.line(hourly, x="timestamp", y="lines", color="series",
                                 title=f"Log volume per hour ({label})"),
        "level_counts": px.bar(df["level"].value_counts().rename_axis("level").reset_index(name="lines"),
                               x="level", y="lines", log_y=True, text="lines",
                               title=f"Lines per level, log scale ({label})"),
        "top_templates": px.bar(cat.head(10).assign(template=lambda d: d["template"].str.slice(0, 70))
                                .iloc[::-1], x="count", y="template", orientation="h",
                                title=f"Top 10 Drain3 templates ({label})"),
        "top_error_nodes": px.bar(df.loc[err, "node"].value_counts().head(10).rename_axis("node")
                                  .reset_index(name="error-like lines").iloc[::-1],
                                  x="error-like lines", y="node", orientation="h",
                                  title=f"Top 10 nodes by FATAL/ERROR/SEVERE/FAILURE lines ({label})"),
    }
    for name, fig in figs.items():
        path = out / f"chart_{name}.html"
        fig.update_layout(height=460, margin=dict(l=10, r=10, t=50, b=10))
        fig.write_html(path, include_plotlyjs="cdn")
        fig.write_json(path.with_suffix(".json"))
        files[name] = str(path)
    return files


def run(path, max_lines, full, out="outputs"):
    out = Path(out)
    out.mkdir(exist_ok=True)
    df, quar, n = parse_logs(path, None if full else max_lines)
    label = run_label(n, full)
    df, cat = mine_templates(df)
    win = build_windows(df)
    stats = eda(df, quar, cat, n, label)
    stats["windows"] = int(len(win))
    stats["empty_windows"] = int((win["total"] == 0).sum())
    stats["train_windows"] = int((win["split"] == "train").sum())
    stats["test_windows"] = int((win["split"] == "test").sum())
    stats["charts"] = charts(df, cat, out, label)
    files = {
        "structured_logs": out / "structured_logs.parquet",
        "quarantine": out / "quarantine.parquet",
        "template_catalog": out / "template_catalog.parquet",
        "windows": out / "windows.parquet",
        "eda": out / "eda.json",
    }
    keep = ["evidence_id", "line_no", "timestamp", "node", "type", "component", "level", "message",
            "template_id", "template", "label"]
    save_parquet(df[keep], files["structured_logs"], n)
    save_parquet(quar, files["quarantine"], n)
    save_parquet(cat, files["template_catalog"], n)
    save_parquet(win, files["windows"], n)
    files["eda"].write_text(json.dumps(stats, indent=2))
    return {"lines_read": n, "label": label, "full": full, "data_path": str(path),
            "files": {k: str(v) for k, v in files.items()}, "eda": stats}
