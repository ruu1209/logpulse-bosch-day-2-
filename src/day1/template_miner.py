# src/day1/template_miner.py
# Part of the Reader agent: groups similar log messages into templates using Drain3.
# Example: "ciod: Error reading message prefix on CioStream socket to <IP>"
# becomes one template, no matter which ip it was.
#
# Speed trick: after regex cleaning, millions of lines collapse into far fewer
# UNIQUE messages. We run Drain3 on the unique ones only, then map back to every row.

import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S

log = get_logger("drain3")


def build_miner(cfg) -> TemplateMiner:
    """Create a Drain3 miner using the settings from config.yaml."""
    conf = TemplateMinerConfig()                       # blank config, no ini file needed
    conf.drain_depth = cfg["template_mining"]["depth"]
    conf.drain_sim_th = cfg["template_mining"]["sim_th"]
    conf.drain_max_children = cfg["template_mining"]["max_children"]
    conf.profiling_enabled = False                     # we do not need Drain3's profiler
    return TemplateMiner(persistence_handler=None, config=conf)


def run_template_miner(cfg=None) -> dict:
    """Mine templates, save the catalog, and add template_id to parsed.parquet."""
    cfg = cfg or load_config()
    parsed_path = cfg["paths"]["parsed"]
    start = time.time()

    # 1) Load the parsed data. If we are re-running, drop the old template_id first.
    table = pq.read_table(parsed_path)
    if S.COL_TEMPLATE_ID in table.column_names:
        table = table.drop([S.COL_TEMPLATE_ID])

    # 2) Find the unique cleaned messages and how often each one appears.
    messages = table[S.COL_CLEAN].to_pandas().fillna("")
    codes, uniques = pd.factorize(messages)            # codes[i] = which unique message row i has
    counts = np.bincount(codes, minlength=len(uniques))
    log.info(f"{len(messages):,} lines -> {len(uniques):,} unique cleaned messages")

    # 3) Feed unique messages to Drain3, most frequent first,
    #    so the common patterns shape the templates.
    miner = build_miner(cfg)
    template_of_unique = np.zeros(len(uniques), dtype=np.int32)
    example = {}                                       # template_id -> most common example message
    for u in tqdm(np.argsort(-counts), unit="msg"):
        text = uniques[u] or "<EMPTY>"                 # Drain3 dislikes empty text
        cluster_id = miner.add_log_message(text)["cluster_id"]
        template_of_unique[u] = cluster_id
        example.setdefault(cluster_id, text)

    # 4) Templates can generalise while mining, so read the FINAL text only now.
    final_template = {c.cluster_id: c.get_template() for c in miner.drain.clusters}

    # 5) Map every row to its template id, and count lines per template.
    row_template_ids = template_of_unique[codes]
    lines_per_template = np.bincount(row_template_ids)
    unique_per_template = np.bincount(template_of_unique)

    # 6) Save the template catalog, biggest templates first.
    catalog = []
    for tid in sorted(final_template, key=lambda t: -lines_per_template[t]):
        catalog.append({
            "template_id": int(tid),
            "template": final_template[tid],
            "line_count": int(lines_per_template[tid]),
            "unique_messages": int(unique_per_template[tid]),
            "example": example[tid],
        })
    with open(cfg["paths"]["templates"], "w", encoding="utf-8") as f:
        json.dump({"total_lines": int(len(messages)), "total_templates": len(catalog),
                   "templates": catalog}, f, indent=2)

    # 7) Add template_id to parsed.parquet. Write to a temp file first, then swap,
    #    so a crash can never leave a half written parsed file.
    table = table.append_column(S.COL_TEMPLATE_ID, pa.array(row_template_ids))
    tmp_path = parsed_path.with_suffix(".tmp")
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, parsed_path)

    summary = {
        "agent": "template_miner",
        "lines": int(len(messages)),
        "unique_messages": int(len(uniques)),
        "templates_found": len(catalog),
        "seconds": round(time.time() - start, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_template_miner()
