# src/day1/semantic_merge.py
# Part of the Reader agent: merges templates that MEAN the same thing.
# Drain3 groups by word pattern. MiniLM turns each template into a meaning vector,
# and DBSCAN groups vectors that sit close together. Result: "events".
# Note: with min_samples=1, DBSCAN can chain neighbours together, so keep eps small.

import json
import os
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer

from src.common.config import load_config
from src.common.logger import get_logger
from src.common import schemas as S

log = get_logger("merge")


def template_to_text(template: str) -> str:
    """Remove placeholders like <*> and <NUM> so only the real words get embedded."""
    text = re.sub(r"<[^>]*>", " ", template)
    text = re.sub(r"\s+", " ", text).strip()
    return text or template  # if nothing is left, use the original


def run_semantic_merge(cfg=None) -> dict:
    cfg = cfg or load_config()
    start = time.time()

    # 1) Load the template catalog written by the template miner.
    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    templates = catalog["templates"]
    texts = [template_to_text(t["template"]) for t in templates]

    # 2) Turn every template into a meaning vector (first run downloads the model).
    model = SentenceTransformer(cfg["semantic_merge"]["model_name"])
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False)

    # 3) Group close vectors. Label -1 means "no group", so give those their own id.
    labels = DBSCAN(eps=cfg["semantic_merge"]["eps"],
                    min_samples=cfg["semantic_merge"]["min_samples"],
                    metric="cosine").fit_predict(vectors)
    next_id = int(labels.max()) + 1
    for i in np.where(labels == -1)[0]:
        labels[i] = next_id
        next_id += 1

    # 4) Load parsed data and map every row: template_id -> event_id.
    table = pq.read_table(cfg["paths"]["parsed"])
    if S.COL_EVENT_ID in table.column_names:
        table = table.drop([S.COL_EVENT_ID])
    row_templates = table[S.COL_TEMPLATE_ID].to_pandas().to_numpy()
    mapping = np.zeros(int(row_templates.max()) + 1, dtype=np.int32)
    for t, label in zip(templates, labels):
        mapping[t["template_id"]] = label
        t["event_id"] = int(label)
    row_events = mapping[row_templates]

    # 5) Per event: line count, severe share, biggest member template as its name.
    is_severe = table[S.COL_LEVEL].to_pandas().isin(S.SEVERE_LEVELS).to_numpy()
    stats = pd.DataFrame({"e": row_events, "s": is_severe}).groupby("e")["s"].agg(["size", "sum"])

    events = []
    for event_id in stats.index:
        members = [t for t in templates if t["event_id"] == int(event_id)]
        biggest = max(members, key=lambda t: t["line_count"])
        events.append({
            "event_id": int(event_id),
            "representative": biggest["template"],
            "line_count": int(stats.loc[event_id, "size"]),
            "n_templates": len(members),
            "severe_share": round(float(stats.loc[event_id, "sum"] / stats.loc[event_id, "size"]), 4),
            "member_template_ids": [t["template_id"] for t in members],
        })
    events.sort(key=lambda e: -e["line_count"])

    # 6) Save the catalog with events, and add event_id to parsed.parquet (temp file then swap).
    catalog["total_events"] = len(events)
    catalog["events"] = events
    with open(cfg["paths"]["templates"], "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    table = table.append_column(S.COL_EVENT_ID, pa.array(row_events))
    tmp_path = cfg["paths"]["parsed"].with_suffix(".tmp")
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, cfg["paths"]["parsed"])

    # 7) Show the reviewer what merging actually did.
    log.info(f"BEFORE merge: {len(templates)} templates -> AFTER merge: {len(events)} events")
    merged = sorted([e for e in events if e["n_templates"] > 1], key=lambda e: -e["n_templates"])[:3]
    for e in merged:
        log.info(f"event {e['event_id']} merged {e['n_templates']} templates, e.g. {e['representative'][:80]}")

    summary = {"agent": "semantic_merge", "templates_before": len(templates),
               "events_after": len(events), "seconds": round(time.time() - start, 1)}
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    run_semantic_merge()
