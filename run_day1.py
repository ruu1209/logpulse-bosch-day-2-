import argparse
import time

from src import pathologist
from src.graph import run_flow


def judges_block(title, rows):
    print(f"\n==== NUMBERS FOR THE JUDGES: {title} ====")
    for k, v in rows:
        print(f"  {k}: {v}")
    print("=" * 60)


def stage_a_numbers(s):
    e = s["eda"]
    return [
        ("Run", e["run"]),
        ("Lines read", f"{e['lines_read']:,}"),
        ("Parsed / quarantined", f"{e['parsed_lines']:,} / {e['quarantined_lines']:,} {e['quarantine_reasons']}"),
        ("Parsed lines repaired (missing type field)", f"{e['repaired_lines_missing_type']:,}"),
        ("Time range", f"{e['time_start']} -> {e['time_end']} ({e['time_range_days']} days)"),
        ("Train/test split at", f"{e['train_end']} (first 60% of time = train)"),
        ("Unique nodes", f"{e['unique_nodes']:,}"),
        ("Components", e["component_counts"]),
        ("Levels", e["level_counts"]),
        ("Error-like lines (FATAL/ERROR/SEVERE/FAILURE)", f"{e['error_like_lines']:,}"),
        ("Alert / normal lines (labels, evaluation only)", f"{e['alert_lines']:,} / {e['normal_lines']:,}"),
        ("Alert categories", e["alert_categories"]),
        ("FATAL lines / FATAL labelled normal", f"{e['fatal_lines']:,} / {e['fatal_labelled_normal']:,}"),
        ("Error-like lines labelled normal", f"{e['error_like_labelled_normal']:,}"),
        ("Alert lines that are NOT error-like", f"{e['alert_lines_not_error_like']:,}"),
        ("Drain3 templates", f"{e['templates']:,}"),
        ("Compression (lines per template)", e["compression_lines_per_template"]),
        ("5-min windows (empty) / train / test",
         f"{e['windows']:,} ({e['empty_windows']:,}) / {e['train_windows']:,} / {e['test_windows']:,}"),
    ]


def stage_b_numbers(p):
    ev = p["evaluation"]
    es = ev["early_signals"]
    rows = [
        ("Run", ev["run"]),
        ("z-score threshold / IF threshold (p99 of train scores)", f"{ev['z_threshold']} / {ev['iforest_threshold_p99_train']}"),
        ("Candidate windows (either detector, all periods)", ev["candidates"]),
        ("Skeptic verdicts, all periods", ev["verdicts_all"]),
        ("Skeptic verdicts, test period", ev["verdicts_test"]),
        ("Test period", f"{ev['test_days']} days, {ev['test_windows']:,} windows, "
                        f"{ev['abnormal_test_windows']:,} with alert lines ({ev['abnormal_share']:.1%})"),
    ]
    for name, m in ev["window_level"].items():
        rows.append((f"[test windows] {name}",
                     f"P={m['precision']} R={m['recall']} F1={m['f1']} alarms={m['alarms']} "
                     f"FP={m['false_positives']} FP/day={m['false_alarms_per_day']}"))
    el = ev["episode_level"]
    rows.append(("Test alert episodes (60-min gap rule)", el["test_episodes"]))
    for name in ["CONFIRM or WATCH", "CONFIRM"]:
        m = el[name]
        rows.append((f"[episodes] {name} alarm in 60 min before start",
                     f"{m['episodes_with_alarm_in_60min_before']}/{el['test_episodes']} ({m['share']:.1%}), "
                     f"median lead {m['median_lead_minutes']} min; chance at random time {m['chance_share_random_time']:.1%}; "
                     f"alarm during episode {m['episodes_with_alarm_during_episode']}"))
    rows.append(("Early signals: training episodes / pre-window hours / other hours",
                 f"{es['train_episodes']} / {es['pre_window_hours']} / {es['other_train_hours']}"))
    for ranking in ["by_ratio", "by_episode_coverage"]:
        for i, s in enumerate([s for s in p["top_signals"] if s["ranking"] == ranking], 1):
            rows.append((f"Signal {ranking} {i}",
                         f"x{s['ratio']} | before={s['pre_count']} other={s['other_count']} | "
                         f"{s['episodes_with_signal']}/{s['episodes_total']} episodes | {s['template'][:90]}"))
    for i, a in enumerate(p["top_confirmed"], 1):
        rows.append((f"Top CONFIRM {i}", f"{a['time_start']} observed={a['observed']} baseline={a['baseline']} "
                                         f"z={a['z_score']} iforest={a['iforest_score']} {a['evidence_ids']}"))
    return rows


def main():
    ap = argparse.ArgumentParser(description="LogPulse Day 1: BGL exploration and early warnings")
    ap.add_argument("--data", default="data/raw/BGL.log")
    ap.add_argument("--max-lines", type=int, default=500_000)
    ap.add_argument("--full", action="store_true", help="read the whole file")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--z-threshold", type=float, default=pathologist.Z_THRESHOLD)
    args = ap.parse_args()

    t = time.time()
    config = {"data": args.data, "max_lines": args.max_lines, "full": args.full, "out": args.out,
              "z_threshold": args.z_threshold}
    final = run_flow(config)
    if final.get("sentinel"):
        judges_block("Stage A (Sentinel: parsing, templates, windows, EDA)", stage_a_numbers(final["sentinel"]))
    if final.get("pathologist"):
        judges_block("Stage B (Pathologist: detectors, Skeptic, early signals, evaluation)",
                     stage_b_numbers(final["pathologist"]))
    rows = [("Run", (final.get("sentinel") or {}).get("label")), ("Route taken", final.get("route"))]
    rows += [(f"Agent {k}", f"{a['status']} in {a['runtime_s']} s" + (f" ERROR {a['error']}" if a.get("error") else ""))
             for k, a in final["agents"].items()]
    rows += [("Report files", final.get("findings")), ("Total runtime", f"{time.time() - t:.1f} s")]
    judges_block("Stage C (LangGraph flow and report)", rows)


if __name__ == "__main__":
    main()
