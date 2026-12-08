# src/day1/run_day1.py
# Runs the whole Day 1 pipeline in order with one command, and records how long
# each agent took (the Home page shows this as "agent activity").
#
#   python -m src.day1.run_day1                  # run everything
#   python -m src.day1.run_day1 --from features  # skip the slow steps, restart from "features"

import argparse
import json
import time

from src.common.config import load_config
from src.common.logger import get_logger

log = get_logger("pipeline")


# Each step imports its own code only when it runs, so a missing library
# only breaks the step that needs it.
def _reader(cfg):
    from src.day1.reader_agent import run_reader
    return run_reader(cfg)

def _templates(cfg):
    from src.day1.template_miner import run_template_miner
    return run_template_miner(cfg)

def _merge(cfg):
    from src.day1.semantic_merge import run_semantic_merge
    return run_semantic_merge(cfg)

def _eda(cfg):
    from src.day1.eda import run_eda
    return run_eda(cfg)

def _features(cfg):
    from src.day1.features import build_features
    return build_features(cfg)

def _doctor(cfg):
    from src.day1.doctor_agent import run_doctor
    return run_doctor(cfg)

def _skeptic(cfg):
    from src.day1.skeptic_agent import run_skeptic
    return run_skeptic(cfg)

def _findings(cfg):
    from src.day1.findings import run_findings
    return run_findings(cfg)

def _validate(cfg):
    from src.evaluation.metrics import run_validation
    return run_validation(cfg)


# (short name, label shown in the UI, function)
STEPS = [
    ("reader",    "Reader: read, parse, clean",        _reader),
    ("templates", "Reader: Drain3 templates",          _templates),
    ("merge",     "Reader: MiniLM + DBSCAN merge",     _merge),
    ("eda",       "EDA: key events and metrics",       _eda),
    ("features",  "Feature builder: 5 minute windows", _features),
    ("doctor",    "Doctor: anomaly detection",         _doctor),
    ("skeptic",   "Skeptic: verification",             _skeptic),
    ("findings",  "Findings: evidence and summary",    _findings),
    ("validate",  "Validation against BGL labels",     _validate),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="from_step", default="reader",
                        choices=[s[0] for s in STEPS], help="first step to run")
    args = parser.parse_args()

    cfg = load_config()
    summary_path = cfg["paths"]["run_summary"]

    # Keep results of steps we are not re-running this time.
    done = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            done = {s["step"]: s for s in json.load(f)["steps"]}

    names = [s[0] for s in STEPS]
    for name, label, func in STEPS[names.index(args.from_step):]:
        log.info(f"=== {label} ===")
        t0 = time.time()
        result = func(cfg)
        # Keep only simple values (numbers and short text) for the UI table.
        small = {k: v for k, v in result.items()
                 if isinstance(v, (int, float, str)) and k not in ("agent", "seconds")}
        done[name] = {"step": name, "label": label,
                      "seconds": round(time.time() - t0, 1), "result": small}

    ordered = [done[n] for n in names if n in done]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"steps": ordered}, f, indent=2)
    log.info("Day 1 pipeline finished")


if __name__ == "__main__":
    main()
