# src/common/config.py
# Loads config/config.yaml once and gives every other file the same settings.

#
# Quick test mode: set the environment variable LOGPULSE_TEST_LINES to a number, e.g.
#   PowerShell:  $env:LOGPULSE_TEST_LINES = "100000"; python -m src.day1.run_day1
#   Git Bash:    LOGPULSE_TEST_LINES=100000 python -m src.day1.run_day1
# Only that many lines are read, and every output goes to data/processed_test/ instead,
# so a test run never overwrites the full results in data/processed/.

import os
from pathlib import Path
import yaml

# BSGWin/ folder. This file is BSGWin/src/common/config.py, so go up 2 levels.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Location of the settings file.
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

# Name of the environment variable that switches on test mode.
TEST_ENV = "LOGPULSE_TEST_LINES"


def load_config() -> dict:
    """Read config.yaml and return it as a dictionary."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    test_lines = os.environ.get(TEST_ENV)        # None when test mode is off
    if test_lines:
        cfg["reader"]["max_lines"] = int(test_lines)

    # The paths in the YAML are relative (data/raw/BGL.log).
    # Turn each one into a full path so the code works from any folder.
    for key, value in cfg["paths"].items():
        if test_lines and value.startswith("data/processed"):
            value = value.replace("data/processed", "data/processed_test", 1)
        cfg["paths"][key] = PROJECT_ROOT / value

    # Make sure the output folder exists before any agent tries to write to it.
    cfg["paths"]["processed_dir"].mkdir(parents=True, exist_ok=True)

    return cfg
