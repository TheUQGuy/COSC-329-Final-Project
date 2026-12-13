"""Save an experiment's scores and settings to results/.

    save_results()   <name>_folds.csv, <name>_summary.csv, <name>_config.json

(Named reporting, not results, so it can't be confused with the results/ folder.)
"""
import json
from pathlib import Path

import pandas as pd

from pipeline import config


def save_results(name: str, folds: pd.DataFrame, summary: pd.DataFrame, settings: dict,
                 results_dir: Path | None = None) -> dict:
    """Write <name>_folds.csv, <name>_summary.csv and <name>_config.json.

    The config file records the settings that produced the numbers, so a result
    can always be traced back and reproduced. Returns the three paths.
    """
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{name}_{k}.{ext}" for k, ext in
             [("folds", "csv"), ("summary", "csv"), ("config", "json")]}
    folds.to_csv(paths["folds"], index=False)
    summary.to_csv(paths["summary"])
    paths["config"].write_text(json.dumps(settings, indent=2, default=str))
    return paths
