"""Find and read the result files the model scripts save.

    figures_dir()      results/figures (created if needed)
    find_results()     {(model, mode): path} for every results/<model>_<mode>_<kind>.csv
    load_summaries()   every *_summary.csv as one long table
    load_folds()       every *_folds.csv as one table, one row per test fold
    load_oof()         every *_oof.csv for one table: each student's out-of-fold score

Everything returns an empty result when files are missing, so figures can be
drawn while some models are still running.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from pipeline import config
from visualization.style import ordered

_FILE = re.compile(r"^(?P<model>[a-z]+)_(?P<mode>drop|keep)_(?P<kind>[a-z_]+)\.csv$")


def figures_dir(results_dir: Path | None = None) -> Path:
    """results/figures (created if needed)."""
    out = Path(results_dir or config.RESULTS_DIR) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def find_results(results_dir: Path | None, kind: str) -> dict:
    """{(model, mode): path} for every results/<model>_<mode>_<kind>.csv."""
    found = {}
    for p in Path(results_dir or config.RESULTS_DIR).glob(f"*_{kind}.csv"):
        m = _FILE.match(p.name)
        if m and m["kind"] == kind:
            found[(m["model"], m["mode"])] = p
    return found


def _stack(results_dir, kind) -> list:
    frames = []
    for (model, mode), path in find_results(results_dir, kind).items():
        df = pd.read_csv(path)
        df.insert(0, "mode", mode)
        df.insert(0, "model", model)
        frames.append(df)
    return frames


def load_summaries(results_dir: Path | None = None) -> pd.DataFrame:
    """All *_summary.csv files as one long table: model, mode, metric, mean, std, std_trial_means."""
    frames = _stack(results_dir, "summary")
    cols = ["model", "mode", "metric", "mean", "std", "std_trial_means"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def load_folds(results_dir: Path | None = None) -> pd.DataFrame:
    """All *_folds.csv files as one table with model and mode columns (one row per fold)."""
    frames = _stack(results_dir, "folds")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_oof(results_dir: Path | None, mode: str) -> dict:
    """{model: DataFrame(y_true, score, fold, score_type)} for every model with an
    out-of-fold file for this table, in display order."""
    found = find_results(results_dir, "oof")
    return {m: pd.read_csv(found[(m, mode)]) for m in ordered(m for m, md in found if md == mode)}
