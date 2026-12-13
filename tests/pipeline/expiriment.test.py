"""Tests for src/experiment.py: the one-call experiment runner the model scripts use.

They run on the small synthetic feature table from fakes.py / conftest.py, so they
need no OULAD download. Each docstring says what behaviour the test protects and
why it matters for the evaluation protocol.
"""
import json

from sklearn.linear_model import LogisticRegression

import pipeline.config as config
from pipeline.experiment import run_experiment
from fakes import N_ROWS


# ---- run_experiment ---------------------------------------------------------

def test_run_experiment_end_to_end(features_dir, tmp_path, capsys):
    """One call loads the data, runs repeated CV, prints the summary and saves results/<name>_<mode>_*.
    This is the call each model script will make."""
    results = tmp_path / "results"
    folds, summary = run_experiment("logreg", LogisticRegression(), mode="keep", log_counts=True,
                                       n_splits=5, n_repeats=2, n_jobs=1,
                                       processed_dir=features_dir, results_dir=results)
    assert len(folds) == 10
    assert list(summary.index) == list(config.METRICS)
    assert {p.name for p in results.iterdir()} == {"logreg_keep_folds.csv", "logreg_keep_summary.csv",
                                                   "logreg_keep_config.json"}
    settings = json.loads((results / "logreg_keep_config.json").read_text())
    assert settings["log_counts"] is True and settings["n_repeats"] == 2 and settings["n_samples"] == N_ROWS
    assert "roc_auc" in capsys.readouterr().out
