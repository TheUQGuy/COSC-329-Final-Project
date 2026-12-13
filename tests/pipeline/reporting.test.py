"""Tests for src/reporting.py: saving scores and settings to results/.

They run on the small synthetic feature table from fakes.py / conftest.py, so they
need no OULAD download. Each docstring says what behaviour the test protects and
why it matters for the evaluation protocol.
"""
import json

import pandas as pd
import pytest

import config
from evaluation import summarize
from reporting import save_results


# ---- save_results -----------------------------------------------------------

def test_save_results_writes_three_files(tmp_path):
    """Per-fold scores, the summary and the config are saved, so every number can be traced and reproduced."""
    folds = pd.DataFrame({"repeat": [0, 1], "fold": [0, 0], **{m: [0.5, 0.7] for m in config.METRICS}})
    paths = save_results("demo", folds, summarize(folds), {"seed": 1}, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demo_config.json", "demo_folds.csv", "demo_summary.csv"]
    assert json.loads(paths["config"].read_text()) == {"seed": 1}
    assert len(pd.read_csv(paths["folds"])) == 2
    assert pd.read_csv(paths["summary"], index_col="metric").loc["f1", "mean"] == pytest.approx(0.6)
