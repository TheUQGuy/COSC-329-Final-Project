"""Tests for src/evaluation.py: repeated stratified CV and the mean/std summary.

They run on the small synthetic feature table from fakes.py / conftest.py, so they
need no OULAD download. Each docstring says what behaviour the test protects and
why it matters for the evaluation protocol.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import config
from evaluation import run_repeated_cv, summarize
from fakes import SpyClassifier
from pipeline import make_model_pipeline


# ---- run_repeated_cv --------------------------------------------------------

def test_cv_returns_one_row_per_fold_and_repeat(Xy):
    """n_splits x n_repeats rows, numbered by repeat and fold, with all four metrics between 0 and 1."""
    X, y = Xy
    folds = run_repeated_cv(make_model_pipeline(LogisticRegression()), X, y,
                               n_splits=5, n_repeats=3, n_jobs=1)
    assert len(folds) == 15
    assert folds["repeat"].tolist() == [r for r in range(3) for _ in range(5)]
    assert folds["fold"].tolist() == list(range(5)) * 3
    for m in config.METRICS:
        assert folds[m].between(0, 1).all()


def test_cv_never_oversamples_test_folds(Xy):
    """Across every CV split, each prediction call gets exactly one real test fold (200 rows / 5 = 40)
    and every training call is balanced. This is the 'SMOTE in training, not testing' requirement."""
    X, y = Xy
    SpyClassifier.log = []
    run_repeated_cv(make_model_pipeline(SpyClassifier(max_iter=1000)), X, y,
                       n_splits=5, n_repeats=2, n_jobs=1)
    fits = [e for e in SpyClassifier.log if e[0] == "fit"]
    preds = {e[1] for e in SpyClassifier.log if e[0] == "predict"}
    assert len(fits) == 10
    assert all(c[0] == c[1] for _, _, c in fits)
    assert preds == {40}


def test_cv_is_reproducible_and_shuffles_change_with_seed(Xy):
    """The same random_state gives identical results (reproducible), a different one gives different
    folds, and the repeats within one run are not copies of each other (each trial is a new shuffle)."""
    X, y = Xy
    pipe = make_model_pipeline(LogisticRegression())
    a = run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=1, n_jobs=1)
    b = run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=1, n_jobs=1)
    c = run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=2, n_jobs=1)
    pd.testing.assert_frame_equal(a[list(config.METRICS)], b[list(config.METRICS)])
    assert not np.allclose(a["roc_auc"], c["roc_auc"])
    assert not np.allclose(a.loc[a.repeat == 0, "roc_auc"].to_numpy(), a.loc[a.repeat == 1, "roc_auc"].to_numpy())


def test_cv_learns_signal(Xy):
    """On data where clicks and scores drive the label, the full pipeline beats chance (ROC-AUC > 0.5).
    A sanity check that features, labels and folds are lined up correctly."""
    X, y = Xy
    folds = run_repeated_cv(make_model_pipeline(LogisticRegression()), X, y,
         `1`                      n_splits=5, n_repeats=2, n_jobs=1)
    assert folds["roc_auc"].mean() > 0.6


# ---- summarize --------------------------------------------------------------

def test_summarize_mean_and_std():
    """Mean and std are over all folds; std_trial_means is the spread of the per-repeat averages.
    Checked against values worked out by hand."""
    folds = pd.DataFrame({"repeat": [0, 0, 1, 1], "fold": [0, 1, 0, 1],
                          **{m: [0.2, 0.4, 0.6, 0.8] for m in config.METRICS}})
    s = summarize(folds)
    assert list(s.index) == list(config.METRICS)
    assert s.loc["f1", "mean"] == pytest.approx(0.5)
    assert s.loc["f1", "std"] == pytest.approx(np.std([0.2, 0.4, 0.6, 0.8], ddof=1))
    assert s.loc["f1", "std_trial_means"] == pytest.approx(np.std([0.3, 0.7], ddof=1))
