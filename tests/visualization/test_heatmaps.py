"""Tests for src/visualization/heatmaps.py: the cubehelix heatmaps."""
import numpy as np
import pandas as pd
import pytest

from visualization import heatmaps


@pytest.mark.parametrize("fn, name", [
    (heatmaps.plot_score_heatmap, "scores_drop.png"),
    (heatmaps.plot_fold_heatmap, "fold_heatmap_drop.png"),
    (heatmaps.plot_win_share, "winshare_drop.png"),
    (heatmaps.plot_confusion_matrices, "confusion_drop.png"),
], ids=lambda v: getattr(v, "__name__", v))
def test_each_heatmap_writes_its_png(results_dir, fn, name):
    """Each heatmap is drawn from the saved results under its documented file name."""
    path = fn(results_dir, "drop")
    assert path.name == name and path.stat().st_size > 1000


def test_heatmaps_skip_missing_results(tmp_path):
    """With no results every heatmap returns None, so figures can be drawn mid-run."""
    for fn in (heatmaps.plot_score_heatmap, heatmaps.plot_fold_heatmap,
               heatmaps.plot_win_share, heatmaps.plot_confusion_matrices):
        assert fn(tmp_path, "drop") is None
    assert heatmaps.plot_feature_correlations(tmp_path, "drop", processed_dir=tmp_path) is None


def test_win_share_matches_the_folds(results_dir):
    """Cell (a, b) is the share of paired folds where a beat b, and the two halves add up to at most 1
    (ties count for neither)."""
    share = heatmaps.win_share_matrix(results_dir, "drop")
    a = pd.read_csv(results_dir / "logreg_drop_folds.csv")["roc_auc"]
    b = pd.read_csv(results_dir / "nb_drop_folds.csv")["roc_auc"]
    assert share.loc["logreg", "nb"] == pytest.approx(((a - b) > 0).mean())
    assert share.loc["logreg", "nb"] + share.loc["nb", "logreg"] <= 1 + 1e-9
    assert np.isnan(share.loc["nb", "nb"])


def test_confusion_uses_the_right_cut_off():
    """Probabilities are cut at 0.5; SVM decision values at 0, its natural boundary."""
    proba = pd.DataFrame({"score": [0.4, 0.6], "score_type": "predict_proba"})
    decision = pd.DataFrame({"score": [-0.2, 0.1], "score_type": "decision_function"})
    assert heatmaps._predicted_at_risk(proba).tolist() == [0, 1]
    assert heatmaps._predicted_at_risk(decision).tolist() == [0, 1]


def test_feature_correlations_are_spearman_on_numeric_columns(processed_dir, results_dir):
    """The correlation matrix covers numeric features only, is symmetric with 1s on the diagonal,
    and the heatmap is saved as correlations_<mode>.png."""
    corr = heatmaps.feature_correlations("drop", processed_dir)
    assert corr.shape[0] == corr.shape[1] > 3
    assert np.allclose(np.diag(corr), 1)
    assert np.allclose(corr.fillna(0), corr.fillna(0).T)
    path = heatmaps.plot_feature_correlations(results_dir, "drop", processed_dir)
    assert path.name == "correlations_drop.png"
