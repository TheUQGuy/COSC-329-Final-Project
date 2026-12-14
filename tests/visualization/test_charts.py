"""Tests for src/visualization/charts.py: bars, box plots, curves and feature panels."""
import pandas as pd
import pytest

from visualization import charts

PER_MODE = (charts.plot_metric_bars, charts.plot_fold_distributions, charts.plot_trial_stability,
            charts.plot_roc_curves, charts.plot_pr_curves, charts.plot_top_features)


@pytest.mark.parametrize("fn", PER_MODE, ids=lambda f: f.__name__)
def test_each_chart_writes_a_png_with_its_usual_name(results_dir, fn):
    """Every chart keeps the file name it had before the restyle, so links in the write-up still work."""
    path = fn(results_dir, "drop")
    assert path.suffix == ".png" and path.name.endswith("_drop.png")
    assert path.stat().st_size > 1000


def test_drop_vs_keep_needs_both_tables(results_dir, tmp_path):
    """The comparison is drawn only when both tables have results."""
    assert charts.plot_drop_vs_keep(results_dir).name == "drop_vs_keep.png"
    assert charts.plot_drop_vs_keep(tmp_path) is None


@pytest.mark.parametrize("fn", PER_MODE, ids=lambda f: f.__name__)
def test_charts_skip_missing_results(tmp_path, fn):
    """With no results a chart returns None instead of crashing, so figures can be drawn mid-run."""
    assert fn(tmp_path, "drop") is None


def test_feature_panels_take_the_largest_effects(results_dir):
    """Each panel shows at most TOP_FEATURES rows, the largest absolute effects, from each model's own file."""
    panels = {m: df for m, _, df, _ in charts._feature_panels(results_dir, "drop")}
    assert set(panels) == {"logreg", "nb"}
    coefs = pd.read_csv(results_dir / "logreg_drop_coefficients.csv")
    top = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index).head(charts.TOP_FEATURES)
    assert panels["logreg"]["feature"].tolist() == top["feature"].tolist()
