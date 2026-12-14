"""Tests for src/visualization/figures.py: the single entry point the pipeline imports."""
from visualization import make_all_figures


def test_package_exposes_the_entry_point():
    """run_all.py imports make_all_figures straight from the visualization package."""
    import visualization
    assert visualization.make_all_figures is make_all_figures


def test_make_all_figures_writes_every_figure(results_dir, processed_dir):
    """With results for both tables, every chart and heatmap is drawn as a non-empty PNG,
    with the old file names kept and the new heatmaps added."""
    written = {p.name for p in make_all_figures(results_dir, processed_dir)}
    for mode in ("drop", "keep"):
        for kind in ("metrics", "folds", "trials", "roc", "pr", "features",
                     "scores", "fold_heatmap", "winshare", "confusion", "correlations"):
            assert f"{kind}_{mode}.png" in written
    assert {"drop_vs_keep.png", "summary_table.md", "summary_table.csv", "model_comparison.csv"} <= written
    for name in (n for n in written if n.endswith(".png")):
        assert (results_dir / "figures" / name).stat().st_size > 1000


def test_make_all_figures_with_no_results_draws_nothing(tmp_path):
    """An empty results folder means no files and no crash."""
    assert make_all_figures(tmp_path, tmp_path) == []
