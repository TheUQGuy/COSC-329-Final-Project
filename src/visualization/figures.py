"""make_all_figures(): the one call that draws every table and figure.

    python src/visualization/figures.py     # or: python scripts/run_all.py --figures-only

The main pipeline (scripts/run_all.py) imports it as
`from visualization import make_all_figures`. Output goes to results/figures/.
"""
from __future__ import annotations

from pathlib import Path

from visualization import charts, heatmaps, tables
from visualization.loading import figures_dir, load_summaries

PER_MODE = (
    charts.plot_metric_bars, charts.plot_fold_distributions, charts.plot_trial_stability,
    charts.plot_roc_curves, charts.plot_pr_curves, charts.plot_top_features,
    heatmaps.plot_score_heatmap, heatmaps.plot_fold_heatmap, heatmaps.plot_win_share,
    heatmaps.plot_confusion_matrices,
)


def make_all_figures(results_dir: Path | None = None, processed_dir: Path | None = None) -> list:
    """Draw every table and figure the available results allow; return the paths written.

    processed_dir is only needed for the feature-correlation heatmaps; if the feature
    tables aren't there, those are skipped.
    """
    out = figures_dir(results_dir)
    written = []
    if not tables.summary_table(results_dir).empty:
        written += [out / "summary_table.csv", out / "summary_table.md"]
    if not tables.paired_comparison(results_dir).empty:
        written.append(out / "model_comparison.csv")
    summaries = load_summaries(results_dir)
    for mode in sorted(summaries["mode"].unique()):
        for fn in PER_MODE:
            written.append(fn(results_dir, mode))
        written.append(heatmaps.plot_feature_correlations(results_dir, mode, processed_dir))
    written.append(charts.plot_drop_vs_keep(results_dir))
    return [p for p in written if p]


if __name__ == "__main__":
    paths = make_all_figures()
    print(f"Wrote {len(paths)} files to {figures_dir()}")
