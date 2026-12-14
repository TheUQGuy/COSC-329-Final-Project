"""Text tables for the write-up, saved next to the figures.

    summary_table()       mean ± std of the four metrics, every model and table (CSV + Markdown)
    paired_comparison()   fold-by-fold metric differences between every pair of models
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pipeline import config
from visualization.loading import figures_dir, load_folds, load_summaries
from visualization.style import METRIC_LABELS, MODEL_ORDER, model_label, ordered


def summary_table(results_dir: Path | None = None) -> pd.DataFrame:
    """Wide table, one row per (mode, model), each metric as 'mean ± std'. Also saved as CSV and Markdown.

    This is the table for the write-up, and the text alternative to every bar chart.
    """
    s = load_summaries(results_dir)
    if s.empty:
        return pd.DataFrame()
    s = s.assign(value=s["mean"].map("{:.3f}".format) + " ± " + s["std"].map("{:.3f}".format))
    wide = s.pivot_table(index=["mode", "model"], columns="metric", values="value", aggfunc="first")
    wide = wide[[m for m in config.METRICS if m in wide.columns]].rename(columns=METRIC_LABELS)
    wide = wide.reset_index()
    wide["_order"] = wide["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    wide = wide.sort_values(["mode", "_order"]).drop(columns="_order")
    wide["model"] = wide["model"].map(model_label)
    out = figures_dir(results_dir)
    wide.to_csv(out / "summary_table.csv", index=False)
    lines = ["| Table | Model | " + " | ".join(wide.columns[2:]) + " |",
             "|---|---|" + "---|" * (len(wide.columns) - 2)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in wide.itertuples(index=False)]
    (out / "summary_table.md").write_text(
        "Mean ± standard deviation over 25 trials × 10 folds (250 test folds).\n\n" + "\n".join(lines) + "\n")
    return wide


def paired_comparison(results_dir: Path | None = None, metric: str = "roc_auc") -> pd.DataFrame:
    """Fold-by-fold differences between every pair of models, per table. Saved as model_comparison.csv.

    Every model uses the same seed, so fold k of trial r holds the same students for
    all of them, and the 250 scores can be compared pair by pair. That is much more
    sensitive than comparing means ± SD: a 0.01 gap can be smaller than one SD yet
    appear in every single fold. Columns: mode, model_a, model_b, metric, mean_diff
    (a - b), share_a_better (share of the folds where a scored higher), n_folds.
    """
    f = load_folds(results_dir)
    cols = ["mode", "model_a", "model_b", "metric", "mean_diff", "share_a_better", "n_folds"]
    if f.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for mode, sub in f.groupby("mode"):
        wide = sub.pivot_table(index=["repeat", "fold"], columns="model", values=metric)
        models = ordered(wide.columns)
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                d = (wide[a] - wide[b]).dropna()
                rows.append({"mode": mode, "model_a": a, "model_b": b, "metric": metric,
                             "mean_diff": d.mean(), "share_a_better": (d > 0).mean(), "n_folds": len(d)})
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(figures_dir(results_dir) / "model_comparison.csv", index=False)
    return out
