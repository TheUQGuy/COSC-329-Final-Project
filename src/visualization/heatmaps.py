"""Heatmaps in the cubehelix palette (higher value = lighter cell on the dark background).

    plot_score_heatmap()         scores_<mode>.png        model × metric, coloured within each metric
    plot_fold_heatmap()          fold_heatmap_<mode>.png  ROC-AUC of every fold (25 trials × 10 folds) per model
    plot_win_share()             winshare_<mode>.png      share of the 250 folds where each model beats each other
    plot_confusion_matrices()    confusion_<mode>.png     out-of-fold confusion matrix per model
    plot_feature_correlations()  correlations_<mode>.png  Spearman correlation between the numeric features

Each returns the path written, or None when the results (or feature table) it needs aren't there.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from pipeline import config
from visualization import style
from visualization.loading import figures_dir, load_folds, load_oof, load_summaries
from visualization.style import HEAT_CMAP, METRIC_LABELS, MODE_LABELS, model_label, ordered

CORRELATION_LABEL_MIN = 0.6   # print the coefficient only in cells at least this strong


def _annotate(ax, values, labels, norm) -> None:
    """Write each label in its cell, dark or light text depending on the cell colour."""
    for (i, j), v in np.ndenumerate(values):
        if labels[i][j] and not np.isnan(v):
            ax.text(j + 0.5, i + 0.5, labels[i][j], ha="center", va="center", fontsize=8,
                    color=style.text_color_on(HEAT_CMAP(norm(v))))


def _colorbar(fig, mappable, ax, label):
    cb = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label)
    cb.outline.set_visible(False)
    return cb


def plot_score_heatmap(results_dir: Path | None, mode: str) -> Path | None:
    """Rows = models, columns = metrics, cell = 'mean ± SD'.

    The colour is relative WITHIN each metric (lightest = best model on that metric,
    darkest = worst), because the metrics sit on different ranges and a shared scale
    would hide the 0.01 gaps in ROC-AUC. The printed numbers are the real values.
    """
    s = load_summaries(results_dir)
    s = s[s["mode"] == mode]
    if s.empty:
        return None
    style.apply_theme()
    models = ordered(s["model"].unique())
    metrics = [m for m in config.METRICS if m in set(s["metric"])]
    mean = s.pivot_table(index="model", columns="metric", values="mean").reindex(index=models, columns=metrics)
    sd = s.pivot_table(index="model", columns="metric", values="std").reindex(index=models, columns=metrics)
    span = (mean.max() - mean.min()).replace(0, 1)
    relative = (mean - mean.min()) / span
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 0.62 * len(models)))
    mesh = ax.pcolormesh(relative.to_numpy(), cmap=HEAT_CMAP, vmin=0, vmax=1,
                         edgecolors=style.BACKGROUND, linewidth=2)
    labels = [[f"{mean.iat[i, j]:.3f} ± {sd.iat[i, j]:.3f}" for j in range(len(metrics))]
              for i in range(len(models))]
    _annotate(ax, relative.to_numpy(), labels, mesh.norm)
    ax.set_xticks(np.arange(len(metrics)) + 0.5, [METRIC_LABELS[m] for m in metrics])
    ax.set_yticks(np.arange(len(models)) + 0.5, [model_label(m) for m in models])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Mean ± SD over 250 folds, {MODE_LABELS.get(mode, mode)}", loc="left", fontsize=11)
    cb = _colorbar(fig, mesh, ax, "Within each metric")
    cb.set_ticks([0, 1], labels=["worst", "best"])
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"scores_{mode}.png")


def plot_fold_heatmap(results_dir: Path | None, mode: str, metric: str = "roc_auc") -> Path | None:
    """One panel per model: rows = the 25 trials, columns = the 10 folds, cell = that fold's score.

    Every model saw the same students in the same cell, and the colour scale is shared,
    so a cell that's dark for every model is a hard fold, not a weak model. Matching
    patterns across panels show most fold-to-fold spread comes from the data split.
    """
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return None
    style.apply_theme()
    f = f[f["mode"] == mode]
    models = ordered(f["model"].unique())
    vmin, vmax = f[metric].quantile([0.02, 0.98])
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models) + 1.2, 6.2), squeeze=False,
                             sharey=True)
    mesh = None
    for ax, m in zip(axes[0], models):
        grid = f[f["model"] == m].pivot_table(index="repeat", columns="fold", values=metric)
        mesh = ax.pcolormesh(grid.to_numpy(), cmap=HEAT_CMAP, vmin=vmin, vmax=vmax)
        ax.invert_yaxis()
        ax.set_title(model_label(m), loc="left", fontsize=10)
        ax.set_xticks(np.arange(grid.shape[1]) + 0.5, [str(c + 1) for c in grid.columns], fontsize=7)
        ax.set_xlabel("Fold")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_yticks(np.arange(0, 25, 4) + 0.5, [str(r + 1) for r in range(0, 25, 4)])
    axes[0][0].set_ylabel("Trial (shuffle)")
    _colorbar(fig, mesh, axes[0].tolist(), f"{METRIC_LABELS[metric]} of the fold")
    fig.suptitle(f"{METRIC_LABELS[metric]} of every test fold, {MODE_LABELS.get(mode, mode)}  "
                 "(same students in the same cell for every model)", x=0.01, ha="left")
    return style.save(fig, figures_dir(results_dir), f"fold_heatmap_{mode}.png")


def win_share_matrix(results_dir: Path | None, mode: str, metric: str = "roc_auc") -> pd.DataFrame:
    """Square table: cell (row, col) = share of the paired folds where the row model scored
    higher than the column model. The diagonal is empty."""
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return pd.DataFrame()
    wide = f[f["mode"] == mode].pivot_table(index=["repeat", "fold"], columns="model", values=metric)
    models = ordered(wide.columns)
    out = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a != b:
                d = (wide[a] - wide[b]).dropna()
                out.loc[a, b] = (d > 0).mean()
    return out


def plot_win_share(results_dir: Path | None, mode: str, metric: str = "roc_auc") -> Path | None:
    """Heatmap of win_share_matrix: how often the row model beats the column model, fold by fold.
    Near 100% or 0% = a real, consistent difference; near 50% = a tie."""
    share = win_share_matrix(results_dir, mode, metric)
    if share.empty:
        return None
    style.apply_theme()
    models = list(share.index)
    fig, ax = plt.subplots(figsize=(1.3 * len(models) + 2.6, 1.0 * len(models) + 1.4))
    mesh = ax.pcolormesh(share.to_numpy(), cmap=HEAT_CMAP, vmin=0, vmax=1, edgecolors=style.BACKGROUND,
                         linewidth=2)
    labels = [["" if a == b else f"{share.loc[a, b]:.0%}" for b in models] for a in models]
    _annotate(ax, share.to_numpy(), labels, mesh.norm)
    ax.set_xticks(np.arange(len(models)) + 0.5, [model_label(m) for m in models], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(models)) + 0.5, [model_label(m) for m in models])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("…than this model")
    ax.set_ylabel("This model scores higher…")
    ax.set_title(f"Share of 250 paired folds won on {METRIC_LABELS[metric]}, {MODE_LABELS.get(mode, mode)}",
                 loc="left", fontsize=11)
    cb = _colorbar(fig, mesh, ax, "Share of folds won")
    cb.set_ticks([0, 0.5, 1], labels=["0%", "50% (tie)", "100%"])
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"winshare_{mode}.png")


def _predicted_at_risk(df: pd.DataFrame) -> np.ndarray:
    """Out-of-fold label at the default cut-off: probability ≥ 0.5, or SVM decision value ≥ 0."""
    threshold = 0.0 if (df["score_type"] == "decision_function").all() else 0.5
    return (df["score"] >= threshold).astype(int).to_numpy()


def plot_confusion_matrices(results_dir: Path | None, mode: str) -> Path | None:
    """One 2 × 2 confusion matrix per model, from its out-of-fold predictions at the default cut-off.

    Colour = share of the true class (rows sum to 100%), so the diagonal reads as
    specificity (top left) and recall (bottom right). Cells also give the student count.
    """
    oof = load_oof(results_dir, mode)
    if not oof:
        return None
    style.apply_theme()
    fig, axes = plt.subplots(1, len(oof), figsize=(2.9 * len(oof) + 1.0, 3.6), squeeze=False)
    names = ["Safe", "At risk"]
    mesh = None
    for ax, (model, df) in zip(axes[0], oof.items()):
        cm = confusion_matrix(df["y_true"], _predicted_at_risk(df), labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)
        mesh = ax.pcolormesh(share, cmap=HEAT_CMAP, vmin=0, vmax=1, edgecolors=style.BACKGROUND, linewidth=2)
        labels = [[f"{share[i, j]:.0%}\n{cm[i, j]:,}" for j in range(2)] for i in range(2)]
        _annotate(ax, share, labels, mesh.norm)
        ax.set_xticks([0.5, 1.5], names)
        ax.set_yticks([0.5, 1.5], names if ax is axes[0][0] else ["", ""])
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(model_label(model), loc="left", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_aspect("equal")
    axes[0][0].set_ylabel("Actual")
    _colorbar(fig, mesh, axes[0].tolist(), "Share of the actual class")
    fig.suptitle(f"Out-of-fold confusion matrices at the default cut-off, {MODE_LABELS.get(mode, mode)}",
                 x=0.01, ha="left")
    return style.save(fig, figures_dir(results_dir), f"confusion_{mode}.png")


def feature_correlations(mode: str, processed_dir: Path | None = None) -> pd.DataFrame:
    """Spearman correlation between every numeric feature of one table (rank-based, so the
    skewed click counts don't need logging first). Empty if the table hasn't been built."""
    from pipeline.dataset import load_features
    try:
        X, _ = load_features(mode, processed_dir)
    except FileNotFoundError:
        return pd.DataFrame()
    numeric = X.select_dtypes("number").astype(float)
    numeric = numeric.loc[:, numeric.nunique() > 1]
    return numeric.corr(method="spearman")


def plot_feature_correlations(results_dir: Path | None, mode: str,
                              processed_dir: Path | None = None) -> Path | None:
    """Lower-triangle heatmap of |Spearman ρ| between numeric features; strong cells print the signed ρ.

    Blocks of light cells are groups that carry the same information, which is
    what breaks naive Bayes' independence assumption and splits LR's weights
    (total_clicks vs active_days vs clicks_per_active_day).
    """
    corr = feature_correlations(mode, processed_dir)
    if corr.empty:
        return None
    style.apply_theme()
    n = len(corr)
    strength = corr.abs().to_numpy()
    strength[np.triu_indices(n)] = np.nan          # lower triangle only, no diagonal
    fig, ax = plt.subplots(figsize=(0.36 * n + 3.5, 0.34 * n + 2.0))
    mesh = ax.pcolormesh(np.ma.masked_invalid(strength), cmap=HEAT_CMAP, vmin=0, vmax=1)
    labels = [[f"{corr.iat[i, j]:+.1f}".replace("+", "") if j < i and abs(corr.iat[i, j]) >= CORRELATION_LABEL_MIN
               else "" for j in range(n)] for i in range(n)]
    _annotate(ax, strength, labels, mesh.norm)
    ax.set_xticks(np.arange(n) + 0.5, corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n) + 0.5, corr.index, fontsize=7)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Spearman correlation between numeric features, {MODE_LABELS.get(mode, mode)}  "
                 f"(ρ printed where |ρ| ≥ {CORRELATION_LABEL_MIN})", loc="left", fontsize=11)
    _colorbar(fig, mesh, ax, "|Spearman ρ|")
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"correlations_{mode}.png")
