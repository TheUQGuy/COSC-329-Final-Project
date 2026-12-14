"""Charts of the cross-validation results (bars, box plots, dots and curves).

    plot_metric_bars()          metrics_<mode>.png   mean of each metric per model, error bar = 1 SD
    plot_fold_distributions()   folds_<mode>.png     spread of the 250 fold scores (box plots)
    plot_trial_stability()      trials_<mode>.png    ROC-AUC of each of the 25 trials
    plot_drop_vs_keep()         drop_vs_keep.png     ROC-AUC and recall on both tables
    plot_roc_curves()           roc_<mode>.png       ROC curves from out-of-fold scores
    plot_pr_curves()            pr_<mode>.png        precision-recall curves, same scores
    plot_top_features()         features_<mode>.png  top features per model

Each returns the path written, or None when the results it needs aren't there yet.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from pipeline import config
from visualization import style
from visualization.loading import figures_dir, load_folds, load_oof, load_summaries
from visualization.style import (LOWERS, MODE_LABELS, MUTED, NEUTRAL, RAISES, TEXT, METRIC_LABELS,
                                 model_color, model_label, ordered)

TOP_FEATURES = 12


def _zoomed_ylim(ax, lows) -> None:
    """Start the y axis a little below the lowest bar/whisker, so 0.01 gaps are visible.
    Every panel says so in its axis label, so the zoom isn't mistaken for a zero baseline."""
    ax.set_ylim(max(0.0, np.floor(np.nanmin(lows) * 20) / 20 - 0.05), 1.0)


def plot_metric_bars(results_dir: Path | None, mode: str) -> Path | None:
    """One panel per metric, one bar per model (named on the axis), error bar = 1 SD over all folds."""
    s = load_summaries(results_dir)
    s = s[s["mode"] == mode]
    if s.empty:
        return None
    style.apply_theme()
    models = ordered(s["model"].unique())
    metrics = [m for m in config.METRICS if m in set(s["metric"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 4.6), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        sub = s[s["metric"] == metric].set_index("model").reindex(models)
        x = np.arange(len(models))
        ax.bar(x, sub["mean"], 0.72, yerr=sub["std"], capsize=2, color=[model_color(m) for m in models],
               edgecolor=style.PANEL, linewidth=2, error_kw={"ecolor": MUTED, "linewidth": 1})
        best = int(np.nanargmax(sub["mean"].to_numpy()))
        ax.annotate(f"{sub['mean'].iloc[best]:.3f}", (best, sub["mean"].iloc[best] + sub["std"].iloc[best]),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        _zoomed_ylim(ax, sub["mean"] - sub["std"])
        ax.set_xticks(x, [model_label(m) for m in models], rotation=35, ha="right", fontsize=8)
        style.style_axes(ax, METRIC_LABELS[metric])
    axes[0][0].set_ylabel("Mean score (axis zoomed; error bar = 1 SD)")
    fig.suptitle(f"Mean of each metric over 250 test folds, {MODE_LABELS.get(mode, mode)}  "
                 "(best value labelled)", x=0.01, ha="left")
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"metrics_{mode}.png")


def plot_fold_distributions(results_dir: Path | None, mode: str) -> Path | None:
    """2 × 2 box plots, one panel per metric: the spread of the 250 fold scores for each model."""
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return None
    style.apply_theme()
    f = f[f["mode"] == mode]
    models = ordered(f["model"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric in zip(axes.ravel(), config.METRICS):
        data = [f.loc[f["model"] == m, metric].to_numpy() for m in models]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True,
                        medianprops={"color": style.BACKGROUND, "linewidth": 1.6},
                        flierprops={"markersize": 3, "markeredgecolor": MUTED},
                        whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(model_color(m))
            patch.set_edgecolor(style.PANEL)
        ax.set_xticks(range(1, len(models) + 1), [model_label(m) for m in models], rotation=20, ha="right")
        style.style_axes(ax, METRIC_LABELS[metric])
    fig.suptitle(f"Fold-to-fold spread (250 test folds), {MODE_LABELS.get(mode, mode)}", x=0.01, ha="left")
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"folds_{mode}.png")


def plot_trial_stability(results_dir: Path | None, mode: str, metric: str = "roc_auc") -> Path | None:
    """Each model's mean ROC-AUC in each of the 25 trials (dots), with the overall mean (line).

    Shows how much a whole 10-fold run depends on its shuffle: the std_trial_means column.
    """
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return None
    style.apply_theme()
    f = f[f["mode"] == mode]
    models = ordered(f["model"].unique())
    trials = f.groupby(["model", "repeat"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        vals = trials.loc[trials["model"] == m, metric].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=26, color=model_color(m),
                   edgecolor=style.PANEL, linewidth=1, zorder=3)
        ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
    ax.set_xticks(range(len(models)), [model_label(m) for m in models])
    style.style_axes(ax, f"{METRIC_LABELS[metric]} of each of the 25 trials, {MODE_LABELS.get(mode, mode)}",
                     ylabel=f"Trial mean {METRIC_LABELS[metric]} (line = overall mean)")
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"trials_{mode}.png")


def plot_drop_vs_keep(results_dir: Path | None = None, metrics=("roc_auc", "recall")) -> Path | None:
    """Side-by-side panels: each model's score on the drop and keep tables (how much the
    easy early-withdrawal cases inflate the numbers). Hatched bar = keep."""
    s = load_summaries(results_dir)
    if s.empty or s["mode"].nunique() < 2:
        return None
    style.apply_theme()
    models = ordered(s["model"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.6), squeeze=False)
    x = np.arange(len(models))
    for ax, metric in zip(axes[0], metrics):
        sub = s[s["metric"] == metric]
        for j, (mode, hatch) in enumerate((("drop", None), ("keep", "///"))):
            vals = sub[sub["mode"] == mode].set_index("model").reindex(models)
            ax.bar(x + (j - 0.5) * 0.38, vals["mean"], 0.36, yerr=vals["std"], capsize=2,
                   color=[model_color(m) for m in models], hatch=hatch, edgecolor=style.PANEL,
                   error_kw={"ecolor": MUTED, "linewidth": 1})
        _zoomed_ylim(ax, sub["mean"] - sub["std"])
        ax.set_xticks(x, [model_label(m) for m in models], rotation=20, ha="right")
        style.style_axes(ax, METRIC_LABELS[metric])
    handles = [Patch(facecolor=NEUTRAL, edgecolor=style.PANEL, label=MODE_LABELS["drop"]),
               Patch(facecolor=NEUTRAL, edgecolor=style.PANEL, hatch="///", label=MODE_LABELS["keep"])]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2)
    fig.suptitle("Drop vs keep: plain bar = drop, hatched = keep (axis zoomed; error bar = 1 SD)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return style.save(fig, figures_dir(results_dir), "drop_vs_keep.png")


def _curve_axes(title, xlabel, ylabel):
    style.apply_theme()
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.set_xlim(0, 1)
    style.style_axes(ax, title, xlabel, ylabel, grid_axis="both")
    return fig, ax


def plot_roc_curves(results_dir: Path | None, mode: str) -> Path | None:
    """ROC curve per model from its out-of-fold scores, AUC in the legend, chance line dashed.
    Each model has its own line style as well as its shade, so curves can be told apart."""
    oof = load_oof(results_dir, mode)
    if not oof:
        return None
    fig, ax = _curve_axes(f"ROC curves, {MODE_LABELS.get(mode, mode)}",
                          "False positive rate (safe students flagged)",
                          "True positive rate = recall (at-risk students caught)")
    for model, df in oof.items():
        fpr, tpr, _ = roc_curve(df["y_true"], df["score"])
        ax.plot(fpr, tpr, color=model_color(model), linestyle=style.MODEL_LINES.get(model, "-"),
                linewidth=2, label=f"{model_label(model)} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label="Chance (AUC 0.5)")
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", fontsize=9, handlelength=3)
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"roc_{mode}.png")


def plot_pr_curves(results_dir: Path | None, mode: str) -> Path | None:
    """Precision-recall curve per model, average precision in the legend, base rate dashed.

    The view an adviser cares about: to catch X% of at-risk students, what share of
    the flagged students are really at risk?
    """
    oof = load_oof(results_dir, mode)
    if not oof:
        return None
    fig, ax = _curve_axes(f"Precision-recall curves, {MODE_LABELS.get(mode, mode)}",
                          "Recall (share of at-risk students caught)",
                          "Precision (share of flagged students really at risk)")
    base = None
    for model, df in oof.items():
        prec, rec, _ = precision_recall_curve(df["y_true"], df["score"])
        ax.plot(rec, prec, color=model_color(model), linestyle=style.MODEL_LINES.get(model, "-"),
                linewidth=2, label=f"{model_label(model)} (AP {average_precision_score(df['y_true'], df['score']):.3f})")
        base = df["y_true"].mean()
    ax.hlines(base, 0, 1, color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label=f"Base rate ({base:.2f})")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left", fontsize=9, handlelength=3)
    fig.tight_layout()
    return style.save(fig, figures_dir(results_dir), f"pr_{mode}.png")


def _feature_panels(results_dir, mode):
    """(model, title, frame with feature/value, signed?) for each model's explanation file, if present."""
    rd = Path(results_dir or config.RESULTS_DIR)
    specs = [
        ("logreg", "coefficients", "coef", True, "LR coefficient (log-odds per SD)"),
        ("nb", "class_means", "gap_in_sd", True, "NB class gap (SDs, at risk − safe)"),
        ("rf", "permutation", "permutation_importance", False, "RF: ROC-AUC drop when shuffled"),
        ("xgb", "permutation", "permutation_importance", False, "XGBoost: ROC-AUC drop when shuffled"),
        ("svm", "permutation", "permutation_importance", False, "SVM: ROC-AUC drop when shuffled"),
    ]
    for model, kind, col, signed, title in specs:
        path = rd / f"{model}_{mode}_{kind}.csv"
        if path.exists():
            df = pd.read_csv(path)
            df = df.reindex(df[col].abs().sort_values(ascending=False).index).head(TOP_FEATURES)
            yield model, title, df[["feature", col]].rename(columns={col: "value"}), signed


def plot_top_features(results_dir: Path | None, mode: str) -> Path | None:
    """One panel per model with its top features. Signed panels (LR, NB) colour by direction:
    light raises risk, dark lowers it. Permutation panels use the model's shade (no direction)."""
    panels = list(_feature_panels(results_dir, mode))
    if not panels:
        return None
    style.apply_theme()
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.8 * rows), squeeze=False)
    for ax, (model, title, df, signed) in zip(axes.ravel(), panels):
        df = df.iloc[::-1]   # largest at the top
        colors = [RAISES if v > 0 else LOWERS for v in df["value"]] if signed else model_color(model)
        ax.barh(df["feature"], df["value"], color=colors, height=0.7)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.tick_params(axis="y", labelsize=8)
        style.style_axes(ax, title, grid_axis="x")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    handles = [Patch(facecolor=RAISES, label="raises risk"), Patch(facecolor=LOWERS, label="lowers risk")]
    fig.legend(handles=handles, frameon=False, loc="lower right", ncol=2, title="LR / NB panels")
    fig.suptitle(f"Top {TOP_FEATURES} features per model, {MODE_LABELS.get(mode, mode)}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return style.save(fig, figures_dir(results_dir), f"features_{mode}.png")

