"""Figures and tables for the results, read from the files the model scripts save.

    python src/pipeline/plots.py      # or: python scripts/run_all.py --figures-only

Writes to results/figures/:
    summary_table.csv / .md     mean ± std of the four metrics, every model and table
    model_comparison.csv        paired fold-by-fold ROC-AUC differences between models
    metrics_<mode>.png          mean of each metric per model, error bars = 1 std over 250 folds
    folds_<mode>.png            distribution of the 250 fold scores per model (box plots)
    trials_<mode>.png           ROC-AUC of each of the 25 trials per model (shuffle stability)
    drop_vs_keep.png            ROC-AUC and recall on the two feature tables side by side
    roc_<mode>.png              ROC curves from each model's out-of-fold scores
    pr_<mode>.png               precision-recall curves, same scores
    features_<mode>.png         top features: LR coefficients, NB class gaps, permutation
                                importance for the tree models and SVM

Every function takes the results folder and skips models whose files aren't
there yet, so figures can be drawn while some models are still running.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # no screen in Docker; write files only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from pipeline import config  # noqa: E402

# Display order and names. Colours follow the model, never its rank, so a model
# keeps its colour in every figure (validated categorical palette, light mode).
MODEL_ORDER = ("logreg", "rf", "xgb", "svm", "nb")
MODEL_LABELS = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
                "svm": "SVM (RBF)", "nb": "Naive Bayes"}
MODEL_COLORS = {"logreg": "#257de0", "rf": "#f47230", "xgb": "#00b894", "svm": "#f2a600",
                "nb": "#ee7fac"}
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
MODE_LABELS = {"drop": "drop (still enrolled at day 60)", "keep": "keep (incl. early withdrawals)"}
RAISES, LOWERS = "#f47230", "#257de0"   # signed effects: raises vs lowers risk
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DPI = 150
TOP_FEATURES = 12

_FILE = re.compile(r"^(?P<model>[a-z]+)_(?P<mode>drop|keep)_(?P<kind>[a-z_]+)\.csv$")


def figures_dir(results_dir: Path | None = None) -> Path:
    """results/figures (created if needed)."""
    out = Path(results_dir or config.RESULTS_DIR) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _style(ax, title=None, xlabel=None, ylabel=None):
    """Recessive axes and grid, text in text colours."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT)


def _ordered(models):
    """Models in display order (known ones first, then anything else alphabetically)."""
    known = [m for m in MODEL_ORDER if m in set(models)]
    return known + sorted(set(models) - set(MODEL_ORDER))


def find_results(results_dir: Path | None, kind: str) -> dict:
    """{(model, mode): path} for every results/<model>_<mode>_<kind>.csv."""
    found = {}
    for p in Path(results_dir or config.RESULTS_DIR).glob(f"*_{kind}.csv"):
        m = _FILE.match(p.name)
        if m and m["kind"] == kind:
            found[(m["model"], m["mode"])] = p
    return found


# ---- Loading ----------------------------------------------------------------

def load_summaries(results_dir: Path | None = None) -> pd.DataFrame:
    """All *_summary.csv files as one long table: model, mode, metric, mean, std, std_trial_means."""
    frames = []
    for (model, mode), path in find_results(results_dir, "summary").items():
        df = pd.read_csv(path)
        df.insert(0, "mode", mode)
        df.insert(0, "model", model)
        frames.append(df)
    cols = ["model", "mode", "metric", "mean", "std", "std_trial_means"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def load_folds(results_dir: Path | None = None) -> pd.DataFrame:
    """All *_folds.csv files as one table with model and mode columns (one row per fold)."""
    frames = []
    for (model, mode), path in find_results(results_dir, "folds").items():
        df = pd.read_csv(path)
        df.insert(0, "mode", mode)
        df.insert(0, "model", model)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
    wide["model"] = wide["model"].map(lambda m: MODEL_LABELS.get(m, m))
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
    appear in every single fold. Columns: mode, model_a, model_b, mean_diff (a - b),
    share_a_better (share of the 250 folds where a scored higher).
    """
    f = load_folds(results_dir)
    rows = []
    if f.empty:
        return pd.DataFrame(columns=["mode", "model_a", "model_b", "mean_diff", "share_a_better"])
    for mode, sub in f.groupby("mode"):
        wide = sub.pivot_table(index=["repeat", "fold"], columns="model", values=metric)
        models = _ordered(wide.columns)
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                d = (wide[a] - wide[b]).dropna()
                rows.append({"mode": mode, "model_a": a, "model_b": b, "metric": metric,
                             "mean_diff": d.mean(), "share_a_better": (d > 0).mean(), "n_folds": len(d)})
    out = pd.DataFrame(rows)
    out.to_csv(figures_dir(results_dir) / "model_comparison.csv", index=False)
    return out


# ---- Figures ----------------------------------------------------------------

def plot_metric_bars(results_dir: Path | None, mode: str) -> Path | None:
    """Grouped bars: the four metrics on x, one bar per model, error bar = 1 std over all folds."""
    s = load_summaries(results_dir)
    s = s[s["mode"] == mode]
    if s.empty:
        return None
    models = _ordered(s["model"].unique())
    metrics = [m for m in config.METRICS if m in set(s["metric"])]
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, model in enumerate(models):
        sub = s[s["model"] == model].set_index("metric").reindex(metrics)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub["mean"], width * 0.92,
               yerr=sub["std"], capsize=2, color=MODEL_COLORS.get(model, MUTED),
               error_kw={"ecolor": MUTED, "linewidth": 1}, label=MODEL_LABELS.get(model, model))
    ax.set_xticks(x, [METRIC_LABELS[m] for m in metrics])
    low = max(0.0, np.floor((s["mean"] - s["std"]).min() * 10) / 10 - 0.05)
    ax.set_ylim(low, 1.0)
    _style(ax, f"Mean of each metric, 25 × 10-fold CV, {MODE_LABELS.get(mode, mode)}",
           ylabel="Score (error bar = 1 SD over 250 folds)")
    ax.legend(frameon=False, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.08),
              labelcolor=TEXT)
    fig.tight_layout()
    path = figures_dir(results_dir) / f"metrics_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_fold_distributions(results_dir: Path | None, mode: str) -> Path | None:
    """2 × 2 box plots, one panel per metric: the spread of the 250 fold scores for each model."""
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return None
    f = f[f["mode"] == mode]
    models = _ordered(f["model"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric in zip(axes.ravel(), config.METRICS):
        data = [f.loc[f["model"] == m, metric].to_numpy() for m in models]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops={"color": TEXT, "linewidth": 1.5},
                        flierprops={"markersize": 3, "markeredgecolor": MUTED},
                        whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(MODEL_COLORS.get(m, MUTED))
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(models) + 1), [MODEL_LABELS.get(m, m) for m in models],
                      rotation=20, ha="right")
        _style(ax, METRIC_LABELS[metric])
    fig.suptitle(f"Fold-to-fold spread (250 test folds), {MODE_LABELS.get(mode, mode)}",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path = figures_dir(results_dir) / f"folds_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_trial_stability(results_dir: Path | None, mode: str, metric: str = "roc_auc") -> Path | None:
    """Each model's mean ROC-AUC in each of the 25 trials (dots), with the overall mean (line).

    Shows how much a whole 10-fold run depends on its shuffle: the std_trial_means column.
    """
    f = load_folds(results_dir)
    if f.empty or mode not in set(f["mode"]):
        return None
    f = f[f["mode"] == mode]
    models = _ordered(f["model"].unique())
    trials = f.groupby(["model", "repeat"])[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        vals = trials.loc[trials["model"] == m, metric].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22, color=MODEL_COLORS.get(m, MUTED),
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
    ax.set_xticks(range(len(models)), [MODEL_LABELS.get(m, m) for m in models])
    _style(ax, f"{METRIC_LABELS[metric]} of each of the 25 trials, {MODE_LABELS.get(mode, mode)}",
           ylabel=f"Trial mean {METRIC_LABELS[metric]} (line = overall mean)")
    fig.tight_layout()
    path = figures_dir(results_dir) / f"trials_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_drop_vs_keep(results_dir: Path | None = None, metrics=("roc_auc", "recall")) -> Path | None:
    """Side-by-side panels: each model's score on the drop and keep tables (how much the
    easy early-withdrawal cases inflate the numbers). Hatched bar = keep."""
    s = load_summaries(results_dir)
    if s.empty or s["mode"].nunique() < 2:
        return None
    models = _ordered(s["model"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5), sharey=False)
    axes = np.atleast_1d(axes)
    x = np.arange(len(models))
    for ax, metric in zip(axes, metrics):
        sub = s[s["metric"] == metric]
        for j, (mode, hatch) in enumerate((("drop", None), ("keep", "///"))):
            vals = sub[sub["mode"] == mode].set_index("model").reindex(models)
            ax.bar(x + (j - 0.5) * 0.38, vals["mean"], 0.36, yerr=vals["std"], capsize=2,
                   color=[MODEL_COLORS.get(m, MUTED) for m in models], hatch=hatch,
                   edgecolor="white", error_kw={"ecolor": MUTED, "linewidth": 1},
                   label=MODE_LABELS[mode])
        lo = (sub["mean"] - sub["std"]).min()
        ax.set_ylim(max(0.0, np.floor(lo * 10) / 10 - 0.05), 1.0)
        ax.set_xticks(x, [MODEL_LABELS.get(m, m) for m in models], rotation=20, ha="right")
        _style(ax, METRIC_LABELS[metric])
    # Neutral swatches: the legend explains the fill pattern, not a model colour.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#9c9c9c", edgecolor="white", label=MODE_LABELS["drop"]),
               Patch(facecolor="#9c9c9c", edgecolor="white", hatch="///", label=MODE_LABELS["keep"])]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, labelcolor=TEXT)
    fig.suptitle("Drop vs keep: plain bar = drop, hatched = keep (error bar = 1 SD)",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = figures_dir(results_dir) / "drop_vs_keep.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _curves(results_dir, mode, kind):
    """(model, y_true, score) for every model with an out-of-fold file for this mode."""
    found = find_results(results_dir, "oof")
    for model in _ordered({m for m, md in found if md == mode}):
        df = pd.read_csv(found[(model, mode)])
        yield model, df["y_true"].to_numpy(), df["score"].to_numpy()


def plot_roc_curves(results_dir: Path | None, mode: str) -> Path | None:
    """ROC curve per model from its out-of-fold scores, AUC in the legend, chance line dashed."""
    curves = list(_curves(results_dir, mode, "roc"))
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    for model, y, score in curves:
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, color=MODEL_COLORS.get(model, MUTED), linewidth=2,
                label=f"{MODEL_LABELS.get(model, model)} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1, label="Chance (AUC 0.5)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    _style(ax, f"ROC curves, {MODE_LABELS.get(mode, mode)}",
           xlabel="False positive rate (safe students flagged)",
           ylabel="True positive rate = recall (at-risk students caught)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    path = figures_dir(results_dir) / f"roc_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_pr_curves(results_dir: Path | None, mode: str) -> Path | None:
    """Precision-recall curve per model, average precision in the legend, base rate dashed.

    The view an adviser cares about: to catch X% of at-risk students, what share of
    the flagged students are really at risk?
    """
    curves = list(_curves(results_dir, mode, "pr"))
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    base = None
    for model, y, score in curves:
        prec, rec, _ = precision_recall_curve(y, score)
        ax.plot(rec, prec, color=MODEL_COLORS.get(model, MUTED), linewidth=2,
                label=f"{MODEL_LABELS.get(model, model)} (AP {average_precision_score(y, score):.3f})")
        base = y.mean()
    ax.hlines(base, 0, 1, linestyle="--", color=MUTED, linewidth=1, label=f"Base rate ({base:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, f"Precision-recall curves, {MODE_LABELS.get(mode, mode)}",
           xlabel="Recall (share of at-risk students caught)",
           ylabel="Precision (share of flagged students really at risk)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower left", labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    path = figures_dir(results_dir) / f"pr_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _feature_panels(results_dir, mode):
    """(title, frame with feature/value, signed?) for each model's explanation file, if present."""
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
    orange raises risk, blue lowers it. Permutation panels are one colour (no direction)."""
    panels = list(_feature_panels(results_dir, mode))
    if not panels:
        return None
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    for ax, (model, title, df, signed) in zip(axes.ravel(), panels):
        df = df.iloc[::-1]   # largest at the top
        if signed:
            colors = [RAISES if v > 0 else LOWERS for v in df["value"]]
        else:
            colors = MODEL_COLORS.get(model, MUTED)
        ax.barh(df["feature"], df["value"], color=colors, height=0.7)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.tick_params(axis="y", labelsize=8)
        _style(ax, title)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Top {TOP_FEATURES} features per model, {MODE_LABELS.get(mode, mode)}  "
                 f"(LR/NB: orange = raises risk, blue = lowers risk)", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path = figures_dir(results_dir) / f"features_{mode}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def make_all_figures(results_dir: Path | None = None) -> list:
    """Draw every figure that the available results allow; return the paths written."""
    written = []
    if not summary_table(results_dir).empty:
        written += [figures_dir(results_dir) / "summary_table.csv", figures_dir(results_dir) / "summary_table.md"]
    if not paired_comparison(results_dir).empty:
        written.append(figures_dir(results_dir) / "model_comparison.csv")
    modes = sorted(load_summaries(results_dir)["mode"].unique()) if not load_summaries(results_dir).empty else []
    for mode in modes:
        for fn in (plot_metric_bars, plot_fold_distributions, plot_trial_stability,
                   plot_roc_curves, plot_pr_curves, plot_top_features):
            p = fn(results_dir, mode)
            if p:
                written.append(p)
    p = plot_drop_vs_keep(results_dir)
    if p:
        written.append(p)
    return written


if __name__ == "__main__":
    paths = make_all_figures()
    print(f"Wrote {len(paths)} files to {figures_dir()}")
