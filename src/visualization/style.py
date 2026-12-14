"""The look shared by every figure: a dark background and the cubehelix palette.

    CMAP            sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True), light mint -> deep indigo
    HEAT_CMAP       the same palette reversed for heatmaps: higher value = lighter cell
    MODEL_COLORS    one fixed shade of that palette per model (colour follows the model, never its rank)
    MODEL_LINES     one line style per model, so ROC/PR curves stay tellable apart without colour
    apply_theme()   matplotlib + seaborn settings for the dark background
    style_axes()    recessive spines and grid, left-aligned title
    save()          write a figure into results/figures/ and close it

Five shades of one sequential palette are close together, so model identity is
never colour alone: the model name is on the axis, in a legend, or the line style
differs. The palette's job is really magnitude, which is what the heatmaps use it for.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # no screen in Docker; write files only
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# ==== PARAMETERS =============================================================
CMAP = sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True)
# Heatmaps run it backwards, so on the dark background more = lighter (it stands out).
HEAT_CMAP = CMAP.reversed()
MODEL_ORDER = ("logreg", "rf", "xgb", "svm", "nb")
# Positions along CMAP, light to darker. Stops at 0.7: the darkest end would vanish
# into the dark background.
MODEL_POSITIONS = {"logreg": 0.0, "rf": 0.17, "xgb": 0.34, "svm": 0.52, "nb": 0.7}
MODEL_LINES = {"logreg": "-", "rf": "--", "xgb": "-.", "svm": ":", "nb": (0, (5, 1, 1, 1, 1, 1))}
BACKGROUND = "#12141c"   # figure
PANEL = "#1a1d27"        # inside the axes
TEXT = "#e8e9ee"
MUTED = "#9a9fae"
GRID = "#2e3240"
RAISES = mcolors.to_hex(CMAP(0.0))    # signed effects: light = raises risk
LOWERS = mcolors.to_hex(CMAP(0.55))   # mid-dark = lowers risk
NEUTRAL = "#7d8293"                   # legend swatches that explain a pattern, not a model
DPI = 150
# =============================================================================

MODEL_LABELS = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
                "svm": "SVM (RBF)", "nb": "Naive Bayes"}
MODEL_COLORS = {m: mcolors.to_hex(CMAP(p)) for m, p in MODEL_POSITIONS.items()}
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
MODE_LABELS = {"drop": "drop (still enrolled at day 60)", "keep": "keep (incl. early withdrawals)"}


def apply_theme() -> None:
    """Dark figure and panel backgrounds, light text, recessive grid. Called before each figure."""
    sns.set_theme(style="dark", rc={
        "figure.facecolor": BACKGROUND, "axes.facecolor": PANEL, "savefig.facecolor": BACKGROUND,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "grid.color": GRID,
        "legend.labelcolor": TEXT, "font.family": "DejaVu Sans",
    })


def model_color(model: str) -> str:
    """The model's fixed shade (gray for an unknown model)."""
    return MODEL_COLORS.get(model, NEUTRAL)


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def ordered(models) -> list:
    """Models in display order (known ones first, then anything else alphabetically)."""
    models = set(models)
    return [m for m in MODEL_ORDER if m in models] + sorted(models - set(MODEL_ORDER))


def text_color_on(rgba) -> str:
    """Dark or light annotation text, whichever reads better on a heatmap cell of this colour."""
    r, g, b = mcolors.to_rgb(rgba)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return BACKGROUND if luminance > 0.45 else TEXT


def style_axes(ax, title=None, xlabel=None, ylabel=None, grid_axis="y") -> None:
    """Hide top/right spines, keep a faint grid on one axis, left-align the title."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, out_dir: Path, name: str) -> Path:
    """Save as out_dir/name at DPI with the dark background, close the figure, return the path."""
    path = Path(out_dir) / name
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
