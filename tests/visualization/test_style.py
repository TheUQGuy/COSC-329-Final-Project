"""Tests for src/visualization/style.py: the dark theme and the cubehelix palette."""
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import seaborn as sns

from visualization import style


def test_palette_is_the_requested_cubehelix():
    """The colormap is sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True), and heatmaps use it reversed."""
    expected = sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True)
    for x in (0.0, 0.3, 0.7):
        assert mcolors.to_hex(style.CMAP(x)) == mcolors.to_hex(expected(x))
        assert mcolors.to_hex(style.HEAT_CMAP(x)) == mcolors.to_hex(expected(1 - x))


def test_every_model_has_a_fixed_distinct_shade_label_and_line():
    """Colour follows the model, never its rank, and each model also has its own line style,
    so ROC/PR curves can be told apart without relying on the close cubehelix shades."""
    assert set(style.MODEL_COLORS) == set(style.MODEL_ORDER) == set(style.MODEL_LABELS) == set(style.MODEL_LINES)
    assert len(set(style.MODEL_COLORS.values())) == len(style.MODEL_COLORS)
    assert len(set(map(str, style.MODEL_LINES.values()))) == len(style.MODEL_LINES)


def test_model_shades_stay_visible_on_the_dark_background():
    """No model shade comes from the darkest end of the palette, which would vanish into the background."""
    bg = mcolors.to_rgb(style.BACKGROUND)
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
    for color in style.MODEL_COLORS.values():
        assert lum(mcolors.to_rgb(color)) - lum(bg) > 0.2


def test_theme_sets_a_dark_background():
    """apply_theme gives figures and axes the dark background and light text."""
    style.apply_theme()
    fig, ax = plt.subplots()
    assert mcolors.to_hex(fig.get_facecolor()) == style.BACKGROUND
    assert mcolors.to_hex(ax.get_facecolor()) == style.PANEL
    plt.close(fig)


def test_annotation_text_contrasts_with_the_cell():
    """Light cells get dark text and dark cells get light text, so heatmap numbers stay readable."""
    assert style.text_color_on(style.CMAP(0.0)) == style.BACKGROUND
    assert style.text_color_on(style.CMAP(0.95)) == style.TEXT


def test_ordered_puts_known_models_first():
    """Display order is fixed; unknown models go last, alphabetically."""
    assert style.ordered({"nb", "zz", "logreg", "aa"}) == ["logreg", "nb", "aa", "zz"]
