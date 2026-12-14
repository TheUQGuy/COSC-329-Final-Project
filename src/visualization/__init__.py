"""Result tables and figures, drawn from the files the model scripts save.

The main pipeline imports one thing:

    from visualization import make_all_figures
    make_all_figures(results_dir, processed_dir)   # -> results/figures/

    style      dark theme, cubehelix palette, fixed shade and line style per model
    loading    find and read results/<model>_<mode>_*.csv
    tables     summary_table.csv/.md and model_comparison.csv
    charts     bars, box plots, trial dots, drop vs keep, ROC/PR curves, top features
    heatmaps   score grid, fold grid, win share, confusion matrices, feature correlations
    figures    make_all_figures(): everything above in one call
"""
from visualization.figures import make_all_figures
from visualization.loading import figures_dir

__all__ = ["make_all_figures", "figures_dir"]
