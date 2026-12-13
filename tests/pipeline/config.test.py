"""Tests for src/config.py: the settings every model shares.

These guard the evaluation protocol from the brief, so an accidental edit to a
shared setting fails a test instead of silently changing every result.
"""
import config as config


def test_protocol_is_10_fold_repeated_25_times():
    """The brief asks for 10-fold cross-validation repeated over 25 independent trials."""
    assert config.N_SPLITS == 10
    assert config.N_REPEATS == 25


def test_reports_the_four_required_metrics():
    """Precision, recall, F1 and ROC-AUC, using sklearn's scorer names so cross_validate accepts them."""
    assert config.METRICS == ("precision", "recall", "f1", "roc_auc")


def test_ids_and_label_are_never_features():
    """The label and the identifier columns are kept apart from the feature lists."""
    assert config.TARGET not in config.CATEGORICAL_COLS + config.LOG_COLS
    assert not set(config.ID_COLS) & set(config.CATEGORICAL_COLS + config.LOG_COLS)


def test_ordinal_bands_are_categorical_columns():
    """Every column with an ordinal order is one of the categorical columns, and no band is listed twice."""
    for col, order in config.ORDINAL_ORDERS.items():
        assert col in config.CATEGORICAL_COLS
        assert len(order) == len(set(order))


def test_trend_slope_is_not_log_transformed():
    """weekly_clicks_trend can be negative, so it must not be in LOG_COLS (log1p of a negative breaks)."""
    assert "weekly_clicks_trend" not in config.LOG_COLS


def test_paths_point_inside_the_project():
    """data/processed and results are resolved from the project root, so scripts work from any directory."""
    assert config.PROCESSED_DIR == config.ROOT / "data" / "processed"
    assert config.RESULTS_DIR == config.ROOT / "results"
    assert (config.ROOT / "src" / "config.py").exists()
