"""Shared fixtures for the visualization tests.

results_dir runs two real model scripts (logistic regression and naive Bayes) on
the small synthetic table, with a tiny CV, so every figure is drawn from genuine
results files. processed_dir holds that table, for the correlation heatmap.
"""
import pytest


@pytest.fixture(scope="session")
def processed_dir(tmp_path_factory):
    """The fake feature table written as both processed parquet files."""
    import duckdb
    from fakes import make_features
    processed = tmp_path_factory.mktemp("viz_processed")
    df = make_features()  # noqa: F841 (read by duckdb)
    for mode in ("drop", "keep"):
        duckdb.sql(f"COPY (SELECT * FROM df) TO '{processed / f'features_{mode}.parquet'}' (FORMAT parquet)")
    return processed


@pytest.fixture(scope="session")
def results_dir(processed_dir, tmp_path_factory):
    """Results for logreg and nb on both tables (3 folds x 2 repeats), as the scripts write them."""
    from models import logistic_regression, naive_bayes
    results = tmp_path_factory.mktemp("viz_results")
    for module in (logistic_regression, naive_bayes):
        module.main(processed_dir=processed_dir, results_dir=results, n_splits=3, n_repeats=2, n_jobs=1)
    return results
