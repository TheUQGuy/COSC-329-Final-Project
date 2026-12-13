"""Tests for models/random_forest.py.

They run the real script on the small synthetic feature table from fakes.py, with
a smaller forest and fewer folds so they finish in seconds. Each docstring says
what behaviour the test protects and why it matters when presenting the model.
"""
import numpy as np
import pytest

import random_forest as rf


@pytest.fixture(autouse=True)
def small_forest(monkeypatch):
    """Use 30 trees instead of 300 so the tests are fast; everything else is unchanged."""
    monkeypatch.setattr(rf, "N_ESTIMATORS", 30)


def test_classifier_uses_the_hyperparameters_at_the_top():
    """The forest is built from the constants at the top of the script, so what the
    write-up lists is exactly what was run."""
    clf = rf.make_classifier()
    assert (clf.n_estimators, clf.max_depth, clf.min_samples_leaf, clf.max_features,
            clf.bootstrap, clf.criterion, clf.class_weight) == \
        (rf.N_ESTIMATORS, rf.MAX_DEPTH, rf.MIN_SAMPLES_LEAF, rf.MAX_FEATURES,
         rf.BOOTSTRAP, rf.CRITERION, rf.CLASS_WEIGHT)


def test_no_class_weight_on_top_of_smote():
    """Balancing is done once, by SMOTE. Adding class_weight as well would correct the imbalance twice."""
    assert rf.SMOTE_ON is True
    assert rf.CLASS_WEIGHT is None


def test_forest_runs_single_threaded_inside_parallel_cv():
    """The CV already runs folds on every core; a forest using every core too would ask
    for cores x cores threads and slow the run down."""
    assert rf.make_classifier().n_jobs == 1


def test_no_scaling_or_log_for_trees():
    """Trees split on thresholds, so scaling or log-transforming a feature gives the same
    splits. Leaving them off keeps importances in the features' own units."""
    assert rf.preprocessing_options()["scale"] is False
    assert rf.preprocessing_options()["log_counts"] is False


def test_same_seed_gives_the_same_forest(Xy):
    """The forest is seeded, so a rerun gives identical predictions (reproducible results)."""
    X, y = Xy
    a = rf.build_pipeline().fit(X, y).predict_proba(X)
    b = rf.build_pipeline().fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_impurity_importances_cover_every_input_and_sum_to_one(Xy):
    """One row per model input (one-hot columns separately), sorted largest first, summing to 1."""
    X, y = Xy
    pipe = rf.build_pipeline().fit(X, y)
    table = rf.impurity_importances(pipe)
    assert len(table) == len(pipe.named_steps["prep"].get_feature_names_out())
    assert table["impurity_importance"].is_monotonic_decreasing
    assert table["impurity_importance"].sum() == pytest.approx(1.0)


def test_permutation_importances_are_per_original_feature(Xy):
    """Permutation importance shuffles raw columns, so a categorical like region is scored
    once as a whole, not per one-hot column. Sorted largest first."""
    X, y = Xy
    pipe = rf.build_pipeline().fit(X.iloc[:150], y.iloc[:150])
    table = rf.permutation_importances(pipe, X.iloc[150:], y.iloc[150:], n_repeats=2)
    assert set(table["feature"]) == set(X.columns)
    assert table["permutation_importance"].is_monotonic_decreasing
    assert (table["permutation_std"] >= 0).all()


def test_importances_find_the_known_signal(Xy):
    """In the fake data the label depends on clicks and score, so those must come out on top.
    A check that the importance tables can be read at face value."""
    X, y = Xy
    table = rf.impurity_importances(rf.build_pipeline().fit(X, y))
    top = set(table["feature"].head(3))
    assert "total_clicks" in top or "clicks_forumng" in top
    assert "mean_score" in top


def test_main_writes_cv_results_and_importances(features_dir, tmp_path):
    """One run produces the CV results and both importance tables for each mode."""
    out = tmp_path / "results"
    results = rf.main(modes=("keep",), processed_dir=features_dir, results_dir=out,
                      n_splits=3, n_repeats=2, n_jobs=1)
    assert {p.name for p in out.iterdir()} == {
        "rf_keep_folds.csv", "rf_keep_summary.csv", "rf_keep_config.json",
        "rf_keep_importances.csv", "rf_keep_permutation.csv"}
    folds, summary, tables = results["keep"]
    assert len(folds) == 6
    assert summary.loc["roc_auc", "mean"] > 0.6
    assert set(tables) == {"impurity", "permutation"}


def test_main_runs_both_modes_by_default():
    """By default the script runs on both feature tables, like logistic regression,
    so the drop-vs-keep comparison is the same for every model."""
    assert rf.MODES == ("drop", "keep")
