"""Tests for models/xgboost_model.py.

They run the real script on the small synthetic feature table from fakes.py, with
fewer boosting rounds and folds so they finish in seconds. Each docstring says
what behaviour the test protects and why it matters when presenting the model.
"""
import numpy as np
import pytest
import xgboost

import xgboost_model as xgb


@pytest.fixture(autouse=True)
def fewer_rounds(monkeypatch):
    """Use 30 boosting rounds instead of 300 so the tests are fast; everything else is unchanged."""
    monkeypatch.setattr(xgb, "N_ESTIMATORS", 30)


def test_module_name_does_not_hide_the_xgboost_package():
    """The script is called xgboost_model.py, so `import xgboost` still gets the real library."""
    assert hasattr(xgboost, "XGBClassifier")


def test_classifier_uses_the_hyperparameters_at_the_top():
    """The model is built from the constants at the top of the script, so what the
    write-up lists is exactly what was run."""
    p = xgb.make_classifier().get_params()
    assert (p["n_estimators"], p["learning_rate"], p["max_depth"], p["min_child_weight"],
            p["subsample"], p["colsample_bytree"], p["reg_lambda"], p["gamma"],
            p["tree_method"], p["scale_pos_weight"]) == \
        (xgb.N_ESTIMATORS, xgb.LEARNING_RATE, xgb.MAX_DEPTH, xgb.MIN_CHILD_WEIGHT,
         xgb.SUBSAMPLE, xgb.COLSAMPLE_BYTREE, xgb.REG_LAMBDA, xgb.GAMMA,
         xgb.TREE_METHOD, xgb.SCALE_POS_WEIGHT)


def test_no_class_reweighting_on_top_of_smote():
    """Balancing is done once, by SMOTE. scale_pos_weight above 1 would correct the imbalance twice."""
    assert xgb.SMOTE_ON is True
    assert xgb.SCALE_POS_WEIGHT == 1.0


def test_single_threaded_inside_parallel_cv():
    """The CV already runs folds on every core; one thread per model avoids oversubscribing the CPU."""
    assert xgb.make_classifier().get_params()["n_jobs"] == 1


def test_no_scaling_or_log_for_trees():
    """Trees split on thresholds, so scaling or log-transforming gives the same splits."""
    assert xgb.preprocessing_options()["scale"] is False
    assert xgb.preprocessing_options()["log_counts"] is False


def test_same_seed_gives_the_same_model(Xy):
    """Row and column subsampling are seeded, so a rerun gives identical predictions."""
    X, y = Xy
    a = xgb.build_pipeline().fit(X, y).predict_proba(X)
    b = xgb.build_pipeline().fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_gain_importances_cover_every_input_and_sum_to_one(Xy):
    """One row per model input (one-hot columns separately), sorted largest first, summing to 1."""
    X, y = Xy
    pipe = xgb.build_pipeline().fit(X, y)
    table = xgb.gain_importances(pipe)
    assert len(table) == len(pipe.named_steps["prep"].get_feature_names_out())
    assert table["gain_importance"].is_monotonic_decreasing
    assert table["gain_importance"].sum() == pytest.approx(1.0, abs=1e-5)


def test_gain_importances_find_the_known_signal(Xy):
    """In the fake data the label depends on clicks and score, so those must rank near the top."""
    X, y = Xy
    top = set(xgb.gain_importances(xgb.build_pipeline().fit(X, y))["feature"].head(3))
    assert "total_clicks" in top or "clicks_forumng" in top
    assert "mean_score" in top


def test_main_writes_cv_results_and_importances(features_dir, tmp_path):
    """One run produces the CV results and both importance tables for each mode."""
    out = tmp_path / "results"
    results = xgb.main(modes=("drop",), processed_dir=features_dir, results_dir=out,
                       n_splits=3, n_repeats=2, n_jobs=1)
    assert {p.name for p in out.iterdir()} == {
        "xgb_drop_folds.csv", "xgb_drop_summary.csv", "xgb_drop_config.json",
        "xgb_drop_importances.csv", "xgb_drop_permutation.csv"}
    folds, summary, tables = results["drop"]
    assert len(folds) == 6
    assert summary.loc["roc_auc", "mean"] > 0.6
    assert set(tables) == {"gain", "permutation"}


def test_main_runs_both_modes_by_default():
    """By default the script runs on both feature tables, like the other models."""
    assert xgb.MODES == ("drop", "keep")
