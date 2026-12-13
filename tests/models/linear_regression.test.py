"""Tests for models/logistic_regression.py.

They run the real script on the small synthetic feature table from fakes.py, with
fewer folds and repeats so they finish in seconds. Each docstring says what
behaviour the test protects and why it matters when presenting the model.
"""
import numpy as np
import pandas as pd
import pytest

import logistic_regression as lr
from pipeline import make_model_pipeline
from preprocessing import make_preprocessor


def test_classifier_uses_the_hyperparameters_at_the_top():
    """The classifier is built from the constants at the top of the script, so what the
    write-up lists is exactly what was run."""
    clf = lr.make_classifier()
    assert (clf.penalty, clf.C, clf.solver, clf.max_iter, clf.class_weight) == \
        (lr.PENALTY, lr.C, lr.SOLVER, lr.MAX_ITER, lr.CLASS_WEIGHT)


def test_no_class_weight_on_top_of_smote():
    """Balancing is done once, by SMOTE. Adding class_weight as well would correct the imbalance twice."""
    assert lr.SMOTE_ON is True
    assert lr.CLASS_WEIGHT is None


def test_features_are_scaled_and_log_transformed():
    """LR's penalty and its weights only make sense on comparable scales, and click counts are
    so skewed that a straight line fits them badly, so both options must be on."""
    assert lr.preprocessing_options()["scale"] is True
    assert lr.preprocessing_options()["log_counts"] is True


def test_coefficient_table_is_sorted_and_consistent(Xy):
    """One row per model input, sorted by size of effect, with odds_ratio = e^coef and a
    direction that matches the sign. This is the table used to explain the model."""
    X, y = Xy
    pipe = make_model_pipeline(lr.make_classifier(), make_preprocessor(**lr.preprocessing_options()))
    pipe.fit(X, y)
    table = lr.coefficient_table(pipe)
    assert len(table) == len(pipe.named_steps["prep"].get_feature_names_out())
    assert table["coef"].abs().is_monotonic_decreasing
    np.testing.assert_allclose(table["odds_ratio"], np.exp(table["coef"]))
    assert ((table["coef"] > 0) == (table["direction"] == "raises risk")).all()


def test_coefficients_recover_the_known_signal(Xy):
    """In the fake data, more clicks and higher scores make a student less at risk, so their
    weights must be negative. A check that the table's signs can be read at face value."""
    X, y = Xy
    pipe = make_model_pipeline(lr.make_classifier(), make_preprocessor(**lr.preprocessing_options()))
    table = lr.coefficient_table(pipe.fit(X, y)).set_index("feature")
    assert table.loc["total_clicks", "coef"] < 0
    assert table.loc["mean_score", "coef"] < 0


def test_main_writes_cv_results_and_coefficients(features_dir, tmp_path):
    """One run of the script produces the CV results and the coefficient table for each mode."""
    out = tmp_path / "results"
    results = lr.main(modes=("drop",), processed_dir=features_dir, results_dir=out,
                      n_splits=3, n_repeats=2, n_jobs=1)
    assert {p.name for p in out.iterdir()} == {
        "logreg_drop_folds.csv", "logreg_drop_summary.csv", "logreg_drop_config.json",
        "logreg_drop_coefficients.csv"}
    folds, summary, table = results["drop"]
    assert len(folds) == 6
    assert summary.loc["roc_auc", "mean"] > 0.6
    pd.testing.assert_frame_equal(pd.read_csv(out / "logreg_drop_coefficients.csv"), table,
                                  check_exact=False)


def test_main_runs_both_modes_by_default():
    """By default the script runs on both feature tables, so the drop-vs-keep comparison
    in the write-up comes from the same code."""
    assert lr.MODES == ("drop", "keep")


def test_coefficients_saved_even_if_results_dir_is_a_string(features_dir, tmp_path):
    """results_dir may be passed as a plain string path; the folder is created if needed."""
    out = tmp_path / "as_string"
    lr.fit_coefficients("keep", features_dir, str(out))
    assert (out / "logreg_keep_coefficients.csv").exists()
