"""Tests for src/models/naive_bayes.py.

They run the real script on the small synthetic feature table from fakes.py, with
fewer folds so they finish in seconds. Each docstring says what behaviour the
test protects and why it matters when presenting the model.
"""
import numpy as np
import pytest

from models import naive_bayes as nb


def test_classifier_uses_the_hyperparameters_at_the_top():
    """The model is built from the constants at the top of the script, so what the
    write-up lists is exactly what was run."""
    clf = nb.make_classifier()
    assert (clf.var_smoothing, clf.priors) == (nb.VAR_SMOOTHING, nb.PRIORS)


def test_priors_are_learned_so_smote_sets_them_to_half():
    """With PRIORS=None, NB learns P(at risk) from the training data. SMOTE balances the
    training folds, so the learned prior is 50/50: the classes start on equal terms."""
    assert nb.PRIORS is None and nb.SMOTE_ON is True


def test_learned_prior_is_balanced_after_smote(Xy):
    """Checks the claim above on data: the fitted class priors are exactly 0.5 / 0.5."""
    X, y = Xy
    clf = nb.build_pipeline().fit(X, y).named_steps["clf"]
    np.testing.assert_allclose(clf.class_prior_, [0.5, 0.5])


def test_click_counts_are_log_transformed():
    """Gaussian NB assumes a bell curve per feature; raw click counts are far too skewed for that."""
    assert nb.preprocessing_options()["log_counts"] is True


def test_scaling_does_not_change_predictions(Xy):
    """Scaling only stretches each feature's bell curves in both classes alike, so NB itself predicts
    the same either way. (With SMOTE on, scaling changes which neighbours SMOTE blends, so the
    synthetic students differ slightly; this test turns SMOTE off to isolate NB.)"""
    X, y = Xy
    scaled = nb.make_model_pipeline(nb.make_classifier(), nb.make_preprocessor(scale=True, log_counts=True),
                                    smote=False)
    raw = nb.make_model_pipeline(nb.make_classifier(), nb.make_preprocessor(scale=False, log_counts=True),
                                 smote=False)
    np.testing.assert_allclose(scaled.fit(X, y).predict_proba(X), raw.fit(X, y).predict_proba(X),
                               atol=1e-4)   # tiny gap: var_smoothing scales with the largest variance


def test_class_means_table_is_sorted_and_consistent(Xy):
    """One row per model input, sorted by size of gap, and 'higher_in' matches the sign of the gap."""
    X, y = Xy
    pipe = nb.build_pipeline().fit(X, y)
    table = nb.class_means_table(pipe)
    assert len(table) == len(pipe.named_steps["prep"].get_feature_names_out())
    assert table["gap_in_sd"].abs().is_monotonic_decreasing
    assert ((table["gap_in_sd"] > 0) == (table["higher_in"] == "at risk")).all()


def test_class_means_recover_the_known_signal(Xy):
    """In the fake data, at-risk students click less and score lower, so both gaps are negative
    and among the largest. A check that the table can be read at face value."""
    X, y = Xy
    table = nb.class_means_table(nb.build_pipeline().fit(X, y)).set_index("feature")
    assert table.loc["total_clicks", "gap_in_sd"] < 0
    assert table.loc["mean_score", "gap_in_sd"] < 0
    top = set(table.index[:4])
    assert {"total_clicks", "mean_score"} & top


def test_main_writes_cv_results_and_explanations(features_dir, tmp_path):
    """One run produces the CV results, the class-mean table and permutation importance for each mode."""
    out = tmp_path / "results"
    results = nb.main(modes=("keep",), processed_dir=features_dir, results_dir=out,
                      n_splits=3, n_repeats=2, n_jobs=1)
    assert {p.name for p in out.iterdir()} == {
        "nb_keep_folds.csv", "nb_keep_summary.csv", "nb_keep_config.json",
        "nb_keep_class_means.csv", "nb_keep_permutation.csv"}
    folds, summary, tables = results["keep"]
    assert len(folds) == 6
    assert summary.loc["roc_auc", "mean"] > 0.6
    assert set(tables) == {"class_means", "permutation"}


def test_main_runs_both_modes_by_default():
    """By default the script runs on both feature tables, like the other models."""
    assert nb.MODES == ("drop", "keep")


def test_negative_smoothing_is_rejected(Xy):
    """var_smoothing must be non-negative; a typo fails loudly instead of training nonsense."""
    X, y = Xy
    with pytest.raises(ValueError):
        nb.build_pipeline(nb.GaussianNB(var_smoothing=-1)).fit(X, y)
