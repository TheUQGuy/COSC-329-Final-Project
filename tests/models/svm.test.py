"""Tests for models/svm.py.

They run the real script on the small synthetic feature table from fakes.py, with
fewer folds so they finish in seconds. Each docstring says what behaviour the
test protects and why it matters when presenting the model.
"""
import numpy as np
import pytest

import svm


def test_classifier_uses_the_hyperparameters_at_the_top():
    """The SVM is built from the constants at the top of the script, so what the
    write-up lists is exactly what was run."""
    clf = svm.make_classifier()
    assert (clf.kernel, clf.C, clf.gamma, clf.probability, clf.class_weight, clf.max_iter) == \
        (svm.KERNEL, svm.C, svm.GAMMA, svm.PROBABILITY, svm.CLASS_WEIGHT, svm.MAX_ITER)


def test_no_class_weight_on_top_of_smote():
    """Balancing is done once, by SMOTE. Adding class_weight as well would correct the imbalance twice."""
    assert svm.SMOTE_ON is True
    assert svm.CLASS_WEIGHT is None


def test_features_are_scaled_and_log_transformed():
    """The RBF kernel works on distances between students. Without scaling, a feature measured
    in thousands of clicks would swamp every 0/1 flag; log stops heavy clickers dominating."""
    assert svm.preprocessing_options()["scale"] is True
    assert svm.preprocessing_options()["log_counts"] is True


def test_roc_auc_works_without_probabilities(Xy):
    """With probability=False the SVM has no predict_proba, but ROC-AUC only needs a ranking,
    which decision_function (signed distance to the boundary) provides. This keeps the CV ~5x faster."""
    X, y = Xy
    pipe = svm.build_pipeline().fit(X, y)
    assert svm.PROBABILITY is False
    scores = pipe.decision_function(X)
    assert scores.shape == (len(X),)
    assert np.isfinite(scores).all()


def test_same_seed_gives_the_same_model(Xy):
    """A rerun gives identical decision scores (reproducible results)."""
    X, y = Xy
    a = svm.build_pipeline().fit(X, y).decision_function(X)
    b = svm.build_pipeline().fit(X, y).decision_function(X)
    np.testing.assert_array_equal(a, b)


def test_support_vector_summary_counts_are_consistent(Xy):
    """Support vectors per class add up to the total, the share is between 0 and 1, and the
    number of points the SVM trained on includes SMOTE's synthetic students (balanced classes)."""
    X, y = Xy
    pipe = svm.build_pipeline().fit(X, y)
    row = svm.support_vector_summary(pipe, len(y)).iloc[0]
    assert row["support_vectors_not_at_risk"] + row["support_vectors_at_risk"] == row["n_support_vectors"]
    assert 0 < row["share_support_vectors"] <= 1
    assert row["n_real_training_students"] == len(y)
    assert row["n_training_points_after_smote"] == 2 * max(np.bincount(y))


def test_main_writes_cv_results_and_explanations(features_dir, tmp_path):
    """One run produces the CV results, permutation importance and support-vector counts for each mode."""
    out = tmp_path / "results"
    results = svm.main(modes=("drop",), processed_dir=features_dir, results_dir=out,
                       n_splits=3, n_repeats=2, n_jobs=1)
    assert {p.name for p in out.iterdir()} == {
        "svm_drop_folds.csv", "svm_drop_summary.csv", "svm_drop_config.json",
        "svm_drop_permutation.csv", "svm_drop_support_vectors.csv"}
    folds, summary, tables = results["drop"]
    assert len(folds) == 6
    assert summary.loc["roc_auc", "mean"] > 0.6
    assert set(tables["permutation"]["feature"]) >= {"mean_score", "total_clicks"}


def test_main_runs_both_modes_by_default():
    """By default the script runs on both feature tables, like the other models."""
    assert svm.MODES == ("drop", "keep")


@pytest.mark.parametrize("bad_c", [0, -1])
def test_invalid_c_is_rejected(Xy, bad_c):
    """C must be positive; a typo in the hyperparameters fails loudly instead of training nonsense."""
    X, y = Xy
    with pytest.raises(ValueError):
        svm.build_pipeline(svm.SVC(C=bad_c)).fit(X, y)
