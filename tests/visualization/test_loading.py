"""Tests for src/visualization/loading.py: finding and reading the result files."""
from visualization import loading


def test_find_results_parses_model_and_mode(results_dir):
    """Result files are matched by name, so <model>_<mode>_summary.csv maps to (model, mode)."""
    found = loading.find_results(results_dir, "summary")
    assert set(found) == {("logreg", "drop"), ("logreg", "keep"), ("nb", "drop"), ("nb", "keep")}


def test_load_summaries_is_one_long_table(results_dir):
    """Every model x table x metric appears once, with mean, std and std_trial_means."""
    s = loading.load_summaries(results_dir)
    assert len(s) == 2 * 2 * 4
    assert {"model", "mode", "metric", "mean", "std", "std_trial_means"} <= set(s.columns)


def test_load_folds_has_one_row_per_fold(results_dir):
    """3 folds x 2 repeats for each of 2 models on 2 tables."""
    assert len(loading.load_folds(results_dir)) == 6 * 2 * 2


def test_load_oof_returns_each_model_in_display_order(results_dir):
    """Out-of-fold scores come back per model, logreg before nb, with the columns the curves need."""
    oof = loading.load_oof(results_dir, "drop")
    assert list(oof) == ["logreg", "nb"]
    assert {"y_true", "score", "score_type"} <= set(oof["nb"].columns)


def test_missing_results_give_empty_answers(tmp_path):
    """An empty folder yields empty tables, not errors."""
    assert loading.load_summaries(tmp_path).empty
    assert loading.load_folds(tmp_path).empty
    assert loading.load_oof(tmp_path, "drop") == {}
