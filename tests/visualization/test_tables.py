"""Tests for src/visualization/tables.py: the summary table and paired comparison."""
import pandas as pd
import pytest

from visualization import tables


def test_summary_table_shows_mean_plus_minus_std(results_dir):
    """The write-up table has one row per table and model and 'mean ± std' for each metric,
    saved as CSV and Markdown. It is also the text alternative to the bar charts."""
    wide = tables.summary_table(results_dir)
    assert list(wide.columns) == ["mode", "model", "Precision", "Recall", "F1", "ROC-AUC"]
    assert len(wide) == 4
    assert wide["ROC-AUC"].str.match(r"^\d\.\d{3} ± \d\.\d{3}$").all()
    assert wide["model"].tolist()[:2] == ["Logistic regression", "Naive Bayes"]   # display order
    md = (results_dir / "figures" / "summary_table.md").read_text()
    assert "| Table | Model | Precision | Recall | F1 | ROC-AUC |" in md


def test_paired_comparison_matches_fold_by_fold(results_dir):
    """Each pair of models is compared on identical folds: mean_diff is the average of the
    per-fold differences and share_a_better the share of folds where model a scored higher."""
    comp = tables.paired_comparison(results_dir)
    row = comp[(comp["mode"] == "drop") & (comp["model_a"] == "logreg") & (comp["model_b"] == "nb")].iloc[0]
    a = pd.read_csv(results_dir / "logreg_drop_folds.csv")["roc_auc"]
    b = pd.read_csv(results_dir / "nb_drop_folds.csv")["roc_auc"]
    assert row["mean_diff"] == pytest.approx((a - b).mean())
    assert row["share_a_better"] == pytest.approx(((a - b) > 0).mean())
    assert row["n_folds"] == 6
    assert (results_dir / "figures" / "model_comparison.csv").exists()


def test_tables_are_empty_without_results(tmp_path):
    """Nothing to summarise means empty tables, not a crash."""
    assert tables.summary_table(tmp_path).empty
    assert tables.paired_comparison(tmp_path).empty
