"""Tests for src/preprocess.py.

Each test runs the real script on the tiny dataset in conftest.py and checks a
value that can be worked out by hand. The docstring of each test says what
behaviour it protects and why that matters for the project.
"""
import duckdb
import numpy as np
import pandas as pd
import pytest

import preprocess


@pytest.fixture
def run(raw_dir, tmp_path, monkeypatch):
    """Point the script at the tiny dataset, run it, and return a loader for its output."""
    out_dir = tmp_path / "processed"
    monkeypatch.setattr(preprocess, "RAW_DIR", raw_dir)
    monkeypatch.setattr(preprocess, "OUT_DIR", out_dir)

    def _run(mode="keep"):
        preprocess.main()
        df = duckdb.sql(f"SELECT * FROM '{out_dir / f'features_{mode}.parquet'}'").df()
        return df.set_index("id_student")

    _run.out_dir = out_dir
    return _run


# ---- Outputs ----------------------------------------------------------------

def test_writes_parquet_and_csv_for_both_modes(run):
    """Both datasets (drop and keep) are written as parquet and CSV, so either can be loaded."""
    run()
    names = sorted(p.name for p in run.out_dir.iterdir())
    assert names == ["features_drop.csv", "features_drop.parquet",
                     "features_keep.csv", "features_keep.parquet"]


def test_csv_and_parquet_contain_the_same_rows(run):
    """The CSV copy matches the parquet copy, so it doesn't matter which one a notebook reads."""
    run()
    pq = duckdb.sql(f"SELECT * FROM '{run.out_dir / 'features_keep.parquet'}'").df()
    csv = pd.read_csv(run.out_dir / "features_keep.csv")
    assert list(pq.columns) == list(csv.columns)
    assert len(pq) == len(csv)


def test_one_row_per_enrolment(run):
    """Each (module, presentation, student) appears exactly once: one feature vector per sample."""
    df = run().reset_index()
    assert not df.duplicated(["code_module", "code_presentation", "id_student"]).any()


def test_missing_raw_file_gives_a_clear_error(run, raw_dir):
    """If a CSV is missing, the error says which file and how to download it, instead of a SQL error."""
    (raw_dir / "vle.csv").unlink()
    with pytest.raises(FileNotFoundError, match="download_oulad.py"):
        run()


# ---- Label and leakage ------------------------------------------------------

def test_label_is_fail_or_withdrawn(run):
    """at_risk is 1 for Fail and Withdrawn and 0 for Pass and Distinction (the binary target)."""
    df = run()
    assert df["at_risk"].to_dict() == {1: 0, 2: 1, 3: 1, 4: 1, 5: 0}


def test_no_leaky_columns(run):
    """final_result and date_unregistration never appear as features: both give away the answer."""
    df = run()
    assert "final_result" not in df.columns
    assert "date_unregistration" not in df.columns


def test_drop_mode_removes_only_early_withdrawals(run):
    """'drop' removes students who unregistered by the cut-off (student 3, day 40) but keeps
    student 4, who unregistered after it (day 100) and still looked enrolled at the midterm."""
    df = run("drop")
    assert 3 not in df.index
    assert {1, 2, 4, 5} <= set(df.index)


def test_keep_mode_keeps_early_withdrawals_as_at_risk(run):
    """'keep' includes the early withdrawal (student 3) as a positive, for the drop-vs-keep comparison."""
    df = run("keep")
    assert df.loc[3, "at_risk"] == 1
    assert len(df) == 5


# ---- Assessments ------------------------------------------------------------

def test_only_assessments_due_by_cutoff_are_counted(run):
    """Assessment 4 (due day 90) and the exam are ignored: only TMAs/CMAs due by day 60 count."""
    assert run().loc[1, "n_assess_due"] == 3


def test_submission_after_cutoff_counts_as_missed(run):
    """Student 2 submitted on day 61. At the midterm we couldn't know that, so it's a miss."""
    row = run().loc[2]
    assert row["n_assess_submitted"] == 0
    assert row["n_assess_missed"] == 3
    assert row["no_assessment_submitted"] == 1


def test_late_submissions_and_days_early(run):
    """Student 1 handed in assessment 3 two days late. Days early are (2 + 0 - 2) / 3 = 0."""
    row = run().loc[1]
    assert row["n_assess_late"] == 1
    assert row["mean_days_early"] == pytest.approx(0.0)


def test_score_features(run):
    """Student 1's scores are 80, 60, 70: mean 70, min 60. The TMA mean is 75 and the CMA mean 60.
    The day-85 score of 99 is after the cut-off and must not leak in."""
    row = run().loc[1]
    assert row["mean_score"] == pytest.approx(70)
    assert row["min_score"] == 60
    assert row["mean_tma_score"] == pytest.approx(75)
    assert row["mean_cma_score"] == pytest.approx(60)


def test_weighted_score(run):
    """Weighted by assessment weight: (80*50 + 60*0 + 70*50) / 100 = 75."""
    assert run().loc[1, "weighted_score"] == pytest.approx(75)


def test_weighted_score_counts_missed_as_zero(run):
    """Student 5 only submitted assessment 1 (score 100, weight 50) out of 100 weight due,
    so the missing-as-zero score is 50 while the plain weighted score is 100."""
    row = run().loc[5]
    assert row["weighted_score"] == pytest.approx(100)
    assert row["weighted_score_missing_as_zero"] == pytest.approx(50)


def test_scores_are_blank_not_zero_when_nothing_submitted(run):
    """No submission means 'no score yet', which is different from scoring 0, so scores are NaN."""
    row = run().loc[2]
    assert np.isnan(row["mean_score"])
    assert np.isnan(row["weighted_score"])


# ---- VLE clicks -------------------------------------------------------------

def test_clicks_after_cutoff_are_ignored(run):
    """Student 1's 100 forum clicks on day 70 are after the cut-off. Total is 4 + 5 + 3 + 2 = 14."""
    row = run().loc[1]
    assert row["total_clicks"] == 14
    assert row["clicks_forumng"] == 5


def test_clicks_by_activity_type(run):
    """Clicks split by activity type, and types not in ACTIVITY_TYPES (glossary) go to clicks_other."""
    row = run().loc[1]
    assert row["clicks_oucontent"] == 3
    assert row["clicks_resource"] == 4
    assert row["clicks_other"] == 2
    assert row["clicks_quiz"] == 0


def test_activity_timing_features(run):
    """Student 1 was active on 4 days (one before the start), last on day 59. Only the day-59
    clicks fall in the last 14 days."""
    row = run().loc[1]
    assert row["active_days"] == 4
    assert row["clicks_before_start"] == 4
    assert row["clicks_last_14_days"] == 2
    assert row["days_since_last_activity"] == 1
    assert row["clicks_per_active_day"] == pytest.approx(14 / 4)


def test_weekly_trend_uses_complete_weeks_with_zeros(run):
    """Weekly clicks for student 1 over the 8 complete weeks (days 0-55) are [5, 3, 0, 0, 0, 0, 0, 0].
    Quiet weeks count as 0, and the partial week 8 (day 59) is left out. The slope is negative,
    which is the 'disengaging' signal."""
    row = run().loc[1]
    weekly = [5, 3, 0, 0, 0, 0, 0, 0]
    assert row["clicks_per_week"] == pytest.approx(np.mean(weekly))
    assert row["weekly_clicks_trend"] == pytest.approx(np.polyfit(range(8), weekly, 1)[0])
    assert row["weekly_clicks_trend"] < 0


def test_student_with_no_clicks_gets_zeros_and_flag(run):
    """Student 2 never logged in: counts are 0, not blank, and no_vle_activity flags it.
    days_since_last_activity is CUTOFF_DAY + 1, meaning 'longer than the whole window'."""
    row = run().loc[2]
    assert row["total_clicks"] == 0
    assert row["clicks_forumng"] == 0
    assert row["no_vle_activity"] == 1
    assert row["days_since_last_activity"] == preprocess.CUTOFF_DAY + 1


# ---- Demographics and settings ----------------------------------------------

def test_missing_values_are_read_from_question_marks(run):
    """OULAD writes missing values as '?'. A missing imd_band becomes 'Missing' and a missing
    registration date becomes NaN, rather than the literal text '?'."""
    df = run()
    assert df.loc[2, "imd_band"] == "Missing"
    assert pd.isna(df.loc[5, "date_registration"])


def test_cutoff_is_configurable(run, monkeypatch):
    """Changing CUTOFF_DAY changes what counts. At day 25 only assessment 1 is due, and student 3
    (unregistered day 40) is no longer an early withdrawal, so 'drop' keeps them."""
    monkeypatch.setattr(preprocess, "CUTOFF_DAY", 25)
    df = run("drop")
    assert df.loc[1, "n_assess_due"] == 1
    assert 3 in df.index
