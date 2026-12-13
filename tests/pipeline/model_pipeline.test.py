"""Tests for src/pipeline.py, the module every model script builds on.

They use a small synthetic feature table with the same columns as the real
features_*.parquet, so they run in seconds and don't need the OULAD download.
The docstring of each test says what behaviour it protects and why that matters
for the evaluation protocol (SMOTE in training folds only, 10-fold CV repeated
25 times, mean and std of precision, recall, F1 and ROC-AUC).
"""
import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

import pipeline as pl

N_ROWS = 200


def make_features(n=N_ROWS, seed=0):
    """A fake features table: same columns and quirks as preprocess.py's output.

    at_risk is about 60% (the majority, as in OULAD) and depends on total_clicks
    and mean_score, so a working pipeline should beat chance. mean_score is blank
    for students who submitted nothing, and imd_band has 'Missing' and the raw
    '10-20' spelling.
    """
    rng = np.random.default_rng(seed)
    clicks = rng.lognormal(5, 1.2, n).round()
    score = rng.uniform(20, 100, n)
    risk = 1 / (1 + np.exp(0.01 * (clicks - 150) + 0.05 * (score - 60))) * 1.3
    at_risk = (rng.uniform(size=n) < risk).astype(int)
    submitted = rng.uniform(size=n) > 0.15
    df = pd.DataFrame({
        "code_module": rng.choice(["AAA", "BBB", "CCC"], n),
        "code_presentation": rng.choice(["2013J", "2014B"], n),
        "id_student": np.arange(n),
        "gender": rng.choice(["M", "F"], n),
        "region": rng.choice(["Scotland", "Wales", "London Region"], n),
        "highest_education": rng.choice(pl.ORDINAL_ORDERS["highest_education"], n),
        "imd_band": rng.choice(["0-10%", "10-20", "50-60%", "90-100%", "Missing"], n),
        "age_band": rng.choice(pl.ORDINAL_ORDERS["age_band"], n),
        "disability": rng.choice(["N", "Y"], n),
        "num_of_prev_attempts": rng.integers(0, 3, n),
        "studied_credits": rng.choice([30, 60, 120], n),
        "date_registration": rng.integers(-100, 10, n).astype(float),
        "n_assess_submitted": submitted.astype(int),
        "mean_score": np.where(submitted, score, np.nan),
        "no_assessment_submitted": (~submitted).astype(int),
        "total_clicks": clicks,
        "clicks_forumng": (clicks * 0.2).round(),
        "weekly_clicks_trend": rng.normal(0, 5, n),
        "at_risk": at_risk,
    })
    return df


@pytest.fixture
def features_dir(tmp_path):
    """Write the fake table as features_drop.parquet and features_keep.parquet; return the folder."""
    df = make_features()  # noqa: F841  (read by duckdb below)
    for mode in ("drop", "keep"):
        duckdb.sql(f"COPY (SELECT * FROM df) TO '{tmp_path / f'features_{mode}.parquet'}' (FORMAT parquet)")
    return tmp_path


@pytest.fixture
def Xy(features_dir):
    """X and y as a model script would load them."""
    return pl.load_features("drop", features_dir)


class SpyClassifier(LogisticRegression):
    """Logistic regression that records what it was trained and asked to predict on.

    Used to check, from inside the pipeline, that SMOTE resamples the training
    data and leaves the test data alone. The log is a class attribute so it
    survives the cloning cross_validate does (with n_jobs=1).
    """
    log = []

    def fit(self, X, y, **kw):
        SpyClassifier.log.append(("fit", len(y), np.bincount(y, minlength=2).tolist()))
        return super().fit(X, y, **kw)

    def predict(self, X):
        SpyClassifier.log.append(("predict", len(X), None))
        return super().predict(X)

    def predict_proba(self, X):
        SpyClassifier.log.append(("predict", len(X), None))
        return super().predict_proba(X)

    def decision_function(self, X):   # what the ROC-AUC scorer calls for linear models
        SpyClassifier.log.append(("predict", len(X), None))
        return super().decision_function(X)


# ---- load_features ----------------------------------------------------------

def test_load_features_splits_off_label_and_ids(Xy):
    """X has no identifiers or label (a model must never see id_student or the answer), and y is the 0/1 label."""
    X, y = Xy
    for col in ["at_risk", "id_student", "code_module", "code_presentation"]:
        assert col not in X.columns
    assert len(X) == len(y) == N_ROWS
    assert set(y.unique()) <= {0, 1}


def test_load_features_can_keep_module_as_feature(features_dir):
    """include_module=True keeps code_module (modules differ in length and VLE use) but still drops the other ids."""
    X, _ = pl.load_features("keep", features_dir, include_module=True)
    assert "code_module" in X.columns
    assert "id_student" not in X.columns and "code_presentation" not in X.columns


def test_load_features_fixes_imd_band_spelling(Xy):
    """OULAD writes one deprivation band as '10-20' instead of '10-20%'; they must be the same category."""
    X, _ = Xy
    assert "10-20" not in set(X["imd_band"])
    assert "10-20%" in set(X["imd_band"])


def test_load_features_rejects_unknown_mode(features_dir):
    """Only the two datasets preprocess.py writes are accepted, so a typo fails loudly."""
    with pytest.raises(ValueError, match="drop"):
        pl.load_features("dorp", features_dir)


def test_load_features_missing_file_says_how_to_fix(tmp_path):
    """Without the processed data, the error says to run preprocess.py instead of a bare file error."""
    with pytest.raises(FileNotFoundError, match="preprocess.py"):
        pl.load_features("drop", tmp_path)


# ---- split_columns ----------------------------------------------------------

def test_split_columns_finds_categoricals(Xy):
    """Every text column, and only those, is treated as categorical."""
    X, _ = Xy
    cat, _, _ = pl.split_columns(X)
    assert set(cat) == set(pl.CATEGORICAL_COLS)


def test_split_columns_logs_counts_only_when_asked(Xy):
    """Click counts are log-transformed only with log_counts=True; the trend slope never is, because it can be negative."""
    X, _ = Xy
    _, logged, plain = pl.split_columns(X, log_counts=False)
    assert logged == []
    _, logged, plain = pl.split_columns(X, log_counts=True)
    assert set(logged) == {"total_clicks", "clicks_forumng"}
    assert "weekly_clicks_trend" in plain


# ---- make_preprocessor ------------------------------------------------------

def test_preprocessor_output_is_numeric_and_complete(Xy):
    """The output has no blanks and no text: SMOTE and every classifier need a complete numeric matrix."""
    X, _ = Xy
    Z = pl.make_preprocessor().fit_transform(X)
    assert Z.dtype.kind == "f"
    assert not np.isnan(Z).any()


def test_preprocessor_scales_numeric_columns(Xy):
    """With scale=True numeric features have mean 0 and sd 1, which LR and SVM rely on."""
    X, _ = Xy
    prep = pl.make_preprocessor(scale=True).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert Z["total_clicks"].mean() == pytest.approx(0, abs=1e-9)
    assert Z["total_clicks"].std(ddof=0) == pytest.approx(1)


def test_preprocessor_without_scaling_keeps_raw_values(Xy):
    """With scale=False and no log, numeric values pass through unchanged (trees don't need scaling)."""
    X, _ = Xy
    prep = pl.make_preprocessor(scale=False).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    np.testing.assert_allclose(Z["total_clicks"], X["total_clicks"])


def test_preprocessor_log_counts_applies_log1p(Xy):
    """log_counts=True replaces each click count with log(1 + count), which tames the long right tail."""
    X, _ = Xy
    prep = pl.make_preprocessor(scale=False, log_counts=True).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    np.testing.assert_allclose(Z["total_clicks"], np.log1p(X["total_clicks"]))


def test_imputation_uses_training_median_only():
    """A blank score is filled with the median of the data the preprocessor was fitted on (the training folds),
    never with statistics from the test fold. Otherwise test data would leak into training."""
    train = pd.DataFrame({"mean_score": [10.0, 20.0, 30.0, np.nan], "gender": ["M", "F", "M", "F"]})
    test = pd.DataFrame({"mean_score": [np.nan, 1000.0], "gender": ["M", "M"]})
    prep = pl.make_preprocessor(scale=False).fit(train)
    Z = pd.DataFrame(prep.transform(test), columns=prep.get_feature_names_out())
    assert Z["mean_score"].tolist() == [20.0, 1000.0]


def test_onehot_ignores_category_only_in_test_fold():
    """A category that never appeared in the training folds becomes all zeros instead of crashing the fold."""
    train = pd.DataFrame({"x": [1.0, 2.0], "region": ["Wales", "Scotland"]})
    test = pd.DataFrame({"x": [1.0], "region": ["Ireland"]})
    prep = pl.make_preprocessor(scale=False).fit(train)
    Z = pd.DataFrame(prep.transform(test), columns=prep.get_feature_names_out())
    assert Z[["region_Scotland", "region_Wales"]].to_numpy().tolist() == [[0.0, 0.0]]


def test_ordinal_encoding_follows_band_order():
    """With categorical_encoding='ordinal', education levels get increasing codes in their real order,
    and an unlisted value ('Missing' deprivation band) is imputed rather than raising an error."""
    X = pd.DataFrame({
        "highest_education": pl.ORDINAL_ORDERS["highest_education"],
        "imd_band": ["0-10%", "50-60%", "90-100%", "Missing", "10-20%"],
    })
    prep = pl.make_preprocessor(scale=False, categorical_encoding="ordinal").fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert Z["highest_education"].tolist() == [0, 1, 2, 3, 4]
    assert not Z["imd_band"].isna().any()
    assert Z["imd_band"].iloc[3] == np.median([0, 5, 9, 1])   # median of the known bands


def test_ordinal_encoding_one_hots_unordered_columns(Xy):
    """Ordinal mode only changes the ordered bands; gender, region and disability are still one-hot."""
    X, _ = Xy
    names = pl.make_preprocessor(categorical_encoding="ordinal").fit(X).get_feature_names_out()
    assert "age_band" in names and "imd_band" in names
    assert any(n.startswith("region_") for n in names)


def test_bad_encoding_name_raises(Xy):
    """An unknown categorical_encoding fails when fitting, instead of silently dropping columns."""
    X, _ = Xy
    with pytest.raises(ValueError, match="onehot"):
        pl.make_preprocessor(categorical_encoding="binary").fit(X)


def test_preprocessor_can_be_cloned():
    """cross_validate clones the pipeline for every fold; the clone must keep the chosen options."""
    prep = pl.make_preprocessor(scale=False, log_counts=True, categorical_encoding="ordinal")
    assert clone(prep).get_params() == prep.get_params()


# ---- make_model_pipeline ----------------------------------------------------

def test_pipeline_order_is_prep_smote_classifier():
    """SMOTE sits after preprocessing (it needs numeric, complete data) and right before the classifier."""
    pipe = pl.make_model_pipeline(LogisticRegression())
    assert [name for name, _ in pipe.steps] == ["prep", "smote", "clf"]


def test_pipeline_without_smote():
    """smote=False builds the same pipeline without oversampling, for a with/without comparison."""
    pipe = pl.make_model_pipeline(LogisticRegression(), smote=False)
    assert [name for name, _ in pipe.steps] == ["prep", "clf"]


def test_smote_balances_training_data_only(Xy):
    """When fitting, the classifier sees balanced classes (SMOTE added synthetic minority students).
    When predicting, it sees exactly the real test rows: the test fold is never oversampled."""
    X, y = Xy
    SpyClassifier.log = []
    pipe = pl.make_model_pipeline(SpyClassifier(max_iter=1000))
    pipe.fit(X.iloc[:150], y.iloc[:150])
    pipe.predict_proba(X.iloc[150:])
    (_, n_fit, counts), *preds = SpyClassifier.log
    assert counts[0] == counts[1]
    assert n_fit == 2 * max(np.bincount(y.iloc[:150]))
    assert {n for _, n, _ in preds} == {50}


# ---- run_repeated_cv --------------------------------------------------------

def test_cv_returns_one_row_per_fold_and_repeat(Xy):
    """n_splits x n_repeats rows, numbered by repeat and fold, with all four metrics between 0 and 1."""
    X, y = Xy
    folds = pl.run_repeated_cv(pl.make_model_pipeline(LogisticRegression()), X, y,
                               n_splits=5, n_repeats=3, n_jobs=1)
    assert len(folds) == 15
    assert folds["repeat"].tolist() == [r for r in range(3) for _ in range(5)]
    assert folds["fold"].tolist() == list(range(5)) * 3
    for m in pl.METRICS:
        assert folds[m].between(0, 1).all()


def test_cv_never_oversamples_test_folds(Xy):
    """Across every CV split, each prediction call gets exactly one real test fold (200 rows / 5 = 40)
    and every training call is balanced. This is the 'SMOTE in training, not testing' requirement."""
    X, y = Xy
    SpyClassifier.log = []
    pl.run_repeated_cv(pl.make_model_pipeline(SpyClassifier(max_iter=1000)), X, y,
                       n_splits=5, n_repeats=2, n_jobs=1)
    fits = [e for e in SpyClassifier.log if e[0] == "fit"]
    preds = {e[1] for e in SpyClassifier.log if e[0] == "predict"}
    assert len(fits) == 10
    assert all(c[0] == c[1] for _, _, c in fits)
    assert preds == {40}


def test_cv_is_reproducible_and_shuffles_change_with_seed(Xy):
    """The same random_state gives identical results (reproducible), a different one gives different
    folds, and the repeats within one run are not copies of each other (each trial is a new shuffle)."""
    X, y = Xy
    pipe = pl.make_model_pipeline(LogisticRegression())
    a = pl.run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=1, n_jobs=1)
    b = pl.run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=1, n_jobs=1)
    c = pl.run_repeated_cv(pipe, X, y, n_splits=5, n_repeats=2, random_state=2, n_jobs=1)
    pd.testing.assert_frame_equal(a[list(pl.METRICS)], b[list(pl.METRICS)])
    assert not np.allclose(a["roc_auc"], c["roc_auc"])
    assert not np.allclose(a.loc[a.repeat == 0, "roc_auc"].to_numpy(), a.loc[a.repeat == 1, "roc_auc"].to_numpy())


def test_cv_learns_signal(Xy):
    """On data where clicks and scores drive the label, the full pipeline beats chance (ROC-AUC > 0.5).
    A sanity check that features, labels and folds are lined up correctly."""
    X, y = Xy
    folds = pl.run_repeated_cv(pl.make_model_pipeline(LogisticRegression()), X, y,
                               n_splits=5, n_repeats=2, n_jobs=1)
    assert folds["roc_auc"].mean() > 0.6


# ---- summarize --------------------------------------------------------------

def test_summarize_mean_and_std():
    """Mean and std are over all folds; std_trial_means is the spread of the per-repeat averages.
    Checked against values worked out by hand."""
    folds = pd.DataFrame({"repeat": [0, 0, 1, 1], "fold": [0, 1, 0, 1],
                          **{m: [0.2, 0.4, 0.6, 0.8] for m in pl.METRICS}})
    s = pl.summarize(folds)
    assert list(s.index) == list(pl.METRICS)
    assert s.loc["f1", "mean"] == pytest.approx(0.5)
    assert s.loc["f1", "std"] == pytest.approx(np.std([0.2, 0.4, 0.6, 0.8], ddof=1))
    assert s.loc["f1", "std_trial_means"] == pytest.approx(np.std([0.3, 0.7], ddof=1))


# ---- save_results and run_experiment ----------------------------------------

def test_save_results_writes_three_files(tmp_path):
    """Per-fold scores, the summary and the config are saved, so every number can be traced and reproduced."""
    folds = pd.DataFrame({"repeat": [0, 1], "fold": [0, 0], **{m: [0.5, 0.7] for m in pl.METRICS}})
    paths = pl.save_results("demo", folds, pl.summarize(folds), {"seed": 1}, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demo_config.json", "demo_folds.csv", "demo_summary.csv"]
    assert json.loads(paths["config"].read_text()) == {"seed": 1}
    assert len(pd.read_csv(paths["folds"])) == 2
    assert pd.read_csv(paths["summary"], index_col="metric").loc["f1", "mean"] == pytest.approx(0.6)


def test_run_experiment_end_to_end(features_dir, tmp_path, capsys):
    """One call loads the data, runs repeated CV, prints the summary and saves results/<name>_<mode>_*.
    This is the call each model script will make."""
    results = tmp_path / "results"
    folds, summary = pl.run_experiment("logreg", LogisticRegression(), mode="keep", log_counts=True,
                                       n_splits=5, n_repeats=2, n_jobs=1,
                                       processed_dir=features_dir, results_dir=results)
    assert len(folds) == 10
    assert list(summary.index) == list(pl.METRICS)
    assert {p.name for p in results.iterdir()} == {"logreg_keep_folds.csv", "logreg_keep_summary.csv",
                                                   "logreg_keep_config.json"}
    config = json.loads((results / "logreg_keep_config.json").read_text())
    assert config["log_counts"] is True and config["n_repeats"] == 2 and config["n_samples"] == N_ROWS
    assert "roc_auc" in capsys.readouterr().out
