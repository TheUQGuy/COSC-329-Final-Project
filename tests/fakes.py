"""Test helpers shared by the modelling tests (not a test file itself).

make_features() builds a small synthetic feature table with the same columns as
preprocess.py's output, so the tests run in seconds without the OULAD download.
SpyClassifier records what the classifier inside a pipeline was given, so tests
can check from the inside that SMOTE touched the training data only.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config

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
        "highest_education": rng.choice(config.ORDINAL_ORDERS["highest_education"], n),
        "imd_band": rng.choice(["0-10%", "10-20", "50-60%", "90-100%", "Missing"], n),
        "age_band": rng.choice(config.ORDINAL_ORDERS["age_band"], n),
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
