"""Repeated stratified cross-validation and the mean/std summary of its scores.

    run_repeated_cv()       10-fold CV repeated 25 times, one row of metrics per fold
    summarize()             mean and std of precision, recall, F1, ROC-AUC
    out_of_fold_scores()    one extra 10-fold pass that keeps every student's test-fold
                            score, for ROC and precision-recall curves
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from pipeline import config


def run_repeated_cv(pipeline, X, y, n_splits: int = config.N_SPLITS,
                    n_repeats: int = config.N_REPEATS,
                    random_state: int = config.RANDOM_STATE, n_jobs: int | None = None) -> pd.DataFrame:
    """Stratified k-fold CV repeated with a fresh shuffle each time.

    Returns one row per (repeat, fold) with the four test-fold metrics plus fit
    and score times. Stratifying keeps the at-risk rate the same in every fold.
    The pipeline is cloned for each fold, so nothing carries over between folds.
    n_jobs=None uses config.n_jobs() (the OULAD_N_JOBS setting).
    """
    n_jobs = config.n_jobs() if n_jobs is None else n_jobs
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=list(config.METRICS), n_jobs=n_jobs,
                            pre_dispatch="n_jobs", error_score="raise")
    n = n_splits * n_repeats
    return pd.DataFrame({
        "repeat": np.arange(n) // n_splits,
        "fold": np.arange(n) % n_splits,
        **{m: scores[f"test_{m}"] for m in config.METRICS},
        "fit_time": scores["fit_time"],
        "score_time": scores["score_time"],
    })


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric.

    mean             average over all folds of all repeats
    std              spread over all folds (how much one test fold can vary)
    std_trial_means  spread of the per-repeat averages (how much a whole
                     10-fold run depends on its shuffle); usually much smaller
    """
    metrics = list(config.METRICS)
    trial_means = folds.groupby("repeat")[metrics].mean()
    return pd.DataFrame({
        "mean": folds[metrics].mean(),
        "std": folds[metrics].std(ddof=1),
        "std_trial_means": trial_means.std(ddof=1),
    }).rename_axis("metric")


def out_of_fold_scores(pipeline, X, y, n_splits: int = config.N_SPLITS,
                       random_state: int = config.RANDOM_STATE, n_jobs: int | None = None) -> pd.DataFrame:
    """Every student's score from the fold where they were in the TEST set.

    One stratified 10-fold pass (the first shuffle), with the same pipeline, so
    SMOTE still only touches training folds. The score is the predicted
    probability of being at risk, or the SVM's decision value when the model has
    no probabilities; either way higher = more at risk, which is all ROC and
    precision-recall curves need. Returns columns y_true, score, fold.
    """
    n_jobs = config.n_jobs() if n_jobs is None else n_jobs
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    method = "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"
    try:
        raw = cross_val_predict(pipeline, X, y, cv=cv, method=method, n_jobs=n_jobs, pre_dispatch="n_jobs")
    except AttributeError:   # e.g. SVC(probability=False) advertises predict_proba lazily
        method = "decision_function"
        raw = cross_val_predict(pipeline, X, y, cv=cv, method=method, n_jobs=n_jobs, pre_dispatch="n_jobs")
    score = raw[:, 1] if raw.ndim == 2 else raw
    fold = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(cv.split(X, y)):
        fold[test] = i
    return pd.DataFrame({"y_true": np.asarray(y), "score": score, "fold": fold,
                         "score_type": method}, index=X.index)
