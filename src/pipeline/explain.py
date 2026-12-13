"""Model explanation that works for any fitted pipeline.

    holdout_split()            stratified train/test split for explanation fits
    permutation_importances()  drop in held-out ROC-AUC when each raw feature is shuffled

Used by the tree models (random forest, XGBoost), which have no coefficients.
These fits are only for explaining a model; performance always comes from the
repeated cross-validation in evaluation.py.
"""
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from pipeline import config

PERMUTATION_TEST_SIZE = 0.2    # share of students held out to measure permutation importance
PERMUTATION_REPEATS = 5        # shuffles per feature (averaged)


def holdout_split(X, y, test_size: float = PERMUTATION_TEST_SIZE,
                  random_state: int = config.RANDOM_STATE):
    """Stratified split into (X_train, X_test, y_train, y_test), same at-risk rate in both."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def permutation_importances(fitted_pipeline, X_test, y_test, n_repeats: int = PERMUTATION_REPEATS,
                            random_state: int = config.RANDOM_STATE,
                            n_jobs: int | None = None) -> pd.DataFrame:
    """Drop in held-out ROC-AUC when each ORIGINAL feature is shuffled, largest first.

    Shuffling a raw column (before one-hot encoding) scores a categorical like
    region as one feature. Near 0 = the model doesn't rely on it; negative =
    noise. Correlated features share credit: shuffling one leaves its twin.
    n_jobs=None uses config.n_jobs() (the OULAD_N_JOBS setting).
    """
    result = permutation_importance(fitted_pipeline, X_test, y_test, scoring="roc_auc",
                                    n_repeats=n_repeats, random_state=random_state,
                                    n_jobs=config.n_jobs() if n_jobs is None else n_jobs)
    table = pd.DataFrame({"feature": X_test.columns,
                          "permutation_importance": result.importances_mean,
                          "permutation_std": result.importances_std})
    return table.sort_values("permutation_importance", ascending=False, ignore_index=True)
