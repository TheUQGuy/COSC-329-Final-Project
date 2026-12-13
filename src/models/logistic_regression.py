"""Logistic regression: the first, and most interpretable, at-risk model.

    python models/logistic_regression.py

For each feature table (drop and keep) it:
  1. runs the shared protocol: preprocess -> SMOTE -> logistic regression,
     10-fold stratified CV repeated 25 times (src/experiment.py), and saves
     results/logreg_<mode>_folds.csv, _summary.csv and _config.json;
  2. fits the same pipeline once on all the data and saves the coefficients to
     results/logreg_<mode>_coefficients.csv, to explain what the model learned.
     (The CV scores measure performance; this single fit is only for reading the
     weights, never for scoring.)

How it works: the model gives each student a score
    z = intercept + w1*x1 + w2*x2 + ...
and turns it into a probability of being at risk with the sigmoid 1 / (1 + e^-z).
Training picks the weights w that make the observed outcomes most likely, minus
an L2 penalty that keeps weights small. Because every feature is standardised,
a weight is the change in log-odds of being at risk for a one-standard-deviation
increase in that feature, so weights can be compared directly.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import pipeline.config as config
from pipeline.dataset import load_features
from pipeline.experiment import run_experiment
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor

# ==== HYPERPARAMETERS ========================================================
NAME = "logreg"
MODES = ("drop", "keep")   # run on both feature tables (see FEATURES.md)

# Model
PENALTY = "l2"        # ridge penalty: shrinks weights, stabilises correlated click features
C = 1.0               # inverse penalty strength: smaller = stronger shrinkage (1.0 = sklearn default)
SOLVER = "lbfgs"      # standard solver for L2 on a dense matrix of this size
MAX_ITER = 2000       # enough iterations to converge on ~30k students
CLASS_WEIGHT = None   # no re-weighting: SMOTE already balances the training folds

# Preprocessing (shared transformer, see src/pipeline/preprocessing.py)
SCALE = True                   # LR needs it: the penalty and the weights assume comparable scales
LOG_COUNTS = True              # click counts are heavily right-skewed; log1p makes them closer to linear
CATEGORICAL_ENCODING = "onehot"
INCLUDE_MODULE = False         # keep the model about the student, not which module they took
SMOTE_ON = True
# =============================================================================


def make_classifier(random_state: int = config.RANDOM_STATE) -> LogisticRegression:
    """The logistic regression with the hyperparameters above."""
    return LogisticRegression(penalty=PENALTY, C=C, solver=SOLVER, max_iter=MAX_ITER,
                              class_weight=CLASS_WEIGHT, random_state=random_state)


def preprocessing_options() -> dict:
    """The preprocessing keyword arguments shared by run_experiment and fit_coefficients."""
    return {"scale": SCALE, "log_counts": LOG_COUNTS, "categorical_encoding": CATEGORICAL_ENCODING}


def build_pipeline(classifier=None):
    """preprocess -> SMOTE -> logistic regression, with this script's settings."""
    return make_model_pipeline(classifier or make_classifier(),
                               make_preprocessor(**preprocessing_options()), smote=SMOTE_ON)


def coefficient_table(fitted_pipeline) -> pd.DataFrame:
    """Turn a fitted pipeline's weights into a readable table, largest effect first.

    coef        change in log-odds of being at risk per 1 SD increase (or for
                being in that category, for one-hot columns)
    odds_ratio  e^coef: >1 raises the odds of being at risk, <1 lowers them.
                1.5 means 50% higher odds; 0.6 means 40% lower odds.
    """
    names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    coef = fitted_pipeline.named_steps["clf"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coef": coef, "odds_ratio": np.exp(coef)})
    table["direction"] = np.where(coef > 0, "raises risk", "lowers risk")
    return table.reindex(table["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def fit_coefficients(mode: str, processed_dir=None, results_dir=None) -> pd.DataFrame:
    """Fit the pipeline once on all students in a table and save the coefficient table."""
    X, y = load_features(mode, processed_dir, INCLUDE_MODULE)
    pipe = build_pipeline().fit(X, y)
    table = coefficient_table(pipe)
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{NAME}_{mode}_coefficients.csv", index=False)
    return table


def main(modes=MODES, processed_dir=None, results_dir=None, **cv_overrides):
    """Run the CV protocol and the coefficient fit for each mode. cv_overrides lets
    tests shrink n_splits / n_repeats; normal runs use the values in config.py."""
    results = {}
    for mode in modes:
        folds, summary = run_experiment(NAME, make_classifier(), mode=mode,
                                        include_module=INCLUDE_MODULE, smote=SMOTE_ON,
                                        processed_dir=processed_dir, results_dir=results_dir,
                                        **preprocessing_options(), **cv_overrides)
        table = fit_coefficients(mode, processed_dir, results_dir)
        print("Top 10 coefficients (standardised; odds ratio = e^coef):")
        print(table.head(10).round(3).to_string(index=False), "\n")
        results[mode] = (folds, summary, table)
    return results


if __name__ == "__main__":
    main()
