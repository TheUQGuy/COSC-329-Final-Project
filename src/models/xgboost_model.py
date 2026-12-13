"""XGBoost: gradient-boosted trees, each one fixing the mistakes of the ones before.

    python models/xgboost_model.py

(Named xgboost_model.py, not xgboost.py, so it can't hide the xgboost package.)

For each feature table (drop and keep) it:
  1. runs the shared protocol: preprocess -> SMOTE -> XGBoost, 10-fold stratified
     CV repeated 25 times (src/experiment.py), and saves
     results/xgb_<mode>_folds.csv, _summary.csv and _config.json;
  2. explains what the model learned:
       results/xgb_<mode>_importances.csv  gain importance per model input: the average
                                           improvement in the loss from splits on it
                                           (from a fit on all data)
       results/xgb_<mode>_permutation.csv  drop in held-out ROC-AUC when one original
                                           feature is shuffled (src/explain.py)
     The CV scores measure performance; these fits are only for explanation.

How it works: start from the same guess for everyone. Fit a small tree to the
errors (the gradient of the log-loss), add a fraction of it (the learning
rate) to every student's score, and repeat. Each tree is shallow and weak on
its own; together, 300 of them correct each other step by step. Random forest
averages independent deep trees to cut variance; boosting adds dependent
shallow trees to cut bias.
"""
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from pipeline import config
from pipeline.dataset import load_features
from pipeline.experiment import run_experiment
from pipeline.explain import holdout_split, permutation_importances
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor

# ==== HYPERPARAMETERS ========================================================
NAME = "xgb"
MODES = ("drop", "keep")   # run on both feature tables (see FEATURES.md)

# Model
N_ESTIMATORS = 300        # boosting rounds (trees added one after another)
LEARNING_RATE = 0.05      # how much of each new tree is added: small = slower but steadier
MAX_DEPTH = 4             # shallow trees: each captures up to 4-way interactions
MIN_CHILD_WEIGHT = 1      # minimum (hessian) weight in a leaf; xgboost default
SUBSAMPLE = 0.8           # each tree sees a random 80% of training students
COLSAMPLE_BYTREE = 0.8    # ... and a random 80% of the features
REG_LAMBDA = 1.0          # L2 penalty on leaf values (xgboost default)
GAMMA = 0.0               # minimum loss reduction to make a split (0 = no extra pruning)
TREE_METHOD = "hist"      # fast histogram-based split finding
OBJECTIVE = "binary:logistic"
EVAL_METRIC = "logloss"
SCALE_POS_WEIGHT = 1.0    # no re-weighting: SMOTE already balances the training folds
TREE_N_JOBS = 1           # one thread per model; the CV runs folds in parallel instead

# Preprocessing (shared transformer, see src/preprocessing.py)
SCALE = False                  # trees split on thresholds, so scale doesn't change them
LOG_COUNTS = False             # log is monotonic: same splits
CATEGORICAL_ENCODING = "onehot"
INCLUDE_MODULE = False         # same as LR and RF, so the models are comparable
SMOTE_ON = True
# =============================================================================


def make_classifier(random_state: int = config.RANDOM_STATE) -> XGBClassifier:
    """The XGBoost classifier with the hyperparameters above."""
    return XGBClassifier(n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE,
                         max_depth=MAX_DEPTH, min_child_weight=MIN_CHILD_WEIGHT,
                         subsample=SUBSAMPLE, colsample_bytree=COLSAMPLE_BYTREE,
                         reg_lambda=REG_LAMBDA, gamma=GAMMA, tree_method=TREE_METHOD,
                         objective=OBJECTIVE, eval_metric=EVAL_METRIC,
                         scale_pos_weight=SCALE_POS_WEIGHT, importance_type="gain",
                         n_jobs=TREE_N_JOBS, random_state=random_state)


def preprocessing_options() -> dict:
    """The preprocessing keyword arguments shared by run_experiment and the importance fits."""
    return {"scale": SCALE, "log_counts": LOG_COUNTS, "categorical_encoding": CATEGORICAL_ENCODING}


def build_pipeline(classifier=None):
    """preprocess -> SMOTE -> XGBoost, with this script's settings."""
    return make_model_pipeline(classifier or make_classifier(),
                               make_preprocessor(**preprocessing_options()), smote=SMOTE_ON)


def gain_importances(fitted_pipeline) -> pd.DataFrame:
    """Normalised gain per model input (one-hot columns separately), largest first.

    Gain = average improvement in the training loss from the splits that use a
    feature. Sums to 1 (features never used get 0). Measured on training data.
    """
    names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    gain = fitted_pipeline.named_steps["clf"].feature_importances_
    table = pd.DataFrame({"feature": names, "gain_importance": gain})
    return table.sort_values("gain_importance", ascending=False, ignore_index=True)


def fit_importances(mode: str, processed_dir=None, results_dir=None) -> dict:
    """Compute both importance tables for one feature table and save them.

    Gain comes from a fit on all students. Permutation importance needs unseen
    students, so it uses a separate fit on a stratified 80/20 split.
    """
    X, y = load_features(mode, processed_dir, INCLUDE_MODULE)
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    gain = gain_importances(build_pipeline().fit(X, y))
    gain.to_csv(out / f"{NAME}_{mode}_importances.csv", index=False)

    X_tr, X_te, y_tr, y_te = holdout_split(X, y)
    permutation = permutation_importances(build_pipeline().fit(X_tr, y_tr), X_te, y_te)
    permutation.to_csv(out / f"{NAME}_{mode}_permutation.csv", index=False)
    return {"gain": gain, "permutation": permutation}


def main(modes=MODES, processed_dir=None, results_dir=None, **cv_overrides):
    """Run the CV protocol and the importance fits for each mode. cv_overrides lets
    tests shrink n_splits / n_repeats; normal runs use the values in config.py."""
    results = {}
    for mode in modes:
        folds, summary = run_experiment(NAME, make_classifier(), mode=mode,
                                        include_module=INCLUDE_MODULE, smote=SMOTE_ON,
                                        processed_dir=processed_dir, results_dir=results_dir,
                                        **preprocessing_options(), **cv_overrides)
        tables = fit_importances(mode, processed_dir, results_dir)
        print("Top 10 by permutation importance (drop in held-out ROC-AUC when shuffled):")
        print(tables["permutation"].head(10).round(4).to_string(index=False), "\n")
        results[mode] = (folds, summary, tables)
    return results


if __name__ == "__main__":
    main()
