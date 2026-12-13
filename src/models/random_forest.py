"""Random forest: many decision trees voting, to catch non-linear patterns LR can't.

    python src/models/random_forest.py

For each feature table (drop and keep) it:
  1. runs the shared protocol: preprocess -> SMOTE -> random forest, 10-fold
     stratified CV repeated 25 times (src/pipeline/experiment.py), and saves
     results/rf_<mode>_folds.csv, _summary.csv and _config.json;
  2. explains what the forest learned, saved to results/rf_<mode>_importances.csv:
       impurity_importance     how much each model input reduced Gini impurity,
                               averaged over all trees (fast; from a fit on all data)
       permutation_importance  how much ROC-AUC drops on held-out students when one
                               original feature is shuffled (slower, but measured on
                               unseen data and not biased towards many-valued features)
     The CV scores measure performance; these fits are only for explanation.

How it works: each tree asks a sequence of yes/no questions ("submitted fewer
than 1 assessment?", "fewer than 120 clicks?") that split students into
groups that are as pure as possible (mostly at-risk or mostly not). One deep
tree overfits, so the forest grows many trees, each on a bootstrap sample of
students and choosing from a random subset of features at every split, and
averages their votes. The randomness makes the trees disagree in their
mistakes, so averaging cancels much of the noise.
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pipeline import config
from pipeline.dataset import load_features
from pipeline.experiment import run_experiment
from pipeline.explain import holdout_split, permutation_importances
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor
# ==== HYPERPARAMETERS ========================================================
NAME = "rf"
MODES = ("drop", "keep")   # run on both feature tables (see FEATURES.md)

# Model
N_ESTIMATORS = 300        # trees; more = more stable, with diminishing returns after a few hundred
MAX_DEPTH = None          # grow until leaves are pure or hit MIN_SAMPLES_LEAF
MIN_SAMPLES_LEAF = 5      # each leaf covers >= 5 students: smooths probabilities, limits overfitting
MAX_FEATURES = "sqrt"     # features considered per split (~6 of ~40): decorrelates the trees
BOOTSTRAP = True          # each tree sees a resample of the training students
CRITERION = "gini"        # split quality measure
CLASS_WEIGHT = None       # no re-weighting: SMOTE already balances the training folds
TREE_N_JOBS = 1           # one core per forest; the CV runs folds in parallel instead,
                          # so the machine isn't asked for cores x cores threads

# Preprocessing (shared transformer, see src/pipeline/preprocessing.py)
SCALE = False                  # trees split on thresholds, so scale doesn't change them
LOG_COUNTS = False             # log is monotonic: same splits, so no point
CATEGORICAL_ENCODING = "onehot"
INCLUDE_MODULE = False         # same as LR, so the two are comparable
SMOTE_ON = True
# (Permutation-importance settings are shared, in src/pipeline/explain.py.)
# =============================================================================


def make_classifier(random_state: int = config.RANDOM_STATE) -> RandomForestClassifier:
    """The random forest with the hyperparameters above."""
    return RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
                                  min_samples_leaf=MIN_SAMPLES_LEAF, max_features=MAX_FEATURES,
                                  bootstrap=BOOTSTRAP, criterion=CRITERION,
                                  class_weight=CLASS_WEIGHT, n_jobs=TREE_N_JOBS,
                                  random_state=random_state)


def preprocessing_options() -> dict:
    """The preprocessing keyword arguments shared by run_experiment and the importance fits."""
    return {"scale": SCALE, "log_counts": LOG_COUNTS, "categorical_encoding": CATEGORICAL_ENCODING}


def build_pipeline(classifier=None):
    """preprocess -> SMOTE -> forest, with this script's settings."""
    return make_model_pipeline(classifier or make_classifier(),
                               make_preprocessor(**preprocessing_options()), smote=SMOTE_ON)


def impurity_importances(fitted_pipeline) -> pd.DataFrame:
    """Mean decrease in Gini impurity per model input (one-hot columns separately), largest first.

    Sums to 1. Fast, but measured on training data and inflated for features with
    many distinct values (like click counts) compared with 0/1 columns.
    """
    names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    imp = fitted_pipeline.named_steps["clf"].feature_importances_
    table = pd.DataFrame({"feature": names, "impurity_importance": imp})
    return table.sort_values("impurity_importance", ascending=False, ignore_index=True)


def fit_importances(mode: str, processed_dir=None, results_dir=None) -> dict:
    """Compute both importance tables for one feature table and save them.

    Impurity importance comes from a fit on all students. Permutation importance
    needs unseen students, so it uses a separate fit on a stratified 80/20 split.
    Saves results/rf_<mode>_importances.csv (impurity, per model input) and
    results/rf_<mode>_permutation.csv (per original feature).
    """
    X, y = load_features(mode, processed_dir, INCLUDE_MODULE)
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    impurity = impurity_importances(build_pipeline().fit(X, y))
    impurity.to_csv(out / f"{NAME}_{mode}_importances.csv", index=False)

    X_tr, X_te, y_tr, y_te = holdout_split(X, y)
    permutation = permutation_importances(build_pipeline().fit(X_tr, y_tr), X_te, y_te)
    permutation.to_csv(out / f"{NAME}_{mode}_permutation.csv", index=False)
    return {"impurity": impurity, "permutation": permutation}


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
