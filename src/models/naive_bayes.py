"""Gaussian naive Bayes: the simplest probabilistic model, as a lower-bound benchmark.

    python src/models/naive_bayes.py

For each feature table (drop and keep) it:
  1. runs the shared protocol: preprocess -> SMOTE -> Gaussian naive Bayes,
     10-fold stratified CV repeated 25 times (src/pipeline/experiment.py), and saves
     results/nb_<mode>_folds.csv, _summary.csv and _config.json;
  2. explains what the model learned, from one fit on a stratified 80% of students:
       results/nb_<mode>_class_means.csv   each model input's average for at-risk and
                                           not-at-risk students, and the gap between them
                                           in standard deviations (what NB actually uses)
       results/nb_<mode>_permutation.csv   drop in held-out ROC-AUC when one original
                                           feature is shuffled (src/pipeline/explain.py)
     The CV scores measure performance; this fit is only for explanation.

How it works: Bayes' rule says
    P(at risk | features)  is proportional to  P(at risk) * P(features | at risk).
The "naive" part assumes every feature is independent of the others once you know
the class, so P(features | at risk) is just the product of one bell curve
(Gaussian) per feature. Training only estimates each feature's mean and variance
in each class; prediction multiplies the evidence from every feature together.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from pipeline import config
from pipeline.dataset import load_features
from pipeline.experiment import run_experiment
from pipeline.explain import holdout_split, permutation_importances
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor

# ==== HYPERPARAMETERS ========================================================
NAME = "nb"
MODES = ("drop", "keep")   # run on both feature tables (see FEATURES.md)

# Model
VAR_SMOOTHING = 1e-9    # adds this share of the largest variance to every variance, so a
                        # near-constant feature can't produce a zero variance (sklearn default)
PRIORS = None           # learn P(at risk) from the training data; after SMOTE that is 50/50

# Preprocessing (shared transformer, see src/pipeline/preprocessing.py)
SCALE = True                   # NB itself is unaffected (each bell curve just rescales), but it
                               # gives SMOTE fair distances and puts class-mean gaps in SD units
LOG_COUNTS = True              # click counts are very skewed; log1p makes them closer to the
                               # bell curve Gaussian NB assumes
CATEGORICAL_ENCODING = "onehot"
INCLUDE_MODULE = False         # same as the other models, so they are comparable
SMOTE_ON = True
# =============================================================================


def make_classifier(random_state: int = config.RANDOM_STATE) -> GaussianNB:
    """The Gaussian naive Bayes with the hyperparameters above.

    random_state is accepted for the same interface as the other models; NB has
    no randomness of its own.
    """
    return GaussianNB(var_smoothing=VAR_SMOOTHING, priors=PRIORS)


def preprocessing_options() -> dict:
    """The preprocessing keyword arguments shared by run_experiment and the explanation fit."""
    return {"scale": SCALE, "log_counts": LOG_COUNTS, "categorical_encoding": CATEGORICAL_ENCODING}


def build_pipeline(classifier=None):
    """preprocess -> SMOTE -> naive Bayes, with this script's settings."""
    return make_model_pipeline(classifier or make_classifier(),
                               make_preprocessor(**preprocessing_options()), smote=SMOTE_ON)


def class_means_table(fitted_pipeline) -> pd.DataFrame:
    """Each model input's learned mean per class, and the gap between them, largest gap first.

    gap_in_sd = (mean at risk - mean not at risk) / pooled SD. Positive = higher in
    at-risk students. This is exactly what NB uses: the further apart the two bell
    curves, the more that feature moves the prediction. Since every feature is
    scored on its own, correlated features (e.g. several click counts) each add
    their gap, so the same evidence is counted more than once.
    """
    names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    clf = fitted_pipeline.named_steps["clf"]
    idx = {c: i for i, c in enumerate(clf.classes_.tolist())}
    mean_safe, mean_risk = clf.theta_[idx[0]], clf.theta_[idx[1]]
    pooled_sd = np.sqrt((clf.var_[idx[0]] + clf.var_[idx[1]]) / 2)
    table = pd.DataFrame({
        "feature": names,
        "mean_not_at_risk": mean_safe,
        "mean_at_risk": mean_risk,
        "gap_in_sd": (mean_risk - mean_safe) / pooled_sd,
    })
    table["higher_in"] = np.where(table["gap_in_sd"] > 0, "at risk", "not at risk")
    return table.reindex(table["gap_in_sd"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def fit_explanations(mode: str, processed_dir=None, results_dir=None) -> dict:
    """Fit once on a stratified 80% of students; save the class-mean gaps and the
    permutation importance measured on the other 20%."""
    X, y = load_features(mode, processed_dir, INCLUDE_MODULE)
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te = holdout_split(X, y)
    pipe = build_pipeline().fit(X_tr, y_tr)
    means = class_means_table(pipe)
    means.to_csv(out / f"{NAME}_{mode}_class_means.csv", index=False)
    permutation = permutation_importances(pipe, X_te, y_te)
    permutation.to_csv(out / f"{NAME}_{mode}_permutation.csv", index=False)
    return {"class_means": means, "permutation": permutation}


def main(modes=MODES, processed_dir=None, results_dir=None, **cv_overrides):
    """Run the CV protocol and the explanation fit for each mode. cv_overrides lets
    tests shrink n_splits / n_repeats; normal runs use the values in config.py."""
    results = {}
    for mode in modes:
        folds, summary = run_experiment(NAME, make_classifier(), mode=mode,
                                        include_module=INCLUDE_MODULE, smote=SMOTE_ON,
                                        processed_dir=processed_dir, results_dir=results_dir,
                                        **preprocessing_options(), **cv_overrides)
        tables = fit_explanations(mode, processed_dir, results_dir)
        print("Top 10 by gap between the classes (in SDs):")
        print(tables["class_means"].head(10).round(3).to_string(index=False), "\n")
        results[mode] = (folds, summary, tables)
    return results


if __name__ == "__main__":
    main()
