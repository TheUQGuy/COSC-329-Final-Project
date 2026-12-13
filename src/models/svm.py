"""Support vector machine: the widest possible boundary between at-risk and safe students.

    python models/svm.py

For each feature table (drop and keep) it:
  1. runs the shared protocol: preprocess -> SMOTE -> SVM, 10-fold stratified CV
     repeated 25 times (src/experiment.py), and saves
     results/svm_<mode>_folds.csv, _summary.csv and _config.json;
  2. explains what the model learned, from one fit on a stratified 80% of students:
       results/svm_<mode>_permutation.csv     drop in held-out ROC-AUC when one original
                                              feature is shuffled (src/explain.py)
       results/svm_<mode>_support_vectors.csv how many training students (real or
                                              synthetic) ended up as support vectors
     The CV scores measure performance; this fit is only for explanation.

How it works: the SVM looks for the boundary that separates the two classes with
the widest margin (gap) to the nearest students on each side. Those nearest
students are the support vectors; the rest don't affect the boundary at all.
Real students overlap, so C sets how much the margin may be violated. The RBF
kernel compares students by similarity, exp(-gamma * distance^2), which lets the
boundary curve around groups of students instead of being a straight line.
"""
from pathlib import Path

import pandas as pd
from sklearn.svm import SVC

from pipeline import config
from pipeline.dataset import load_features
from pipeline.experiment import run_experiment
from pipeline.explain import holdout_split, permutation_importances
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor

# ==== HYPERPARAMETERS ========================================================
NAME = "svm"
MODES = ("drop", "keep")   # run on both feature tables (see FEATURES.md)

# Model
KERNEL = "rbf"          # radial basis function: curved boundary based on similarity between students
C = 1.0                 # penalty for students on the wrong side of the margin: larger = tighter fit
GAMMA = "scale"         # kernel width = 1 / (n_features * variance of X); sklearn default
PROBABILITY = False     # ROC-AUC uses decision_function (distance to the boundary); Platt scaling
                        # would need an extra internal 5-fold CV per fit, ~5x slower
CLASS_WEIGHT = None     # no re-weighting: SMOTE already balances the training folds
CACHE_SIZE_MB = 1000    # kernel cache; more memory = fewer repeated kernel computations
MAX_ITER = -1           # no iteration limit: let the solver converge

# Preprocessing (shared transformer, see src/preprocessing.py)
SCALE = True                   # essential: the RBF kernel uses distances, so every feature needs the same scale
LOG_COUNTS = True              # stops a few very heavy clickers from dominating distances
CATEGORICAL_ENCODING = "onehot"
INCLUDE_MODULE = False         # same as the other models, so they are comparable
SMOTE_ON = True
# =============================================================================


def make_classifier(random_state: int = config.RANDOM_STATE) -> SVC:
    """The SVM with the hyperparameters above."""
    return SVC(kernel=KERNEL, C=C, gamma=GAMMA, probability=PROBABILITY,
               class_weight=CLASS_WEIGHT, cache_size=CACHE_SIZE_MB, max_iter=MAX_ITER,
               random_state=random_state)


def preprocessing_options() -> dict:
    """The preprocessing keyword arguments shared by run_experiment and the explanation fit."""
    return {"scale": SCALE, "log_counts": LOG_COUNTS, "categorical_encoding": CATEGORICAL_ENCODING}


def build_pipeline(classifier=None):
    """preprocess -> SMOTE -> SVM, with this script's settings."""
    return make_model_pipeline(classifier or make_classifier(),
                               make_preprocessor(**preprocessing_options()), smote=SMOTE_ON)


def support_vector_summary(fitted_pipeline, n_train: int) -> pd.DataFrame:
    """How many training points became support vectors, per class.

    n_train is the number of real training students; SMOTE adds synthetic ones,
    so the SVM actually trained on more. A high share of support vectors means
    the classes overlap a lot: many students sit on or inside the margin.
    """
    clf = fitted_pipeline.named_steps["clf"]
    n_fit = int(clf.shape_fit_[0])
    per_class = dict(zip(clf.classes_.tolist(), clf.n_support_.tolist()))
    return pd.DataFrame([{
        "n_real_training_students": n_train,
        "n_training_points_after_smote": n_fit,
        "n_support_vectors": int(clf.n_support_.sum()),
        "share_support_vectors": clf.n_support_.sum() / n_fit,
        "support_vectors_not_at_risk": per_class.get(0, 0),
        "support_vectors_at_risk": per_class.get(1, 0),
    }])


def fit_explanations(mode: str, processed_dir=None, results_dir=None) -> dict:
    """Fit once on a stratified 80% of students; save permutation importance on the
    other 20% and the support-vector counts."""
    X, y = load_features(mode, processed_dir, INCLUDE_MODULE)
    out = Path(results_dir or config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te = holdout_split(X, y)
    pipe = build_pipeline().fit(X_tr, y_tr)
    permutation = permutation_importances(pipe, X_te, y_te)
    permutation.to_csv(out / f"{NAME}_{mode}_permutation.csv", index=False)
    support = support_vector_summary(pipe, len(y_tr))
    support.to_csv(out / f"{NAME}_{mode}_support_vectors.csv", index=False)
    return {"permutation": permutation, "support_vectors": support}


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
        print(tables["support_vectors"].round(3).to_string(index=False))
        print("Top 10 by permutation importance (drop in held-out ROC-AUC when shuffled):")
        print(tables["permutation"].head(10).round(4).to_string(index=False), "\n")
        results[mode] = (folds, summary, tables)
    return results


if __name__ == "__main__":
    main()
