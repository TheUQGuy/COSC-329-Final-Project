"""One call that runs a whole experiment for a model script.

    run_experiment()   load -> build pipeline -> repeated CV -> summarise -> print and save

Example (what a model script will look like):

    from sklearn.linear_model import LogisticRegression
    from pipeline.experiment import run_experiment
    run_experiment("logreg", LogisticRegression(max_iter=1000), log_counts=True)
"""
import time
from pathlib import Path

from pipeline import config
from pipeline.dataset import load_features
from pipeline.evaluation import out_of_fold_scores, run_repeated_cv, summarize
from pipeline.model_pipeline import make_model_pipeline
from pipeline.pipeline_preprocessing import make_preprocessor
from pipeline.reporting import save_results


def run_experiment(name: str, classifier, mode: str = config.DEFAULT_MODE,
                   include_module: bool = False, scale: bool = True, log_counts: bool = False,
                   categorical_encoding: str = "onehot", smote: bool = True,
                   n_splits: int = config.N_SPLITS, n_repeats: int = config.N_REPEATS,
                   random_state: int = config.RANDOM_STATE, n_jobs: int | None = None,
                   processed_dir: Path | None = None, results_dir: Path | None = None,
                   save_oof: bool = True):
    """Load data, build the pipeline, run repeated CV, print and save the summary.

    Results are saved as results/<name>_<mode>_*: folds, summary and config, plus
    _oof.csv (one extra 10-fold pass keeping each student's test-fold score, for
    ROC curves) unless save_oof=False. n_jobs=None uses config.n_jobs()
    (the OULAD_N_JOBS setting). Returns (folds, summary).
    """
    X, y = load_features(mode, processed_dir, include_module)
    pipe = make_model_pipeline(classifier, make_preprocessor(scale, log_counts, categorical_encoding),
                               smote=smote, random_state=random_state)
    start = time.time()
    folds = run_repeated_cv(pipe, X, y, n_splits, n_repeats, random_state, n_jobs)
    summary = summarize(folds)
    settings = {
        "name": name, "mode": mode, "include_module": include_module, "scale": scale,
        "log_counts": log_counts, "categorical_encoding": categorical_encoding, "smote": smote,
        "n_splits": n_splits, "n_repeats": n_repeats, "random_state": random_state,
        "n_samples": len(y), "at_risk_rate": float(y.mean()),
        "classifier": repr(classifier), "seconds": round(time.time() - start, 1),
    }
    paths = save_results(f"{name}_{mode}", folds, summary, settings, results_dir)
    if save_oof:   # every student's test-fold score, for ROC / precision-recall curves
        oof = out_of_fold_scores(pipe, X, y, n_splits, random_state, n_jobs)
        oof.to_csv(paths["folds"].with_name(f"{name}_{mode}_oof.csv"), index=False)
    print(f"{name} ({mode}, {n_repeats}x{n_splits}-fold CV, {len(y)} enrolments)")
    print(summary.round(4).to_string())
    return folds, summary
