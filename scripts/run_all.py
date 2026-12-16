"""Run every model (or a chosen few) end to end, then draw the result figures.

    python scripts/run_all.py                         # all five models, both tables, full 25 x 10 CV
    python scripts/run_all.py --models logreg nb      # just some models
    python scripts/run_all.py --modes drop            # just one feature table
    python scripts/run_all.py --n-repeats 2           # quick check (NOT for reported numbers)
    python scripts/run_all.py --figures-only          # redraw figures from existing results/

Each model writes its own results/<name>_<mode>_* files (see its script); the
run time of each is appended to results/run_log.csv. Figures go to
results/figures/ (see src/visualization/).

Run it from the project root with src/ on PYTHONPATH (Docker does this).
"""
import argparse
import csv
import importlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # so it also works outside Docker

# Short name -> module in src/models/. Order = fastest first, so quick results come early.
MODELS = {
    "nb": "models.naive_bayes",
    "logreg": "models.logistic_regression",
    "xgb": "models.xgboost_model",
    "rf": "models.random_forest",
    "svm": "models.svm",
}
MODES = ("drop", "keep")


def parse_args(argv=None):
    """Command-line options; see the module docstring for examples."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--n-repeats", type=int, default=None,
                   help="override the 25 repeats in config.py (quick checks only)")
    p.add_argument("--n-jobs", type=int, default=None,
                   help="folds fitted in parallel (default: OULAD_N_JOBS, else 2); lower it if workers get killed")
    p.add_argument("--figures-only", action="store_true", help="skip the models, just redraw figures")
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--processed-dir", type=Path, default=None)
    return p.parse_args(argv)


def log_run(results_dir: Path, model: str, mode: str, seconds: float, n_repeats) -> None:
    """Append one line to results/run_log.csv: when, which model and table, how long."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "run_log.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["finished_at", "model", "mode", "n_repeats", "seconds"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), model, mode,
                    n_repeats or "config", round(seconds, 1)])


def run_models(models, modes, n_repeats=None, processed_dir=None, results_dir=None, n_jobs=None) -> None:
    """Run each chosen model's main() on each chosen table, logging the time taken."""
    from pipeline import config
    out = Path(results_dir or config.RESULTS_DIR)
    if n_jobs is not None:   # also reaches the permutation-importance fits, which read config.n_jobs()
        os.environ["OULAD_N_JOBS"] = str(n_jobs)
    print(f"Fitting {config.n_jobs()} folds in parallel (set with --n-jobs or OULAD_N_JOBS)", flush=True)
    overrides = {} if n_repeats is None else {"n_repeats": n_repeats}
    for name in models:
        module = importlib.import_module(MODELS[name])
        for mode in modes:
            start = time.time()
            module.main(modes=(mode,), processed_dir=processed_dir, results_dir=results_dir, **overrides)
            log_run(out, name, mode, time.time() - start, n_repeats)
            print(f"== {name} {mode} done in {time.time() - start:.0f}s", flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.figures_only:
        run_models(args.models, args.modes, args.n_repeats, args.processed_dir, args.results_dir,
                   args.n_jobs)
    from visualization import figures_dir, make_all_figures
    written = make_all_figures(args.results_dir, args.processed_dir)
    print(f"Wrote {len(written)} figures to {figures_dir(args.results_dir)}")


if __name__ == "__main__":
    main()
