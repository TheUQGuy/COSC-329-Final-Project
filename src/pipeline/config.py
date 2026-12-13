"""Settings shared by every model, so all five are evaluated the same way.

Change a value here and every model script picks it up. Model-specific
hyperparameters live at the top of each model's own script instead.
"""
import os
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """The project folder: the nearest folder above this file that holds requirements.txt.

    Found by searching upwards rather than counting folder levels, so moving a file
    into a subfolder can't silently point data/ and results/ at the wrong place.
    Set OULAD_ROOT to override (e.g. data kept somewhere else).
    """
    if os.environ.get("OULAD_ROOT"):
        return Path(os.environ["OULAD_ROOT"]).resolve()
    here = Path(start or __file__).resolve()
    for folder in here.parents:
        if (folder / "requirements.txt").exists():
            return folder
    raise FileNotFoundError(f"No requirements.txt above {here}: can't tell where the project root is. "
                            "Set OULAD_ROOT to the project folder.")


# ==== PARAMETERS =============================================================
N_SPLITS = 10          # folds per cross-validation
N_REPEATS = 25         # independent trials, each with a different shuffle
RANDOM_STATE = 42      # seeds the shuffles, SMOTE and (via the scripts) the classifiers
SMOTE_K_NEIGHBORS = 5  # neighbours SMOTE interpolates between
DEFAULT_MODE = "drop"  # which feature table: "drop" or "keep" (see FEATURES.md)
DEFAULT_N_JOBS = 2     # folds fitted at the same time; each worker holds its own copy of the data
METRICS = ("precision", "recall", "f1", "roc_auc")   # positive class = at_risk = 1

def n_jobs() -> int:
    """How many CV folds run in parallel: OULAD_N_JOBS if set, else DEFAULT_N_JOBS.

    Each parallel worker is a separate process with its own copy of the data and
    model (the SVM also keeps a kernel cache), so memory grows with this number.
    In a memory-limited Docker container, too many workers get killed, which shows
    up as joblib's "A worker stopped while some jobs were given to the executor".
    Use 1 to run folds one after another; -1 uses every core (only with plenty of RAM).
    Read at call time, so `OULAD_N_JOBS=1 python ...` works without editing code.
    """
    value = os.environ.get("OULAD_N_JOBS", "").strip()
    if not value:
        return DEFAULT_N_JOBS
    try:
        jobs = int(value)
    except ValueError:
        raise ValueError(f"OULAD_N_JOBS must be a whole number (e.g. 1, 2 or -1), got {value!r}") from None
    if jobs == 0:
        raise ValueError("OULAD_N_JOBS can't be 0: use 1 for no parallelism or -1 for all cores")
    return jobs


ROOT = find_project_root()       # folder with requirements.txt, data/, results/
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
# =============================================================================

TARGET = "at_risk"
ID_COLS = ("code_module", "code_presentation", "id_student")

# Text columns from studentInfo. code_module is added when include_module=True.
CATEGORICAL_COLS = ("gender", "region", "highest_education", "imd_band", "age_band", "disability")

# Bands with a natural order, used when categorical_encoding="ordinal".
# Anything not listed (e.g. imd_band "Missing") becomes NaN and is imputed.
ORDINAL_ORDERS = {
    "highest_education": ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
                          "HE Qualification", "Post Graduate Qualification"],
    "imd_band": ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
                 "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"],
    "age_band": ["0-35", "35-55", "55<="],
}

# Right-skewed, non-negative click counts that log_counts=True passes through log1p.
# weekly_clicks_trend is excluded: it is a slope and can be negative.
LOG_COLS = ("total_clicks", "active_days", "clicks_per_active_day", "clicks_before_start",
            "clicks_last_14_days", "clicks_per_week", "clicks_forumng", "clicks_oucontent",
            "clicks_resource", "clicks_subpage", "clicks_homepage", "clicks_quiz",
            "clicks_url", "clicks_other")
