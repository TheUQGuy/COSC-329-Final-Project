"""Load a processed feature table and sort its columns by type.

    load_features()   data/processed/features_<mode>.parquet -> X, y
    split_columns()   X's columns -> (categorical, log-transformed, plain numeric)
"""
from pathlib import Path

import duckdb
import pandas as pd

from pipeline import config


def load_features(mode: str = config.DEFAULT_MODE, processed_dir: Path | None = None,
                  include_module: bool = False):
    """Read features_<mode>.parquet and split it into X (features) and y (at_risk).

    The identifier columns are removed so a model can never learn a student id.
    With include_module=True, code_module is kept as a categorical feature,
    because modules differ in length and VLE use (see FEATURES.md).
    imd_band "10-20" is normalised to "10-20%": the raw OULAD file is
    inconsistent there, and it would otherwise look like a separate band.
    """
    if mode not in ("drop", "keep"):
        raise ValueError(f"mode must be 'drop' or 'keep', got {mode!r}")
    path = Path(processed_dir or config.PROCESSED_DIR) / f"features_{mode}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/pipeline/preprocess.py")
    df = duckdb.sql(f"SELECT * FROM '{path}'").df()   # duckdb: no pyarrow needed

    y = df[config.TARGET].astype(int)
    drop = [config.TARGET] + [c for c in config.ID_COLS if not (include_module and c == "code_module")]
    X = df.drop(columns=drop)
    if "imd_band" in X:
        X["imd_band"] = X["imd_band"].replace({"10-20": "10-20%"})
    return X, y


def split_columns(X: pd.DataFrame, log_counts: bool = False):
    """Sort X's columns into (categorical, log-transformed numeric, plain numeric).

    Any text column counts as categorical, so code_module is picked up when
    load_features() keeps it. Log columns are only split out when log_counts=True.
    """
    categorical = [c for c in X.columns
                   if c in config.CATEGORICAL_COLS or c == "code_module"
                   or not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in categorical]
    logged = [c for c in numeric if log_counts and c in config.LOG_COLS]
    plain = [c for c in numeric if c not in logged]
    return categorical, logged, plain
