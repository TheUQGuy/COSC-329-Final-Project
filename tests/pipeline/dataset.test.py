"""Tests for src/dataset.py: loading a feature table and sorting its columns.

They run on the small synthetic feature table from fakes.py / conftest.py, so they
need no OULAD download. Each docstring says what behaviour the test protects and
why it matters for the evaluation protocol.
"""
import pytest

import config
from dataset import load_features, split_columns
from fakes import N_ROWS


# ---- load_features ----------------------------------------------------------

def test_load_features_splits_off_label_and_ids(Xy):
    """X has no identifiers or label (a model must never see id_student or the answer), and y is the 0/1 label."""
    X, y = Xy
    for col in ["at_risk", "id_student", "code_module", "code_presentation"]:
        assert col not in X.columns
    assert len(X) == len(y) == N_ROWS
    assert set(y.unique()) <= {0, 1}


def test_load_features_can_keep_module_as_feature(features_dir):
    """include_module=True keeps code_module (modules differ in length and VLE use) but still drops the other ids."""
    X, _ = load_features("keep", features_dir, include_module=True)
    assert "code_module" in X.columns
    assert "id_student" not in X.columns and "code_presentation" not in X.columns


def test_load_features_fixes_imd_band_spelling(Xy):
    """OULAD writes one deprivation band as '10-20' instead of '10-20%'; they must be the same category."""
    X, _ = Xy
    assert "10-20" not in set(X["imd_band"])
    assert "10-20%" in set(X["imd_band"])


def test_load_features_rejects_unknown_mode(features_dir):
    """Only the two datasets preprocess.py writes are accepted, so a typo fails loudly."""
    with pytest.raises(ValueError, match="drop"):
        load_features("dorp", features_dir)


def test_load_features_missing_file_says_how_to_fix(tmp_path):
    """Without the processed data, the error says to run preprocess.py instead of a bare file error."""
    with pytest.raises(FileNotFoundError, match="preprocess.py"):
        load_features("drop", tmp_path)


# ---- split_columns ----------------------------------------------------------

def test_split_columns_finds_categoricals(Xy):
    """Every text column, and only those, is treated as categorical."""
    X, _ = Xy
    cat, _, _ = split_columns(X)
    assert set(cat) == set(config.CATEGORICAL_COLS)


def test_split_columns_logs_counts_only_when_asked(Xy):
    """Click counts are log-transformed only with log_counts=True; the trend slope never is, because it can be negative."""
    X, _ = Xy
    _, logged, plain = split_columns(X, log_counts=False)
    assert logged == []
    _, logged, plain = split_columns(X, log_counts=True)
    assert set(logged) == {"total_clicks", "clicks_forumng"}
    assert "weekly_clicks_trend" in plain
