"""Tests for src/preprocessing.py: the shared impute / encode / log / scale transformer.

They run on the small synthetic feature table from fakes.py / conftest.py, so they
need no OULAD download. Each docstring says what behaviour the test protects and
why it matters for the evaluation protocol.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import config
from preprocessing import make_preprocessor


# ---- make_preprocessor ------------------------------------------------------

def test_preprocessor_output_is_numeric_and_complete(Xy):
    """The output has no blanks and no text: SMOTE and every classifier need a complete numeric matrix."""
    X, _ = Xy
    Z = make_preprocessor().fit_transform(X)
    assert Z.dtype.kind == "f"
    assert not np.isnan(Z).any()


def test_preprocessor_scales_numeric_columns(Xy):
    """With scale=True numeric features have mean 0 and sd 1, which LR and SVM rely on."""
    X, _ = Xy
    prep = make_preprocessor(scale=True).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert Z["total_clicks"].mean() == pytest.approx(0, abs=1e-9)
    assert Z["total_clicks"].std(ddof=0) == pytest.approx(1)


def test_preprocessor_without_scaling_keeps_raw_values(Xy):
    """With scale=False and no log, numeric values pass through unchanged (trees don't need scaling)."""
    X, _ = Xy
    prep = make_preprocessor(scale=False).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    np.testing.assert_allclose(Z["total_clicks"], X["total_clicks"])


def test_preprocessor_log_counts_applies_log1p(Xy):
    """log_counts=True replaces each click count with log(1 + count), which tames the long right tail."""
    X, _ = Xy
    prep = make_preprocessor(scale=False, log_counts=True).fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    np.testing.assert_allclose(Z["total_clicks"], np.log1p(X["total_clicks"]))


def test_imputation_uses_training_median_only():
    """A blank score is filled with the median of the data the preprocessor was fitted on (the training folds),
    never with statistics from the test fold. Otherwise test data would leak into training."""
    train = pd.DataFrame({"mean_score": [10.0, 20.0, 30.0, np.nan], "gender": ["M", "F", "M", "F"]})
    test = pd.DataFrame({"mean_score": [np.nan, 1000.0], "gender": ["M", "M"]})
    prep = make_preprocessor(scale=False).fit(train)
    Z = pd.DataFrame(prep.transform(test), columns=prep.get_feature_names_out())
    assert Z["mean_score"].tolist() == [20.0, 1000.0]


def test_onehot_ignores_category_only_in_test_fold():
    """A category that never appeared in the training folds becomes all zeros instead of crashing the fold."""
    train = pd.DataFrame({"x": [1.0, 2.0], "region": ["Wales", "Scotland"]})
    test = pd.DataFrame({"x": [1.0], "region": ["Ireland"]})
    prep = make_preprocessor(scale=False).fit(train)
    Z = pd.DataFrame(prep.transform(test), columns=prep.get_feature_names_out())
    assert Z[["region_Scotland", "region_Wales"]].to_numpy().tolist() == [[0.0, 0.0]]


def test_ordinal_encoding_follows_band_order():
    """With categorical_encoding='ordinal', education levels get increasing codes in their real order,
    and an unlisted value ('Missing' deprivation band) is imputed rather than raising an error."""
    X = pd.DataFrame({
        "highest_education": config.ORDINAL_ORDERS["highest_education"],
        "imd_band": ["0-10%", "50-60%", "90-100%", "Missing", "10-20%"],
    })
    prep = make_preprocessor(scale=False, categorical_encoding="ordinal").fit(X)
    Z = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    assert Z["highest_education"].tolist() == [0, 1, 2, 3, 4]
    assert not Z["imd_band"].isna().any()
    assert Z["imd_band"].iloc[3] == np.median([0, 5, 9, 1])   # median of the known bands


def test_ordinal_encoding_one_hots_unordered_columns(Xy):
    """Ordinal mode only changes the ordered bands; gender, region and disability are still one-hot."""
    X, _ = Xy
    names = make_preprocessor(categorical_encoding="ordinal").fit(X).get_feature_names_out()
    assert "age_band" in names and "imd_band" in names
    assert any(n.startswith("region_") for n in names)


def test_bad_encoding_name_raises(Xy):
    """An unknown categorical_encoding fails when fitting, instead of silently dropping columns."""
    X, _ = Xy
    with pytest.raises(ValueError, match="onehot"):
        make_preprocessor(categorical_encoding="binary").fit(X)


def test_preprocessor_can_be_cloned():
    """cross_validate clones the pipeline for every fold; the clone must keep the chosen options."""
    prep = make_preprocessor(scale=False, log_counts=True, categorical_encoding="ordinal")
    assert clone(prep).get_params() == prep.get_params()
