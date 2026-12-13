"""The feature transformer every model shares: impute, encode, optionally log and scale.

    make_preprocessor()   build it with the options a model needs

It is always fitted inside the CV pipeline, so imputation medians, scaler means
and one-hot categories are learned from the training folds only.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from pipeline import config
from pipeline.dataset import split_columns


class ColumnsPreprocessor(TransformerMixin, BaseEstimator):
    """Builds and fits a ColumnTransformer, working out the column lists at fit time.

    This lets a pipeline be built before any data is loaded, and keeps the
    column logic in one place (dataset.split_columns). The fitted
    ColumnTransformer is in .column_transformer_.
    """

    def __init__(self, scale=True, log_counts=False, categorical_encoding="onehot"):
        self.scale = scale
        self.log_counts = log_counts
        self.categorical_encoding = categorical_encoding

    def _numeric_steps(self, log):
        steps = [FunctionTransformer(np.log1p, feature_names_out="one-to-one")] if log else []
        steps.append(SimpleImputer(strategy="median"))   # medians from the training folds only
        if self.scale:
            steps.append(StandardScaler())
        return make_pipeline(*steps)

    def _build(self, X):
        if self.categorical_encoding not in ("onehot", "ordinal"):
            raise ValueError("categorical_encoding must be 'onehot' or 'ordinal'")
        categorical, logged, plain = split_columns(X, self.log_counts)

        transformers = []
        if plain:
            transformers.append(("num", self._numeric_steps(False), plain))
        if logged:
            transformers.append(("log", self._numeric_steps(True), logged))

        ordinal = [c for c in categorical
                   if self.categorical_encoding == "ordinal" and c in config.ORDINAL_ORDERS]
        nominal = [c for c in categorical if c not in ordinal]
        if nominal:
            # ignore: a category that only appears in the test fold becomes all zeros, not an error
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal))
        if ordinal:
            steps = [OrdinalEncoder(categories=[config.ORDINAL_ORDERS[c] for c in ordinal],
                                    handle_unknown="use_encoded_value", unknown_value=np.nan),
                     SimpleImputer(strategy="median")]
            if self.scale:
                steps.append(StandardScaler())
            transformers.append(("ord", make_pipeline(*steps), ordinal))
        return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)

    def fit(self, X, y=None):
        self.column_transformer_ = self._build(X).fit(X, y)
        return self

    def transform(self, X):
        return self.column_transformer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.column_transformer_.get_feature_names_out()


def make_preprocessor(scale: bool = True, log_counts: bool = False,
                      categorical_encoding: str = "onehot"):
    """Build the feature transformer that every model shares.

    scale                 standardise numeric features (mean 0, sd 1). Needed by
                          LR and SVM; trees and naive Bayes are indifferent.
    log_counts            log1p the skewed click counts first. Helps LR, SVM and
                          Gaussian NB; trees don't need it.
    categorical_encoding  "onehot" for every text column, or "ordinal" to give the
                          ordered bands (education, deprivation, age) one integer
                          column each and one-hot the rest.

    Blank scores (no submission yet) are filled with the training-fold median;
    the no_assessment_submitted flag already tells the model they were blank.
    """
    return ColumnsPreprocessor(scale=scale, log_counts=log_counts,
                               categorical_encoding=categorical_encoding)
