"""Chain preprocessing, SMOTE and a classifier into one imblearn Pipeline.

    make_model_pipeline()   preprocessor -> SMOTE -> classifier

Why this order: SMOTE interpolates between neighbouring students, so it needs
complete, numeric, comparably scaled features, which is why it comes after
preprocessing. imblearn's Pipeline applies SMOTE during fit() only; predict()
and predict_proba() skip it, so a test fold is always scored on real students.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from pipeline import config
from pipeline.pipeline_preprocessing import make_preprocessor


def make_model_pipeline(classifier, preprocessor=None, smote: bool = True,
                        random_state: int = config.RANDOM_STATE,
                        k_neighbors: int = config.SMOTE_K_NEIGHBORS):
    """preprocessor -> SMOTE -> classifier, as an imblearn Pipeline.

    SMOTE sits last before the classifier, so it only resamples the already
    preprocessed training folds and is skipped entirely when predicting.
    smote=False gives the same pipeline without oversampling, for comparison.
    With no preprocessor given, the default make_preprocessor() is used.
    """
    steps = [("prep", preprocessor if preprocessor is not None else make_preprocessor())]
    if smote:
        steps.append(("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)))
    steps.append(("clf", classifier))
    return Pipeline(steps)
