from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from models.logistic_regression.baseline.baseline_predict import (
    load_baseline_artifacts
)


IMPROVED_DIR = Path(__file__).resolve().parent

LR7_DIR = (
    IMPROVED_DIR
    / "LR7_SHAP_Guided_Feature_Specific_Regularization"
    / "Bidirectional_Uniform_L2_Regularization"
    / "LR7_6_Uniform_L2_Regularization_Retraining"
)

MODEL_PATH = (
    LR7_DIR
    / "LR7_6_Regularized_Logistic_Regression.joblib"
)

SCALING_PATH = (
    LR7_DIR
    / "LR7_6_Feature_Scaling.npy"
)

PENALTIES_PATH = (
    LR7_DIR
    / "LR7_6_Uniform_Feature_Penalties.npy"
)

FEATURES_PATH = (
    LR7_DIR
    / "LR7_6_Selected_SHAP_Features.csv"
)

THRESHOLD = 0.50

EXPECTED_FEATURES = 50000

EXPECTED_SELECTED_FEATURES = 1200


@lru_cache(maxsize=1)
def load_lr7_artifacts():

    # Verify original resource availability

    for path in [

        MODEL_PATH,

        SCALING_PATH,

        PENALTIES_PATH,

        FEATURES_PATH
    ]:

        if not path.is_file():

            raise FileNotFoundError(path)

    # Load original regularized model

    model = joblib.load(MODEL_PATH)

    # Load original numerical resources

    feature_scaling = np.load(

        SCALING_PATH,

        allow_pickle=False
    )

    feature_penalties = np.load(

        PENALTIES_PATH,

        allow_pickle=False
    )

    selected_features = pd.read_csv(
        FEATURES_PATH
    )

    # Load original baseline vectorizer

    _, vectorizer = load_baseline_artifacts()

    # Verify model feature dimensions

    if model.n_features_in_ != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR7 model feature dimension."
        )

    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected LR7 model class labels."
        )

    if len(
        vectorizer.get_feature_names_out()
    ) != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR7 vectorizer dimension."
        )

    # Verify numerical resource dimensions

    if feature_scaling.shape != (EXPECTED_FEATURES,):

        raise ValueError(
            "Unexpected feature scaling dimension."
        )

    if feature_penalties.shape != (EXPECTED_FEATURES,):

        raise ValueError(
            "Unexpected feature penalty dimension."
        )

    if not np.isfinite(feature_scaling).all():

        raise ValueError(
            "Invalid feature scaling values."
        )

    if not np.isfinite(feature_penalties).all():

        raise ValueError(
            "Invalid feature penalty values."
        )

    if np.any(feature_penalties <= 0):

        raise ValueError(
            "Feature penalties must be positive."
        )

    # Verify original selected SHAP features

    if len(selected_features) != EXPECTED_SELECTED_FEATURES:

        raise ValueError(
            "Unexpected number of selected SHAP features."
        )

    feature_indices = selected_features[
        "Feature Index"
    ].to_numpy(dtype=int)

    if len(np.unique(feature_indices)) != EXPECTED_SELECTED_FEATURES:

        raise ValueError(
            "Duplicate selected feature indices."
        )

    if np.any(feature_indices < 0) or np.any(
        feature_indices >= EXPECTED_FEATURES
    ):

        raise ValueError(
            "Invalid selected feature indices."
        )

    feature_names = vectorizer.get_feature_names_out()

    for feature_index, feature_name in zip(

        feature_indices,

        selected_features["Feature"]
    ):

        if feature_names[feature_index] != feature_name:

            raise ValueError(
                f"Feature mismatch: {feature_name}"
            )

    # Verify original penalty configuration

    expected_penalties = np.ones(
        EXPECTED_FEATURES,
        dtype=np.float64
    )

    expected_penalties[feature_indices] = 1.25

    if not np.array_equal(

        feature_penalties,

        expected_penalties
    ):

        raise ValueError(
            "Unexpected feature penalty configuration."
        )

    # Verify original scaling relationship

    expected_scaling = (

        1.0 / np.sqrt(feature_penalties)
    )

    if not np.allclose(

        feature_scaling,

        expected_scaling,

        rtol=0,

        atol=1e-12
    ):

        raise ValueError(
            "Feature scaling verification failed."
        )

    return model, vectorizer, feature_scaling


def predict_lr7(email_texts):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    if not email_texts:

        raise ValueError(
            "No emails supplied for analysis."
        )

    if not all(

        isinstance(text, str)

        for text in email_texts
    ):

        raise TypeError(
            "All email inputs must be text."
        )

    # Load original baseline model and vectorizer

    baseline_model, baseline_vectorizer = (
        load_baseline_artifacts()
    )

    # Generate original TF-IDF representation

    baseline_features = (

        baseline_vectorizer.transform(email_texts)

        .tocsr()
    )

    # Generate baseline probabilities

    baseline_probabilities = (

        baseline_model.predict_proba(
            baseline_features
        )[:, 1]
    )

    baseline_predictions = (

        baseline_probabilities >= THRESHOLD

    ).astype(int)

    # Load original LR7 resources

    regularized_model, _, feature_scaling = (
        load_lr7_artifacts()
    )

    # Apply original feature-specific scaling

    regularized_features = (

        baseline_features.multiply(feature_scaling)

        .tocsr()
    )

    # Generate regularized model probabilities

    regularized_probabilities = (

        regularized_model.predict_proba(
            regularized_features
        )[:, 1]
    )

    # Apply original classification threshold

    regularized_predictions = (

        regularized_probabilities >= THRESHOLD

    ).astype(int)

    # Identify classification changes

    classification_changed = (

        baseline_predictions != regularized_predictions
    )

    # Return actual classification results

    return pd.DataFrame({

        "Configuration":
            "bidirectional_uniform_l2",

        "Baseline_Phishing_Probability":
            baseline_probabilities,

        "Baseline_Prediction":
            baseline_predictions,

        "Adjusted_Phishing_Probability":
            regularized_probabilities,

        "Adjusted_Prediction":
            regularized_predictions,

        "Classification_Changed":
            classification_changed,

        "Classification": np.where(

            regularized_predictions == 1,

            "Phishing",

            "Legitimate"
        )
    })