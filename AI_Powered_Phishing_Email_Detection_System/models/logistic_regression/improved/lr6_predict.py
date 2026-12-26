from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from models.logistic_regression.baseline.baseline_predict import (
    load_baseline_artifacts
)


IMPROVED_DIR = Path(__file__).resolve().parent

LR6_DIR = (
    IMPROVED_DIR
    / "LR6_SHAP_Guided_Synthetic_Legitimate_Email_Augmentation"
)

THRESHOLD = 0.50

EXPECTED_FEATURES = 50000


# Original training directories

OVERSAMPLING_DIR = (
    LR6_DIR
    / "LR6_5_Bidirectional_Targeted_Oversampling_Retraining"
)

FP_ONLY_DIR = (
    LR6_DIR
    / "LR6_5_FP_Only_Weighted_1_10_Retraining_From_LR6_4"
)

WEIGHTED_110_DIR = (
    LR6_DIR
    / "LR6_7_Bidirectional_Oversampling_FP_Weight_1_10"
)

WEIGHTED_150_DIR = (
    LR6_DIR
    / "LR6_7_Bidirectional_Oversampling_FP_Weight_1_50"
)


# Original fitted vectorizers

OVERSAMPLED_VECTORIZER = (
    OVERSAMPLING_DIR
    / "LR6_5_Oversampled_TFIDF_Vectorizer.joblib"
)

FP_ONLY_VECTORIZER = (
    FP_ONLY_DIR
    / "LR6_5_FP_Only_TFIDF_Vectorizer.joblib"
)


# Four successful LR6 configurations

LR6_CONFIGURATIONS = {

    "bidirectional_oversampling": {

        "model_path": (
            OVERSAMPLING_DIR
            / "LR6_5_Oversampled_Logistic_Regression.joblib"
        ),

        "vectorizer_path":
            OVERSAMPLED_VECTORIZER
    },

    "fp_only_weighted_110": {

        "model_path": (
            FP_ONLY_DIR
            / "LR6_5_FP_Only_Weighted_1_10_Model.joblib"
        ),

        "vectorizer_path":
            FP_ONLY_VECTORIZER
    },

    "bidirectional_weighted_110": {

        "model_path": (
            WEIGHTED_110_DIR
            / "LR6_7_FP_Weight_1_10_Logistic_Regression.joblib"
        ),

        "vectorizer_path":
            OVERSAMPLED_VECTORIZER
    },

    "bidirectional_weighted_150": {

        "model_path": (
            WEIGHTED_150_DIR
            / "LR6_7_FP_Weight_1_50_Logistic_Regression.joblib"
        ),

        "vectorizer_path":
            OVERSAMPLED_VECTORIZER
    }
}


@lru_cache(maxsize=2)
def load_lr6_vectorizer(vectorizer_path):

    if not vectorizer_path.is_file():

        raise FileNotFoundError(vectorizer_path)

    vectorizer = joblib.load(vectorizer_path)

    if len(
        vectorizer.get_feature_names_out()
    ) != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR6 vectorizer feature dimension."
        )

    return vectorizer


@lru_cache(maxsize=4)
def load_lr6_artifacts(configuration):

    if configuration not in LR6_CONFIGURATIONS:

        raise ValueError(
            f"Unknown LR6 configuration: {configuration}"
        )

    config = LR6_CONFIGURATIONS[configuration]

    model_path = config["model_path"]

    vectorizer_path = config["vectorizer_path"]

    if not model_path.is_file():

        raise FileNotFoundError(model_path)

    model = joblib.load(model_path)

    vectorizer = load_lr6_vectorizer(
        vectorizer_path
    )

    if model.n_features_in_ != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR6 model feature dimension."
        )

    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected LR6 model class labels."
        )

    return model, vectorizer


def predict_lr6(
    email_texts,
    configuration="bidirectional_oversampling"
):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    if not email_texts:

        raise ValueError(
            "No emails supplied for analysis."
        )

    if not all(
        isinstance(text, str) for text in email_texts
    ):

        raise TypeError(
            "All email inputs must be text."
        )

    # Load original locked baseline artifacts

    baseline_model, baseline_vectorizer = (
        load_baseline_artifacts()
    )

    # Generate original baseline predictions

    baseline_features = (
        baseline_vectorizer.transform(email_texts)
        .tocsr()
    )

    baseline_probabilities = (
        baseline_model.predict_proba(
            baseline_features
        )[:, 1]
    )

    baseline_predictions = (

        baseline_probabilities >= THRESHOLD

    ).astype(int)

    # Load original LR6 model and vectorizer

    improved_model, improved_vectorizer = (
        load_lr6_artifacts(configuration)
    )

    # Apply the corresponding fitted TF-IDF vectorizer

    improved_features = (
        improved_vectorizer.transform(email_texts)
        .tocsr()
    )

    # Generate actual LR6 phishing probabilities

    improved_probabilities = (
        improved_model.predict_proba(
            improved_features
        )[:, 1]
    )

    # Apply the original classification threshold

    improved_predictions = (

        improved_probabilities >= THRESHOLD

    ).astype(int)

    # Identify classification changes

    classification_changed = (

        baseline_predictions != improved_predictions
    )

    # Return actual classification results

    return pd.DataFrame({

        "Configuration":
            configuration,

        "Baseline_Phishing_Probability":
            baseline_probabilities,

        "Baseline_Prediction":
            baseline_predictions,

        "Adjusted_Phishing_Probability":
            improved_probabilities,

        "Adjusted_Prediction":
            improved_predictions,

        "Classification_Changed":
            classification_changed,

        "Classification": np.where(

            improved_predictions == 1,

            "Phishing",

            "Legitimate"
        )
    })


def predict_all_lr6(email_texts):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    return {

        configuration: predict_lr6(

            email_texts,

            configuration=configuration
        )

        for configuration in LR6_CONFIGURATIONS
    }