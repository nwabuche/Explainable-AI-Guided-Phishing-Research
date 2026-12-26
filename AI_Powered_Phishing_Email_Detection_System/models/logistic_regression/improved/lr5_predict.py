from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from models.logistic_regression.baseline.baseline_predict import (
    load_baseline_artifacts
)


IMPROVED_DIR = Path(__file__).resolve().parent

LR5_DIR = (
    IMPROVED_DIR
    / "LR5_SHAP_Guided_Probability_Threshold_Optimization"
    / "LR5_6_0_Locked_Probability_Threshold_Configuration"
)

RULES_PATH = (
    LR5_DIR
    / "LR5_6_0_Locked_Feature_Thresholds.csv"
)

THRESHOLD = 0.50

EXPECTED_FEATURES = 50000

EXPECTED_RULES = 5


@lru_cache(maxsize=1)
def load_lr5_artifacts():

    model, vectorizer = load_baseline_artifacts()

    rules = pd.read_csv(
        RULES_PATH,
        float_precision="round_trip"
    )

    if len(rules) != EXPECTED_RULES:

        raise ValueError(
            "Unexpected number of LR5 threshold rules."
        )

    if model.n_features_in_ != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR5 feature dimension."
        )

    feature_names = vectorizer.get_feature_names_out()

    if rules["Feature_Index"].duplicated().any():

        raise ValueError(
            "Duplicate LR5 feature indices."
        )

    for rule in rules.itertuples(index=False):

        feature_index = int(rule.Feature_Index)

        if not 0 <= feature_index < EXPECTED_FEATURES:

            raise ValueError(
                "Invalid LR5 feature index."
            )

        if feature_names[feature_index] != rule.Feature:

            raise ValueError(
                f"Feature mismatch: {rule.Feature}"
            )

        feature_threshold = float(
            rule.Midpoint_Threshold
        )

        if not THRESHOLD < feature_threshold <= 1.0:

            raise ValueError(
                f"Invalid threshold: {rule.Feature}"
            )

    return model, vectorizer, rules


def predict_lr5(email_texts):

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

    model, vectorizer, rules = load_lr5_artifacts()

    # Original baseline feature representation

    email_features = vectorizer.transform(
        email_texts
    ).tocsr()

    # Original baseline phishing probabilities

    baseline_probabilities = model.predict_proba(
        email_features
    )[:, 1]

    baseline_predictions = (

        baseline_probabilities >= THRESHOLD

    ).astype(int)

    # Initialise feature-specific threshold decisions

    threshold_applied = np.zeros(
        len(email_texts),
        dtype=bool
    )

    matched_rule_counts = np.zeros(
        len(email_texts),
        dtype=int
    )

    matched_features = [
        [] for _ in email_texts
    ]

    # Apply original LR5 threshold rules

    for rule in rules.itertuples(index=False):

        feature_index = int(
            rule.Feature_Index
        )

        feature_threshold = float(
            rule.Midpoint_Threshold
        )

        feature_values = (

            email_features[:, feature_index]

            .toarray()

            .ravel()
        )

        feature_present = feature_values > 0

        eligible = (

            (baseline_predictions == 1)

            & feature_present

            & (
                baseline_probabilities
                < feature_threshold
            )
        )

        # Combine applicable rules using logical OR

        threshold_applied |= eligible

        matched_rule_counts[eligible] += 1

        for index in np.flatnonzero(eligible):

            matched_features[index].append(
                str(rule.Feature)
            )

    # Preserve original baseline probabilities

    adjusted_probabilities = (
        baseline_probabilities.copy()
    )

    # Apply feature-specific classification decisions

    adjusted_predictions = (
        baseline_predictions.copy()
    )

    adjusted_predictions[
        threshold_applied
    ] = 0

    # Return actual classification results

    return pd.DataFrame({

        "Baseline_Phishing_Probability":
            baseline_probabilities,

        "Baseline_Prediction":
            baseline_predictions,

        "Threshold_Applied":
            threshold_applied,

        "Matched_Rule_Count":
            matched_rule_counts,

        "Matched_Features": [
            ", ".join(features)
            for features in matched_features
        ],

        "Adjusted_Phishing_Probability":
            adjusted_probabilities,

        "Adjusted_Prediction":
            adjusted_predictions,

        "Classification": np.where(

            adjusted_predictions == 1,

            "Phishing",

            "Legitimate"
        )
    })