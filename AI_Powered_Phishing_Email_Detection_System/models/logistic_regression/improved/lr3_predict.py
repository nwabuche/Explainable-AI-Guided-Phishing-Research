from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from scipy.special import expit

from models.logistic_regression.baseline.baseline_predict import (
    load_baseline_artifacts
)


IMPROVED_DIR = Path(__file__).resolve().parent

LR3_DIR = (
    IMPROVED_DIR
    / "LR3_SHAP_Guided_Logit_Adjustment"
    / "LR3_4_0_Locked_Bidirectional_Adjustment_Configuration"
)

RULES_PATH = (
    LR3_DIR
    / "LR3_4_0_Locked_Adjustment_Rules.csv"
)

THRESHOLD = 0.50

EXPECTED_FEATURES = 50000

EXPECTED_RULES = 23


@lru_cache(maxsize=1)
def load_lr3_artifacts():

    model, vectorizer = load_baseline_artifacts()

    rules = pd.read_csv(
        RULES_PATH,
        float_precision="round_trip"
    )

    if len(rules) != EXPECTED_RULES:

        raise ValueError(
            "Unexpected number of LR3 adjustment rules."
        )

    if model.n_features_in_ != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR3 feature dimension."
        )

    if (rules["Correction_Group"] == "FP").sum() != 15:

        raise ValueError(
            "Unexpected number of LR3 FP rules."
        )

    if (rules["Correction_Group"] == "FN").sum() != 8:

        raise ValueError(
            "Unexpected number of LR3 FN rules."
        )

    feature_names = vectorizer.get_feature_names_out()

    for rule in rules.itertuples(index=False):

        feature_index = int(rule.Feature_Index)

        if feature_names[feature_index] != rule.Feature:

            raise ValueError(
                f"Feature mismatch: {rule.Feature}"
            )

    return model, vectorizer, rules


def predict_lr3(email_texts):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    if not email_texts:

        raise ValueError("No emails supplied for analysis.")

    if not all(
        isinstance(text, str) for text in email_texts
    ):

        raise TypeError("All email inputs must be text.")

    model, vectorizer, rules = load_lr3_artifacts()

    # Original baseline feature representation

    email_features = vectorizer.transform(
        email_texts
    ).tocsr()

    # Original baseline logits

    baseline_logits = np.asarray(
        model.decision_function(email_features),
        dtype=np.float64
    ).reshape(-1)

    baseline_probabilities = model.predict_proba(
        email_features
    )[:, 1]

    baseline_predictions = (
        baseline_probabilities >= THRESHOLD
    ).astype(int)

    # Initialise non-cumulative adjustments

    fp_adjustments = np.zeros(
        len(email_texts),
        dtype=np.float64
    )

    fn_adjustments = np.zeros(
        len(email_texts),
        dtype=np.float64
    )

    # Apply original LR3 adjustment rules

    for rule in rules.itertuples(index=False):

        feature_index = int(rule.Feature_Index)

        feature_values = (
            email_features[:, feature_index]
            .toarray()
            .ravel()
        )

        feature_present = feature_values > 0

        shap_contributions = (

            feature_values - float(rule.Background_Mean)

        ) * float(rule.Model_Coefficient)

        within_interval = (

            (baseline_logits >= float(rule.Logit_Min))

            &

            (baseline_logits <= float(rule.Logit_Max))
        )

        adjustment = float(rule.Logit_Adjustment)

        # FP reduction rules

        if rule.Correction_Group == "FP":

            eligible = (

                feature_present

                & (shap_contributions > 0)

                & (baseline_predictions == 1)

                & within_interval
            )

            fp_adjustments[eligible] = np.minimum(

                fp_adjustments[eligible],

                adjustment
            )

        # FN reduction rules

        elif rule.Correction_Group == "FN":

            eligible = (

                feature_present

                & (shap_contributions < 0)

                & (baseline_predictions == 0)

                & within_interval
            )

            fn_adjustments[eligible] = np.maximum(

                fn_adjustments[eligible],

                adjustment
            )

        else:

            raise ValueError(
                f"Unknown correction group: "
                f"{rule.Correction_Group}"
            )

    # Select adjustments using original baseline predictions

    selected_adjustments = np.where(

        baseline_predictions == 1,

        fp_adjustments,

        fn_adjustments
    )

    adjusted_logits = (

        baseline_logits + selected_adjustments
    )

    # Convert adjusted logits into probabilities

    adjusted_probabilities = expit(
        adjusted_logits
    )

    adjusted_predictions = (

        adjusted_probabilities >= THRESHOLD

    ).astype(int)

    # Return actual classification results

    return pd.DataFrame({

        "Baseline_Logit": baseline_logits,

        "Baseline_Phishing_Probability":
            baseline_probabilities,

        "Baseline_Prediction":
            baseline_predictions,

        "Logit_Adjustment":
            selected_adjustments,

        "Adjusted_Logit":
            adjusted_logits,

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