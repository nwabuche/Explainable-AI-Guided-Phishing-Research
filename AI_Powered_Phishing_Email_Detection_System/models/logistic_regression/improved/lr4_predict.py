from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from scipy.special import expit

from models.logistic_regression.baseline.baseline_predict import (
    load_baseline_artifacts
)


IMPROVED_DIR = Path(__file__).resolve().parent

LR4_DIR = (
    IMPROVED_DIR
    / "LR4_SHAP_Guided_Classification_Preservation"
)

THRESHOLD = 0.50

EXPECTED_FEATURES = 50000


# Original successful LR4 configurations

LR4_CONFIGURATIONS = {

    "eight": {

        "folder":
            "LR4_4_0_Locked_Bidirectional_Adjustment_Configuration",

        "filename":
            "LR4_4_0_Locked_Bidirectional_Adjustment_Rules.csv",

        "expected_rules": 8,

        "expected_fp_rules": 4,

        "expected_fn_rules": 4
    },

    "ten": {

        "folder":
            "LR4_4_Selected_Bidirectional_Logit_Adjustment_Rules",

        "filename":
            "LR4_4_Bidirectional_Logit_Adjustment_Rules.csv",

        "expected_rules": 10,

        "expected_fp_rules": 4,

        "expected_fn_rules": 6
    },

    "eleven": {

        "folder":
            "LR4_4_Eleven_Feature_Bidirectional_Adjustment_Rules",

        "filename":
            "LR4_4_Bidirectional_Logit_Adjustment_Rules.csv",

        "expected_rules": 11,

        "expected_fp_rules": 4,

        "expected_fn_rules": 7
    }
}


@lru_cache(maxsize=3)
def load_lr4_artifacts(configuration):

    if configuration not in LR4_CONFIGURATIONS:

        raise ValueError(
            f"Unknown LR4 configuration: {configuration}"
        )

    config = LR4_CONFIGURATIONS[configuration]

    rules_path = (

        LR4_DIR

        / config["folder"]

        / config["filename"]
    )

    model, vectorizer = load_baseline_artifacts()

    rules = pd.read_csv(

        rules_path,

        float_precision="round_trip"
    )

    if len(rules) != config["expected_rules"]:

        raise ValueError(
            "Unexpected number of LR4 rules."
        )

    if model.n_features_in_ != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected LR4 feature dimension."
        )

    fp_rule_count = int(
        rules["Correction_Group"].eq("FP").sum()
    )

    fn_rule_count = int(
        rules["Correction_Group"].eq("FN").sum()
    )

    if fp_rule_count != config["expected_fp_rules"]:

        raise ValueError(
            "Unexpected number of LR4 FP rules."
        )

    if fn_rule_count != config["expected_fn_rules"]:

        raise ValueError(
            "Unexpected number of LR4 FN rules."
        )

    feature_names = vectorizer.get_feature_names_out()

    for rule in rules.itertuples(index=False):

        feature_index = int(rule.Feature_Index)

        if feature_names[feature_index] != rule.Feature:

            raise ValueError(
                f"Feature mismatch: {rule.Feature}"
            )

        adjustment = float(rule.Logit_Adjustment)

        if rule.Correction_Group == "FP" and adjustment >= 0:

            raise ValueError(
                "Invalid FP adjustment direction."
            )

        if rule.Correction_Group == "FN" and adjustment <= 0:

            raise ValueError(
                "Invalid FN adjustment direction."
            )

    return model, vectorizer, rules


def predict_lr4(email_texts, configuration="eight"):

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

    model, vectorizer, rules = load_lr4_artifacts(
        configuration
    )

    # Original baseline feature representation

    email_features = vectorizer.transform(
        email_texts
    ).tocsr()

    # Original baseline logits and probabilities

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

    # Apply original LR4 adjustment rules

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

        adjustment = float(rule.Logit_Adjustment)

        # FP reduction rules

        if rule.Correction_Group == "FP":

            eligible = (

                feature_present

                & (shap_contributions > 0)

                & (baseline_logits >= 0)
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

                & (baseline_logits < 0)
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

    # Select strongest applicable adjustment

    selected_adjustments = np.where(

        baseline_logits >= 0,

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

        "Configuration":
            configuration,

        "Baseline_Logit":
            baseline_logits,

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


def predict_all_lr4(email_texts):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    return {

        configuration: predict_lr4(

            email_texts,

            configuration=configuration
        )

        for configuration in LR4_CONFIGURATIONS
    }