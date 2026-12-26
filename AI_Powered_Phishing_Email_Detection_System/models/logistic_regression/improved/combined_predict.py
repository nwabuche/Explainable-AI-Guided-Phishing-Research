"""
Logistic Regression Combined SHAP-Guided Prediction

Approach-balanced weighted voting across five
research approaches and ten successful configurations.
"""

import numpy as np
import pandas as pd

from .lr3_predict import predict_lr3
from .lr4_predict import predict_all_lr4
from .lr5_predict import predict_lr5
from .lr6_predict import predict_all_lr6
from .lr7_predict import predict_lr7


# Initial combined voting threshold

INITIAL_THRESHOLD = 0.50


# Approach-balanced integer voting weights
# Total voting units = 60

VOTING_WEIGHTS = {
    "LR3": 12,

    "LR4_Eight": 4,
    "LR4_Ten": 4,
    "LR4_Eleven": 4,

    "LR5": 12,

    "LR6_Oversampling": 3,
    "LR6_FP_Only_110": 3,
    "LR6_Bidirectional_110": 3,
    "LR6_Bidirectional_150": 3,

    "LR7": 12
}

TOTAL_VOTING_UNITS = sum(
    VOTING_WEIGHTS.values()
)


def collect_configuration_predictions(email_texts):

    if isinstance(email_texts, str):

        email_texts = [email_texts]

    else:

        email_texts = list(email_texts)

    if not email_texts:

        raise ValueError(
            "No emails provided for analysis."
        )

    if any(
        not isinstance(email, str)
        or not email.strip()
        for email in email_texts
    ):

        raise ValueError(
            "Every email must contain valid text."
        )

    total_emails = len(email_texts)

    # Execute all five research approaches

    lr3 = predict_lr3(email_texts)

    lr4 = predict_all_lr4(email_texts)

    lr5 = predict_lr5(email_texts)

    lr6 = predict_all_lr6(email_texts)

    lr7 = predict_lr7(email_texts)

    # Collect all ten successful configurations

    configurations = {

        "LR3": lr3,

        "LR4_Eight": lr4["eight"],

        "LR4_Ten": lr4["ten"],

        "LR4_Eleven": lr4["eleven"],

        "LR5": lr5,

        "LR6_Oversampling":
            lr6["bidirectional_oversampling"],

        "LR6_FP_Only_110":
            lr6["fp_only_weighted_110"],

        "LR6_Bidirectional_110":
            lr6["bidirectional_weighted_110"],

        "LR6_Bidirectional_150":
            lr6["bidirectional_weighted_150"],

        "LR7": lr7
    }

    if set(configurations) != set(VOTING_WEIGHTS):

        raise ValueError(
            "Configuration and voting weight mismatch."
        )

    baseline_reference = None

    prediction_results = pd.DataFrame(
        index=range(total_emails)
    )

    # Verify and collect individual predictions

    for name, result in configurations.items():

        if not isinstance(result, pd.DataFrame):

            raise TypeError(
                f"{name}: Invalid prediction output."
            )

        if len(result) != total_emails:

            raise ValueError(
                f"{name}: Prediction count mismatch."
            )

        required_columns = {
            "Baseline_Prediction",
            "Adjusted_Prediction"
        }

        if not required_columns.issubset(
            result.columns
        ):

            raise ValueError(
                f"{name}: Required columns missing."
            )

        baseline = result[
            "Baseline_Prediction"
        ].to_numpy()

        adjusted = result[
            "Adjusted_Prediction"
        ].to_numpy()

        if not np.isin(baseline, [0, 1]).all():

            raise ValueError(
                f"{name}: Invalid baseline labels."
            )

        if not np.isin(adjusted, [0, 1]).all():

            raise ValueError(
                f"{name}: Invalid adjusted labels."
            )

        if baseline_reference is None:

            baseline_reference = baseline.copy()

        elif not np.array_equal(
            baseline_reference,
            baseline
        ):

            raise ValueError(
                f"{name}: Baseline prediction mismatch."
            )

        prediction_results[name] = adjusted.astype(int)

    prediction_results.insert(
        0,
        "Baseline_Prediction",
        baseline_reference.astype(int)
    )

    return prediction_results


def calculate_combined_votes(prediction_results):

    phishing_voting_units = np.zeros(
        len(prediction_results),
        dtype=np.int64
    )

    for name, weight in VOTING_WEIGHTS.items():

        phishing_voting_units += (
            prediction_results[name]
            .to_numpy(dtype=np.int64)
            * weight
        )

    phishing_vote = (
        phishing_voting_units
        / TOTAL_VOTING_UNITS
    )

    return phishing_vote


def predict_combined(
    email_texts,
    threshold=INITIAL_THRESHOLD
):

    threshold = float(threshold)

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    results = collect_configuration_predictions(
        email_texts
    )

    phishing_vote = calculate_combined_votes(
        results
    )

    legitimate_vote = 1.0 - phishing_vote

    combined_prediction = (
        phishing_vote >= threshold
    ).astype(int)

    results["Combined_Phishing_Vote"] = (
        phishing_vote
    )

    results["Combined_Legitimate_Vote"] = (
        legitimate_vote
    )

    results["Combined_Threshold"] = threshold

    results["Combined_Prediction"] = (
        combined_prediction
    )

    results["Classification_Changed"] = (
        results["Baseline_Prediction"]
        != results["Combined_Prediction"]
    )

    results["Classification"] = np.where(
        combined_prediction == 1,
        "Phishing",
        "Legitimate"
    )

    return results