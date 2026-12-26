import pandas as pd
import numpy as np
from time import perf_counter


# ============================================================
# UNIVERSAL BASELINE ANALYSIS CONFIGURATION
# ============================================================

SUPPORTED_MODELS = (
    "Logistic Regression",
    "Random Forest",
    "DistilBERT"
)

EXPECTED_TESTING_RECORDS = 3600

LEGITIMATE_LABEL = 0
PHISHING_LABEL = 1


# ============================================================
# COMMON TESTING DATASET VALIDATION
# ============================================================

def validate_testing_dataset(dataset):

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError(
            "Testing dataset must be a pandas DataFrame."
        )

    required_columns = {
        "email_text",
        "label",
        "email_id"
    }

    if not required_columns.issubset(dataset.columns):
        raise ValueError(
            "Required testing dataset columns are missing."
        )

    if len(dataset) != EXPECTED_TESTING_RECORDS:
        raise ValueError(
            "Unexpected testing dataset size."
        )

    if not dataset["label"].eq(LEGITIMATE_LABEL).all():
        raise ValueError(
            "Testing dataset contains unexpected class labels."
        )

    if dataset["email_text"].isna().any():
        raise ValueError(
            "Missing email text detected."
        )

    if dataset["email_id"].isna().any():
        raise ValueError(
            "Missing email IDs detected."
        )


# ============================================================
# LOGISTIC REGRESSION BASELINE CLASSIFICATION
# ============================================================

def run_logistic_regression_baseline(email_texts):

    from models.logistic_regression.baseline.baseline_predict import (
        load_baseline_artifacts,
        THRESHOLD
    )

    model, vectorizer = load_baseline_artifacts()

    email_features = vectorizer.transform(
        email_texts
    ).tocsr()

    probabilities = model.predict_proba(
        email_features
    )

    phishing_probabilities = probabilities[:, 1]

    predicted_labels = (
        phishing_probabilities >= THRESHOLD
    ).astype(int)

    return predicted_labels, phishing_probabilities


# ============================================================
# UNIVERSAL BASELINE MODEL SELECTION
# ============================================================

def run_baseline_analysis(selected_model, dataset):

    if selected_model not in SUPPORTED_MODELS:
        raise ValueError(
            "Unsupported classification model."
        )

    validate_testing_dataset(dataset)

    email_texts = dataset["email_text"].tolist()

    actual_labels = dataset["label"].to_numpy()

    start_time = perf_counter()

    if selected_model == "Logistic Regression":

        predicted_labels, phishing_probabilities = (
            run_logistic_regression_baseline(email_texts)
        )


    elif selected_model == "Random Forest":
        from models.random_forest.baseline.baseline_predict import predict_baseline_batch
        rf_results = predict_baseline_batch(email_texts)
        predicted_labels = rf_results["Baseline_Prediction"].to_numpy()
        phishing_probabilities = rf_results["Phishing_Probability"].to_numpy()

    elif selected_model == "DistilBERT":
        from models.distilbert.baseline.baseline_predict import predict_baseline_batch
        distilbert_results = predict_baseline_batch(email_texts)
        predicted_labels = distilbert_results["Baseline_Prediction"].to_numpy()
        phishing_probabilities = distilbert_results["Phishing_Probability"].to_numpy()

    execution_time = perf_counter() - start_time


    # ========================================================
    # PREDICTION VALIDATION
    # ========================================================

    predicted_labels = np.asarray(predicted_labels)

    phishing_probabilities = np.asarray(
        phishing_probabilities
    )

    if predicted_labels.shape != actual_labels.shape:
        raise ValueError(
            "Prediction count does not match dataset size."
        )

    if phishing_probabilities.shape != actual_labels.shape:
        raise ValueError(
            "Probability count does not match dataset size."
        )

    if not np.isin(
        predicted_labels, [0, 1]
    ).all():
        raise ValueError(
            "Unexpected predicted class labels."
        )

    if not np.isfinite(phishing_probabilities).all():
        raise ValueError(
            "Invalid phishing probabilities detected."
        )

    if not (
        (phishing_probabilities >= 0)
        & (phishing_probabilities <= 1)
    ).all():
        raise ValueError(
            "Phishing probabilities are outside the valid range."
        )


    # ========================================================
    # FALSE POSITIVE ERROR CALCULATION
    # ========================================================

    false_positive_mask = (
        (actual_labels == LEGITIMATE_LABEL)
        & (predicted_labels == PHISHING_LABEL)
    )

    false_positive_count = int(
        false_positive_mask.sum()
    )

    correctly_classified_legitimate = int(
        (
            (actual_labels == LEGITIMATE_LABEL)
            & (predicted_labels == LEGITIMATE_LABEL)
        ).sum()
    )

    if (
        false_positive_count
        + correctly_classified_legitimate
        != len(dataset)
    ):
        raise ValueError(
            "Classification count verification failed."
        )


    # ========================================================
    # INDIVIDUAL EMAIL PREDICTION RESULTS
    # ========================================================

    prediction_results = pd.DataFrame({

        "email_id":
            dataset["email_id"].to_numpy(),

        "actual_label":
            actual_labels,

        "predicted_label":
            predicted_labels,

        "phishing_probability":
            phishing_probabilities,

        "false_positive":
            false_positive_mask

    })


    # ========================================================
    # BASELINE ANALYSIS OUTPUT
    # ========================================================

    return {

        "model": selected_model,

        "model_version": "Baseline",

        "total_emails": len(dataset),

        "false_positives": false_positive_count,

        "correctly_classified_legitimate":
            correctly_classified_legitimate,

        "execution_time_seconds":
            execution_time,

        "predictions":
            prediction_results

    }
