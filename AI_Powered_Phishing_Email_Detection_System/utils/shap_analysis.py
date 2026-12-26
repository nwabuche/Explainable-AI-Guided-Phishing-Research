# ============================================================
# SHAP-GUIDED ANALYSIS MODULE
# ============================================================

import pandas as pd

from models.logistic_regression.improved.combined_predict import (
    predict_combined
)

from models.random_forest.improved.rf8_predict import (
    predict_rf8
)


COMBINED_THRESHOLD = 0.50

EXPECTED_TESTING_RECORDS = 3600


# ============================================================
# SHAP-GUIDED MODEL ANALYSIS
# ============================================================

def run_shap_analysis(selected_model, testing_dataset):

    if not isinstance(testing_dataset, pd.DataFrame):
        raise TypeError(
            "Testing dataset must be a DataFrame."
        )

    required_columns = {"email_text", "label"}

    if not required_columns.issubset(testing_dataset.columns):
        raise ValueError(
            "Required testing columns are missing."
        )

    if len(testing_dataset) != EXPECTED_TESTING_RECORDS:
        raise ValueError(
            "Unexpected testing dataset size."
        )

    if not testing_dataset["label"].eq(0).all():
        raise ValueError(
            "The testing dataset must contain only legitimate emails."
        )

    email_texts = testing_dataset["email_text"].tolist()

    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    if selected_model == "Logistic Regression":

        prediction_results = predict_combined(
            email_texts,
            threshold=COMBINED_THRESHOLD
        )

        predictions = prediction_results[
            "Combined_Prediction"
        ]

        selected_approach = "Combined SHAP-Guided Mechanism"

        decision_threshold = COMBINED_THRESHOLD

    # --------------------------------------------------------
    # RANDOM FOREST - RF8
    # --------------------------------------------------------

    elif selected_model == "Random Forest":

        prediction_results = predict_rf8(
            email_texts
        )

        predictions = prediction_results[
            "Adjusted_Prediction"
        ]

        selected_approach = (
            "RF8 - SHAP-Guided Feature-Specific Threshold Adjustment"
        )

        decision_threshold = None

    # --------------------------------------------------------
    # DISTILBERT
    # --------------------------------------------------------

    elif selected_model == "DistilBERT":
        from models.distilbert.improved.a7_predict import predict_a7, DECISION_THRESHOLD
        prediction_results = predict_a7(email_texts)
        predictions = prediction_results["Adjusted_Prediction"]
        selected_approach = "A7.4 Run 02 - SHAP-Guided Contextual Supervision"
        decision_threshold = DECISION_THRESHOLD

    else:

        raise ValueError(
            "Unsupported model selected."
        )

    # --------------------------------------------------------
    # PREDICTION VALIDATION
    # --------------------------------------------------------

    total_classified = len(predictions)

    if total_classified != EXPECTED_TESTING_RECORDS:
        raise ValueError(
            "Unexpected number of predictions."
        )

    if not predictions.isin([0, 1]).all():
        raise ValueError(
            "Invalid prediction labels detected."
        )

    correctly_classified = int(
        (predictions == 0).sum()
    )

    false_positives = int(
        (predictions == 1).sum()
    )

    if correctly_classified + false_positives != total_classified:
        raise ValueError(
            "Classification count mismatch."
        )

    # --------------------------------------------------------
    # RETURN ANALYSIS RESULTS
    # --------------------------------------------------------

    return {

        "model": selected_model,

        "analysis_type": "SHAP-Guided Analysis",

        "selected_approach": selected_approach,

        "total_classified": total_classified,

        "correctly_classified": correctly_classified,

        "false_positives": false_positives,

        "threshold": decision_threshold

    }