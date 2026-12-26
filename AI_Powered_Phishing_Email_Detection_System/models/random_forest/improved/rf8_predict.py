# ============================================================
# RF8 — SHAP-GUIDED FEATURE-SPECIFIC THRESHOLD PREDICTION
# ============================================================

import json

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb

from ..baseline.baseline_predict import (
    load_baseline_artifacts,
    predict_baseline_batch
)


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

IMPROVED_DIR = Path(__file__).resolve().parent

RULE_PATH = (
    IMPROVED_DIR
    / "RF8_Feature_Thresholds"
    / "RF8_Feature_Specific_Threshold_Record.json"
)

DECISION_THRESHOLD = 0.50
EXPECTED_FEATURES = 20000
BATCH_SIZE = 128

EXPECTED_RULE_FEATURES = {
    "dear",
    "account",
    "click",
    "customer",
    "jose",
    "annie",
    "de"
}


# ------------------------------------------------------------
# 2. Load original model, vectorizer and saved rules
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def load_rf8_artifacts():

    if not RULE_PATH.is_file():
        raise FileNotFoundError(
            "RF8 threshold configuration not found."
        )

    model, vectorizer = load_baseline_artifacts()

    with open(RULE_PATH, "r", encoding="utf-8") as file:
        experiment_record = json.load(file)

    selected_rules = experiment_record["selected_rules"]

    if len(selected_rules) != 7:
        raise ValueError(
            "Unexpected number of RF8 rules."
        )

    actual_features = {
        rule["feature"]
        for rule in selected_rules
    }

    if actual_features != EXPECTED_RULE_FEATURES:
        raise ValueError(
            "RF8 selected feature mismatch."
        )

    feature_names = (
        vectorizer.get_feature_names_out()
    )

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError(
            "RF8 vectorizer feature count mismatch."
        )

    if model.num_features() != EXPECTED_FEATURES:
        raise ValueError(
            "RF8 model feature count mismatch."
        )

    feature_indices = {}

    for rule in selected_rules:

        feature = rule["feature"]

        indices = np.flatnonzero(
            feature_names == feature
        )

        if len(indices) != 1:
            raise ValueError(
                f"Invalid RF8 feature: {feature}"
            )

        feature_indices[feature] = int(indices[0])

        probability_threshold = float(
            rule["probability_threshold"]
        )

        minimum_shap = float(
            rule["minimum_shap"]
        )

        if not 0 <= probability_threshold <= 1:
            raise ValueError(
                f"Invalid probability threshold: {feature}"
            )

        if not np.isfinite(minimum_shap):
            raise ValueError(
                f"Invalid SHAP cutoff: {feature}"
            )

    return (
        model,
        vectorizer,
        selected_rules,
        feature_indices
    )


# ------------------------------------------------------------
# 3. RF8 batch prediction
# ------------------------------------------------------------

def predict_rf8(email_texts):

    email_texts = list(email_texts)

    if not email_texts:
        raise ValueError(
            "No emails provided."
        )

    if not all(
        isinstance(text, str) and text.strip()
        for text in email_texts
    ):
        raise ValueError(
            "Invalid email text detected."
        )

    (
        model,
        vectorizer,
        selected_rules,
        feature_indices
    ) = load_rf8_artifacts()

    # --------------------------------------------------------
    # 3.1 Original baseline predictions
    # --------------------------------------------------------

    baseline_results = predict_baseline_batch(
        email_texts
    )

    baseline_predictions = (
        baseline_results["Baseline_Prediction"]
        .to_numpy()
    )

    probabilities = (
        baseline_results["Phishing_Probability"]
        .to_numpy()
    )

    X = vectorizer.transform(email_texts)

    if X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            "RF8 transformed feature count mismatch."
        )

    # --------------------------------------------------------
    # 3.2 Identify eligible emails
    # --------------------------------------------------------

    candidate_masks = {}

    combined_candidates = np.zeros(
        len(email_texts),
        dtype=bool
    )

    for rule in selected_rules:

        feature = rule["feature"]

        j = feature_indices[feature]

        feature_present = (
            X[:, j].toarray().ravel() > 0
        )

        candidate = (
            (baseline_predictions == 1)
            & feature_present
            & (
                probabilities
                < float(rule["probability_threshold"])
            )
        )

        candidate_masks[feature] = candidate

        combined_candidates |= candidate

    candidate_ids = np.flatnonzero(
        combined_candidates
    )

    # --------------------------------------------------------
    # 3.3 Calculate exact Tree SHAP contributions
    # --------------------------------------------------------

    selected_shap = np.empty(
        (
            len(candidate_ids),
            len(selected_rules)
        ),
        dtype=np.float32
    )

    for start in range(
        0,
        len(candidate_ids),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(candidate_ids)
        )

        batch_ids = candidate_ids[start:end]

        batch_dm = xgb.DMatrix(
            X[batch_ids]
        )

        contributions = model.predict(
            batch_dm,
            pred_contribs=True,
            validate_features=False
        )

        expected_shape = (
            len(batch_ids),
            EXPECTED_FEATURES + 1
        )

        if contributions.shape != expected_shape:
            raise ValueError(
                "Unexpected RF8 SHAP contribution shape."
            )

        if not np.isfinite(contributions).all():
            raise ValueError(
                "Invalid RF8 SHAP contributions."
            )

        for k, rule in enumerate(selected_rules):

            j = feature_indices[
                rule["feature"]
            ]

            selected_shap[start:end, k] = (
                contributions[:, j]
            )

        del batch_dm, contributions

    # --------------------------------------------------------
    # 3.4 Apply feature-specific threshold rules
    # --------------------------------------------------------

    combined_matches = np.zeros(
        len(email_texts),
        dtype=bool
    )

    for k, rule in enumerate(selected_rules):

        feature = rule["feature"]

        matched = np.zeros(
            len(email_texts),
            dtype=bool
        )

        matched[candidate_ids] = (
            candidate_masks[feature][candidate_ids]
            & (
                selected_shap[:, k]
                >= float(rule["minimum_shap"])
            )
        )

        combined_matches |= matched

    final_predictions = (
        baseline_predictions.copy()
    )

    final_predictions[combined_matches] = 0

    # --------------------------------------------------------
    # 3.5 Return prediction results
    # --------------------------------------------------------

    return pd.DataFrame({

        "Baseline_Prediction":
            baseline_predictions,

        "Legitimate_Probability":
            1.0 - probabilities,

        "Phishing_Probability":
            probabilities,

        "Adjusted_Prediction":
            final_predictions,

        "Classification_Changed":
            baseline_predictions != final_predictions,

        "Classification":
            np.where(
                final_predictions == 1,
                "Phishing",
                "Legitimate"
            )

    })