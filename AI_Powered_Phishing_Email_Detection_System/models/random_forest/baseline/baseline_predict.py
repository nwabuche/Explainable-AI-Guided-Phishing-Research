from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb


# ============================================================
# RANDOM FOREST LOCKED BASELINE CONFIGURATION
# ============================================================

BASELINE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASELINE_DIR / "RF_Baseline_Model.json"

VECTORIZER_PATH = (
    BASELINE_DIR / "RF_TFIDF_Vectorizer.joblib"
)

DECISION_THRESHOLD = 0.50
EXPECTED_FEATURES = 20000


# ============================================================
# LOAD ORIGINAL LOCKED BASELINE ARTIFACTS
# ============================================================

@lru_cache(maxsize=1)
def load_baseline_artifacts():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Baseline model not found.")

    if not VECTORIZER_PATH.is_file():
        raise FileNotFoundError("Baseline vectorizer not found.")

    vectorizer = joblib.load(VECTORIZER_PATH)

    model = xgb.Booster()
    model.load_model(str(MODEL_PATH))

    model.set_param({
        "device": "cpu",
        "nthread": 4
    })

    feature_names = (
        vectorizer.get_feature_names_out().tolist()
    )

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError("Vectorizer feature count mismatch.")

    if model.num_features() != EXPECTED_FEATURES:
        raise ValueError("Model feature count mismatch.")

    if model.feature_names is not None:

        if model.feature_names != feature_names:
            raise ValueError("Model feature ordering mismatch.")

    return model, vectorizer


# ============================================================
# BATCH BASELINE PREDICTION
# ============================================================

def predict_baseline_batch(email_texts):

    email_texts = list(email_texts)

    if not email_texts:
        raise ValueError("No emails provided.")

    if not all(
        isinstance(text, str) and text.strip()
        for text in email_texts
    ):
        raise ValueError("Invalid email text detected.")

    model, vectorizer = load_baseline_artifacts()

    feature_names = (
        vectorizer.get_feature_names_out().tolist()
    )

    X = vectorizer.transform(email_texts)

    dmatrix = xgb.DMatrix(
        X,
        feature_names=feature_names
    )

    phishing_probabilities = model.predict(
        dmatrix,
        validate_features=True
    )

    if not np.isfinite(phishing_probabilities).all():
        raise ValueError("Invalid prediction probabilities.")

    predictions = (
        phishing_probabilities >= DECISION_THRESHOLD
    ).astype(np.int32)

    return pd.DataFrame({
        "Legitimate_Probability":
            1.0 - phishing_probabilities,

        "Phishing_Probability":
            phishing_probabilities,

        "Baseline_Prediction":
            predictions,

        "Classification":
            np.where(
                predictions == 1,
                "Phishing",
                "Legitimate"
            )
    })


# ============================================================
# INDIVIDUAL EMAIL PREDICTION
# ============================================================

def predict_baseline(email_text):

    result = predict_baseline_batch(
        [email_text]
    ).iloc[0]

    return {
        "model": "Random Forest",
        "model_version": "Locked Baseline",

        "predicted_label":
            int(result["Baseline_Prediction"]),

        "classification":
            result["Classification"],

        "legitimate_probability":
            float(result["Legitimate_Probability"]),

        "phishing_probability":
            float(result["Phishing_Probability"]),

        "threshold": DECISION_THRESHOLD
    }