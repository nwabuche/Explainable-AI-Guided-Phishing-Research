# ============================================================
# LOGISTIC REGRESSION BASELINE PREDICTION MODULE
# Original locked research model
# ============================================================

from pathlib import Path
from functools import lru_cache

import joblib


BASELINE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASELINE_DIR /
    "LR1_6_0_Locked_Logistic_Regression.joblib"
)

VECTORIZER_PATH = (
    BASELINE_DIR /
    "LR1_6_0_Locked_TFIDF_Vectorizer.joblib"
)

THRESHOLD = 0.50
EXPECTED_FEATURES = 50000


# Load original locked artifacts
@lru_cache(maxsize=1)
def load_baseline_artifacts():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    if model.n_features_in_ != EXPECTED_FEATURES:
        raise ValueError("Unexpected model feature dimension.")

    if len(vectorizer.get_feature_names_out()) != EXPECTED_FEATURES:
        raise ValueError("Unexpected vectorizer feature dimension.")

    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model class labels.")

    return model, vectorizer


# Baseline email prediction
def predict_baseline(email_text):

    if not isinstance(email_text, str):
        raise TypeError("Email input must be text.")

    if not email_text.strip():
        raise ValueError("Please enter an email for analysis.")

    model, vectorizer = load_baseline_artifacts()

    # Apply original fitted TF-IDF vectorizer
    email_features = vectorizer.transform(
        [email_text]
    ).tocsr()

    # Calculate original model probabilities
    probabilities = model.predict_proba(
        email_features
    )[0]

    legitimate_probability = float(probabilities[0])
    phishing_probability = float(probabilities[1])

    # Apply original classification threshold
    predicted_label = int(
        phishing_probability >= THRESHOLD
    )

    classification = (
        "Phishing"
        if predicted_label == 1
        else "Legitimate"
    )

    return {
        "model": "Logistic Regression",
        "model_version": "Baseline",
        "predicted_label": predicted_label,
        "classification": classification,
        "legitimate_probability": legitimate_probability,
        "phishing_probability": phishing_probability,
        "threshold": THRESHOLD
    }