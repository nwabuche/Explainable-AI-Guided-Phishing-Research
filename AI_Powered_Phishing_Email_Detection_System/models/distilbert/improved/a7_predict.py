# ============================================================
# STEP 6.6.2 — SHAP-GUIDED DISTILBERT PREDICTION
# A7.4 RUN 02 — CONTEXTUAL SUPERVISION
# ============================================================

from pathlib import Path
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_DIR = (
    Path(__file__).resolve().parent
    / "A7_4_Run_02"
)

MAX_LENGTH = 256
BATCH_SIZE = 16
DECISION_THRESHOLD = 0.50
SEED = 42

DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
torch.set_num_threads(4)


# ============================================================
# LOAD ORIGINAL SHAP-GUIDED MODEL AND TOKENIZER
# ============================================================

@lru_cache(maxsize=1)
def load_a7_artifacts():

    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json"
    ]

    for filename in required_files:

        if not (MODEL_DIR / filename).is_file():

            raise FileNotFoundError(
                f"Required artifact missing: {filename}"
            )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )
    )

    if model.config.model_type != "distilbert":

        raise ValueError(
            "Unexpected model architecture."
        )

    if model.config.num_labels != 2:

        raise ValueError(
            "Unexpected number of classification labels."
        )

    model = model.to(DEVICE)

    model.eval()

    return model, tokenizer


# ============================================================
# SHAP-GUIDED BATCH PREDICTION
# ============================================================

def predict_a7(
    email_texts,
    show_progress=True
):

    email_texts = list(email_texts)

    if not email_texts:

        raise ValueError("No emails provided.")

    if not all(
        isinstance(text, str) and text.strip()
        for text in email_texts
    ):

        raise ValueError(
            "Invalid email text detected."
        )

    model, tokenizer = load_a7_artifacts()

    total_emails = len(email_texts)

    probability_batches = []

    start_time = perf_counter()

    if show_progress:

        print("\nSHAP-GUIDED DISTILBERT PREDICTION")
        print("Selected model: A7.4 Run 02")
        print("Execution device:", DEVICE)
        print("Total emails:", total_emails)
        print("Batch size:", BATCH_SIZE)
        print("Maximum token length:", MAX_LENGTH)
        print("Decision threshold:", DECISION_THRESHOLD)

    with torch.inference_mode():

        for start in range(
            0, total_emails, BATCH_SIZE
        ):

            stop = min(
                start + BATCH_SIZE,
                total_emails
            )

            batch_texts = email_texts[start:stop]

            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(DEVICE)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits

            phishing_probabilities = torch.softmax(
                logits.float(),
                dim=1
            )[:, 1]

            probability_batches.append(
                phishing_probabilities.cpu()
                .numpy()
                .astype(np.float64)
            )

            batch_number = (
                start // BATCH_SIZE
            ) + 1

            if show_progress and (
                batch_number % 5 == 0
                or stop == total_emails
            ):

                elapsed = (
                    perf_counter() - start_time
                )

                percentage = (
                    stop / total_emails
                ) * 100

                print(
                    f"Processed: {stop}/{total_emails} "
                    f"({percentage:.2f}%) | "
                    f"Elapsed: {elapsed:.2f}s",
                    flush=True
                )

    # ========================================================
    # CONSOLIDATE PREDICTIONS
    # ========================================================

    phishing_probabilities = np.concatenate(
        probability_batches
    )

    legitimate_probabilities = (
        1.0 - phishing_probabilities
    )

    predictions = (
        phishing_probabilities
        >= DECISION_THRESHOLD
    ).astype(np.int32)

    if len(predictions) != total_emails:

        raise ValueError(
            "Prediction count mismatch."
        )

    if not np.isfinite(
        phishing_probabilities
    ).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    if not (
        (phishing_probabilities >= 0)
        & (phishing_probabilities <= 1)
    ).all():

        raise ValueError(
            "Probability range check failed."
        )

    if not np.isin(
        predictions, [0, 1]
    ).all():

        raise ValueError(
            "Invalid classification labels."
        )

    return pd.DataFrame({

        "Legitimate_Probability":
            legitimate_probabilities,

        "Phishing_Probability":
            phishing_probabilities,

        "Adjusted_Prediction":
            predictions,

        "Classification":
            np.where(
                predictions == 1,
                "Phishing",
                "Legitimate"
            )

    })


# ============================================================
# SINGLE EMAIL PREDICTION
# ============================================================

def predict_a7_email(email_text):

    result = predict_a7(
        [email_text],
        show_progress=False
    ).iloc[0]

    return {

        "model": "DistilBERT",

        "model_version":
            "A7.4 Run 02",

        "selected_approach":
            "SHAP-Guided Contextual Supervision",

        "predicted_label":
            int(result["Adjusted_Prediction"]),

        "classification":
            result["Classification"],

        "legitimate_probability":
            float(result["Legitimate_Probability"]),

        "phishing_probability":
            float(result["Phishing_Probability"]),

        "threshold":
            DECISION_THRESHOLD

    }
