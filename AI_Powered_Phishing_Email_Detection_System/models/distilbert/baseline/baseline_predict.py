# ============================================================
# STEP 6.5.2 — DISTILBERT BASELINE PREDICTION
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
# BASELINE CONFIGURATION
# ============================================================

MODEL_DIR = Path(__file__).resolve().parent

MAX_LENGTH = 256
BATCH_SIZE = 8
DECISION_THRESHOLD = 0.50
SEED = 42

DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
torch.set_num_threads(4)


# ============================================================
# LOAD ORIGINAL TRAINED MODEL AND TOKENIZER
# ============================================================

@lru_cache(maxsize=1)
def load_baseline_artifacts():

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
# BATCH PREDICTION
# ============================================================

def predict_baseline_batch(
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

    model, tokenizer = load_baseline_artifacts()

    total_emails = len(email_texts)

    probability_batches = []
    prediction_batches = []

    start_time = perf_counter()

    if show_progress:

        print("\nDISTILBERT BASELINE PREDICTION")
        print("Execution device:", DEVICE)
        print("Total emails:", total_emails)
        print("Batch size:", BATCH_SIZE)
        print("Maximum token length:", MAX_LENGTH)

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
                padding=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(DEVICE)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            probability_batches.append(
                probabilities.cpu().numpy()
            )

            prediction_batches.append(
                predictions.cpu().numpy()
            )

            batch_number = (
                start // BATCH_SIZE
            ) + 1

            if show_progress and (
                batch_number % 10 == 0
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

    probabilities = np.concatenate(
        probability_batches,
        axis=0
    )

    predictions = np.concatenate(
        prediction_batches,
        axis=0
    ).astype(np.int32)

    if probabilities.shape != (total_emails, 2):

        raise ValueError(
            "Unexpected probability dimensions."
        )

    if len(predictions) != total_emails:

        raise ValueError(
            "Prediction count mismatch."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    if not np.isin(predictions, [0, 1]).all():

        raise ValueError(
            "Invalid classification labels."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    ):

        raise ValueError(
            "Probability consistency check failed."
        )

    return pd.DataFrame({

        "Legitimate_Probability":
            probabilities[:, 0],

        "Phishing_Probability":
            probabilities[:, 1],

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
# SINGLE EMAIL PREDICTION
# ============================================================

def predict_baseline(email_text):

    result = predict_baseline_batch(
        [email_text],
        show_progress=False
    ).iloc[0]

    return {

        "model": "DistilBERT",

        "model_version": "Locked Baseline",

        "predicted_label":
            int(result["Baseline_Prediction"]),

        "classification":
            result["Classification"],

        "legitimate_probability":
            float(result["Legitimate_Probability"]),

        "phishing_probability":
            float(result["Phishing_Probability"]),

        "threshold":
            DECISION_THRESHOLD

    }
