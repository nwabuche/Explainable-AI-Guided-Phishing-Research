import streamlit as st
import pandas as pd
import hashlib
import json
from pathlib import Path
from utils.baseline_analysis import run_baseline_analysis

# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Powered Phishing Email Detection System",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "datasets" /
    "Common_Legitimate_Test_3600.csv"
)

MANIFEST_PATH = (
    BASE_DIR / "datasets" /
    "Common_Legitimate_Test_Manifest.json"
)

EXPECTED_SHA256 = (
    "a0e99390bf7ae0340252e23316586c0696a58cb1d2244be7794039d001b40a79"
)

MODELS = [
    "Logistic Regression",
    "Random Forest",
    "DistilBERT"
]


# ============================================================
# COMMON TESTING DATASET LOADING AND VERIFICATION
# ============================================================

@st.cache_data
def load_testing_dataset():

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "Common testing dataset not found."
        )

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            "Dataset manifest not found."
        )

    dataset_sha256 = hashlib.sha256(
        DATASET_PATH.read_bytes()
    ).hexdigest()

    with MANIFEST_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    if dataset_sha256 != EXPECTED_SHA256:
        raise ValueError(
            "Dataset SHA-256 verification failed."
        )

    if dataset_sha256 != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset manifest verification failed."
        )

    dataset = pd.read_csv(
        DATASET_PATH,
        float_precision="round_trip"
    )

    if len(dataset) != 3600:
        raise ValueError(
            "Unexpected testing dataset size."
        )

    if dataset.columns.tolist() != manifest["columns"]:
        raise ValueError(
            "Unexpected dataset structure."
        )

    if not dataset["label"].eq(0).all():
        raise ValueError(
            "Unexpected testing class labels."
        )

    if dataset["email_text"].isna().any():
        raise ValueError(
            "Missing email text detected."
        )

    if dataset["email_id"].isna().any():
        raise ValueError(
            "Missing email IDs detected."
        )

    return dataset


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(
    "AI-Powered Phishing Email Detection System"
)

st.subheader(
    "Explainability-Guided Phishing Email Detection"
)

st.write(
    "An intelligent email classification system designed "
    "to reduce false positives without increasing "
    "false negatives."
)

st.divider()


# ============================================================
# DATASET INTEGRITY VERIFICATION
# ============================================================

try:

    testing_dataset = load_testing_dataset()

except Exception as error:

    st.error(
        "Dataset verification failed. Please try again later."
    )

    st.stop()


# ============================================================
# COMMON TESTING DATASET SUMMARY
# ============================================================

st.header("Common Testing Dataset")

dataset_col1, dataset_col2, dataset_col3 = st.columns(3)

dataset_col1.metric(
    "Total Testing Emails",
    f"{len(testing_dataset):,}"
)

dataset_col2.metric(
    "Legitimate Emails",
    f"{int(testing_dataset['label'].eq(0).sum()):,}"
)

dataset_col3.metric(
    "Actual Class Label",
    "0 - Legitimate"
)

st.success(
    "Common testing dataset successfully verified."
)

st.divider()


# ============================================================
# ANALYSIS RESULTS INITIALISATION
# ============================================================

if "analysis_results" not in st.session_state:

    st.session_state.analysis_results = {

        model: {
            "baseline_fp": None,
            "shap_fp": None
        }

        for model in MODELS
    }


# ============================================================
# CLASSIFICATION MODEL SELECTION
# ============================================================

st.header("Classification Model Selection")

selected_model = st.radio(
    "Select a classification model:",
    MODELS,
    horizontal=True
)

st.write(
    f"Selected model: **{selected_model}**"
)

st.divider()


# ============================================================
# BASELINE AND SHAP-GUIDED ANALYSIS
# ============================================================

st.header("Email Classification Analysis")

baseline_col, shap_col = st.columns(2)

with baseline_col:

    st.subheader("Baseline Analysis")

    if st.button(
        "Run Baseline",
        key="run_baseline",
        width="stretch"
    ):

        if selected_model in ("Logistic Regression", "Random Forest", "DistilBERT"):

            try:

                with st.spinner(
                    "Classifying 3,600 legitimate emails..."
                ):

                    baseline_result = run_baseline_analysis(
                        selected_model,
                        testing_dataset
                    )

                st.session_state.analysis_results[
                    selected_model
                ]["baseline_fp"] = int(
                    baseline_result["false_positives"]
                )

                st.success(
                    "Baseline classification completed successfully."
                )

            except Exception as error:

                st.error(
                    "Baseline classification could not be completed. Please try again."
                )

        else:

            st.info(
                f"{selected_model} baseline analysis "
                "module integration is pending."
            )

    baseline_fp = st.session_state.analysis_results[
        selected_model
    ]["baseline_fp"]

    if baseline_fp is not None:

        total_classified = len(testing_dataset)

        correctly_classified = total_classified - baseline_fp

        st.metric(
            "Total Emails Classified",
            f"{total_classified:,}"
        )

        correct_col, error_col = st.columns(2)

        with correct_col:

            st.metric(
                "Correctly Classified Legitimate Emails",
                f"{correctly_classified:,}"
            )

        with error_col:

            st.metric(
                "False Positive Errors",
                f"{baseline_fp:,}"
            )

with shap_col:

    from utils.shap_analysis import run_shap_analysis

    st.subheader("SHAP-Guided Analysis")

    if st.button(
        "Run SHAP",
        key="run_shap",
        use_container_width=True
    ):

        if selected_model in ("Logistic Regression", "Random Forest", "DistilBERT"):

            try:

                with st.spinner(
                    "Running combined SHAP-guided analysis..."
                ):

                    shap_result = run_shap_analysis(
                        selected_model,
                        testing_dataset
                    )

                    st.session_state.analysis_results[
                        selected_model
                    ]["shap_fp"] = int(
                        shap_result["false_positives"]
                    )

                st.success(
                    "SHAP-guided analysis completed successfully."
                )

            except Exception as error:

                st.error(
                    "SHAP-guided analysis could not be completed. Please try again."
                )

        else:

            st.info(
                f"{selected_model} SHAP-guided "
                "analysis module integration is pending."
            )

    shap_fp = st.session_state.analysis_results[
        selected_model
    ]["shap_fp"]

    if shap_fp is not None:

        total_classified = len(testing_dataset)

        correctly_classified = (
            total_classified - shap_fp
        )

        total_col, correct_col, error_col = st.columns(3)

        with total_col:

            st.metric(
                "Total Classified",
                f"{total_classified:,}"
            )

        with correct_col:

            st.metric(
                "Correctly Classified",
                f"{correctly_classified:,}"
            )

        with error_col:

            st.metric(
                "False Positive Errors",
                f"{shap_fp:,}"
            )

st.divider()


# ============================================================
# SELECTED MODEL PERFORMANCE COMPARISON
# ============================================================

st.header("Selected Model Performance Comparison")

selected_results = (
    st.session_state.analysis_results[selected_model]
)

baseline_fp = selected_results["baseline_fp"]
shap_fp = selected_results["shap_fp"]

result_col1, result_col2 = st.columns(2)

result_col1.metric(
    "Baseline FP Errors",
    baseline_fp if baseline_fp is not None else "—"
)

result_col2.metric(
    "SHAP FP Errors",
    shap_fp if shap_fp is not None else "—"
)

reduction = None
percentage_reduction = None

if baseline_fp is not None and shap_fp is not None:

    reduction = baseline_fp - shap_fp

    if baseline_fp > 0:

        percentage_reduction = (
            reduction / baseline_fp
        ) * 100

reduction_col1, reduction_col2 = st.columns(2)

reduction_col1.metric(
    "FP Reduction",
    reduction if reduction is not None else "—"
)

reduction_col2.metric(
    "Percentage Reduction",
    (
        f"{percentage_reduction:.2f}%"
        if percentage_reduction is not None
        else "—"
    )
)

st.divider()


# ============================================================
# INDIVIDUAL MODEL CONCLUSION
# ============================================================

st.header("Individual Model Conclusion")

if baseline_fp is None or shap_fp is None:

    st.info(
        "Awaiting baseline and SHAP-guided "
        "classification results."
    )

elif shap_fp < baseline_fp:

    st.success(
        f"The integrated SHAP-guided approaches "
        f"reduced false positives in {selected_model} "
        f"by {baseline_fp - shap_fp}."
    )

elif shap_fp == baseline_fp:

    st.info(
        f"The integrated SHAP-guided approaches "
        f"maintained the baseline false positive "
        f"count in {selected_model}."
    )

else:

    st.warning(
        f"The integrated SHAP-guided approaches "
        f"increased false positives in {selected_model} "
        f"by {shap_fp - baseline_fp}."
    )

st.divider()


# ============================================================
# COMPARATIVE PERFORMANCE SUMMARY
# ============================================================

st.header("Comparative Performance Summary")

comparison_records = []

for model in MODELS:

    results = st.session_state.analysis_results[model]

    baseline = results["baseline_fp"]
    shap = results["shap_fp"]

    difference = None
    percentage = None

    if baseline is not None and shap is not None:

        difference = baseline - shap

        if baseline > 0:

            percentage = (
                difference / baseline
            ) * 100

    comparison_records.append({

        "Classification Model": model,

        "Baseline FP":
            str(baseline)
            if baseline is not None else "—",

        "SHAP FP":
            str(shap)
            if shap is not None else "—",

        "FP Reduction":
            str(difference)
            if difference is not None else "—",

        "Percentage Reduction":
            f"{percentage:.2f}%"
            if percentage is not None else "—"

    })

comparison_df = pd.DataFrame(
    comparison_records
)

st.dataframe(
    comparison_df,
    hide_index=True,
    use_container_width=True
)

st.divider()


# ============================================================
# AUTOMATIC OVERALL RESEARCH CONCLUSION
# ============================================================

st.header("Automatic Overall Research Conclusion")

all_results_available = all(

    results["baseline_fp"] is not None
    and results["shap_fp"] is not None

    for results in
    st.session_state.analysis_results.values()

)

if not all_results_available:

    st.info(
        "The overall conclusion will be generated "
        "after all six classification analyses "
        "have been completed."
    )

else:

    reduced_models = []

    unchanged_models = []

    increased_models = []

    for model, results in (
        st.session_state.analysis_results.items()
    ):

        baseline = results["baseline_fp"]
        shap = results["shap_fp"]

        if shap < baseline:

            reduced_models.append(model)

        elif shap == baseline:

            unchanged_models.append(model)

        else:

            increased_models.append(model)

    st.write(
        "Models with reduced false positives: "
        + (
            ", ".join(reduced_models)
            if reduced_models else "None"
        )
    )

    st.write(
        "Models with unchanged false positives: "
        + (
            ", ".join(unchanged_models)
            if unchanged_models else "None"
        )
    )

    st.write(
        "Models with increased false positives: "
        + (
            ", ".join(increased_models)
            if increased_models else "None"
        )
    )

    if len(reduced_models) == len(MODELS):

        st.success(
            "All three classification models achieved "
            "a reduction in false positives."
        )

    else:

        st.info(
            "The integrated SHAP-guided approaches "
            "produced the model-specific outcomes "
            "reported above."
        )

st.caption(
    "This analysis evaluates false positives using "
    "3,600 verified legitimate testing emails. "
    "False negative preservation requires separate "
    "evaluation using phishing emails."
)

from utils.baseline_analysis import run_baseline_analysis

# ============================================================
# REAL-TIME EMAIL CLASSIFICATION
# ============================================================

from time import perf_counter
from models.distilbert.improved.a7_predict import predict_a7_email

st.divider()

st.header("Real-Time Email Classification")

st.caption(
    "Powered by SHAP-Guided DistilBERT"
)

# Window 1: Email Input

st.subheader("Email Input")

new_email = st.text_area(
    "Enter or paste a new email",
    height=200,
    placeholder="Enter the email subject and message here...",
    key="realtime_email_input"
)

def clear_realtime_email():
    st.session_state["realtime_email_input"] = ""
    st.session_state.pop("realtime_result", None)


button_col1, button_col2 = st.columns(2)

with button_col1:
    classify_clicked = st.button(
        "Classify Email",
        key="realtime_classify_button"
    )

with button_col2:
    st.button(
        "Clear Email",
        key="realtime_clear_button",
        on_click=clear_realtime_email
    )

if classify_clicked:
    st.session_state.pop("realtime_result", None)

    if not new_email.strip():
        st.warning("Please enter an email to classify.")

    else:
        try:
            with st.spinner("Classifying email..."):

                start_time = perf_counter()

                result = predict_a7_email(new_email)

                execution_time = perf_counter() - start_time

                st.session_state["realtime_result"] = {
                    "email": new_email,
                    "result": result,
                    "execution_time": execution_time
                }

        except Exception as error:
            st.error("Email classification could not be completed. Please try again.")

# Window 2: Classification Output

st.subheader("Classification Output")

saved_result = st.session_state.get("realtime_result")

with st.container(border=True):

    if saved_result and saved_result["email"] == new_email:

        result = saved_result["result"]

        if result["predicted_label"] == 1:
            st.error("Classification: PHISHING EMAIL")

        else:
            st.success("Classification: LEGITIMATE EMAIL")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Legitimate Probability",
                f"{result['legitimate_probability'] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Phishing Probability",
                f"{result['phishing_probability'] * 100:.2f}%"
            )

        st.write(
            f"Execution Time: "
            f"{saved_result['execution_time']:.4f} seconds"
        )

        st.caption(
            "Model: SHAP-Guided DistilBERT — A7.4 Run 02"
        )

    else:
        st.info("Classified Email Output.")

