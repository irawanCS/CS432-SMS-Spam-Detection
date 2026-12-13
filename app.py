from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import normalize_text

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "SMSSpamCollection"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"


@st.cache_resource
def load_best_model():
    for candidate in ["best_model.joblib", "best_model.pkl", "Linear_SVM.joblib"]:
        model_path = MODELS_DIR / candidate
        if model_path.exists():
            return joblib.load(model_path), candidate
    return None, None


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        quoting=3,
    )
    df = df.dropna(subset=["label", "message"]).copy()
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
    df["char_length"] = df["message"].astype(str).str.len()
    return df


@st.cache_data
def load_results():
    csv_path = RESULTS_DIR / "model_comparison.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def classify_message(model, raw_text: str):
    cleaned = normalize_text(raw_text)
    pred = model.predict([cleaned])[0]
    label = "Spam" if str(pred) in {"1", "spam", "Spam"} else "Ham"

    confidence = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        confidence = f"{float(np.max(probs)) * 100:.2f}%"
    elif hasattr(model, "decision_function"):
        margin = float(model.decision_function([cleaned])[0])
        est_prob = 1.0 / (1.0 + np.exp(-margin))
        confidence = f"{est_prob * 100:.2f}% (estimated from decision margin)"

    return label, confidence, cleaned


st.title("📩 SMS Spam Detection System")
st.caption("CS432 AI project — quick SMS spam checker (messages aren't saved).")

page = st.sidebar.radio(
    "Sections",
    [
        "Home",
        "SMS Detector",
        "Dataset Analysis",
        "Model Performance",
        "About Project",
    ],
)

model, model_name = load_best_model()
df = load_dataset()

if page == "Home":
    st.subheader("Home")
    st.write(
        "This app checks SMS messages and classifies them as **Ham** (normal message) "
        "or **Spam** using our text cleaning (`preprocessing.py`), TF-IDF features, "
        "and trained ML models."
    )
    if model_name:
        st.success(f"Loaded model: `{model_name}`")
    else:
        st.warning("Could not find a model file inside `models/`.")

    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Messages", f"{len(df):,}")
        c2.metric("Ham", f"{(df['label'] == 'ham').sum():,}")
        c3.metric("Spam", f"{(df['label'] == 'spam').sum():,}")

elif page == "SMS Detector":
    st.subheader("SMS Detector")
    sms_text = st.text_area(
        "Type or paste an SMS message:",
        height=140,
        placeholder="Example: FREE entry into our weekly prize draw! Reply WIN now.",
    )

    if st.button("Check Message", type="primary"):
        if not sms_text or not sms_text.strip():
            st.warning("Please write a message first — empty input cannot be checked.")
        elif model is None:
            st.error("No model loaded. Check the `models/` folder.")
        else:
            label, confidence, cleaned = classify_message(model, sms_text)
            if label == "Spam":
                st.error("Result: **Spam**")
            else:
                st.success("Result: **Ham**")

            if confidence:
                st.info(f"Confidence Score: **{confidence}**")
            else:
                st.info("Confidence Score: Not available for this model.")

            with st.expander("See cleaned text used by the model"):
                st.code(cleaned if cleaned else "(empty)")

elif page == "Dataset Analysis":
    st.subheader("Dataset Analysis")
    if df is not None:
        col_a, col_b = st.columns(2)
        col_a.write("**Messages per Class**")
        col_a.dataframe(
            df["label"].value_counts().rename_axis("Class").reset_index(name="Count"),
            use_container_width=True,
        )
        col_b.write("**Average Length (Characters)**")
        col_b.dataframe(
            df.groupby("label")["char_length"].mean().round(1).rename_axis("Class").reset_index(name="Avg Length"),
            use_container_width=True,
        )

    dataset_plots = [
        ("Class Distribution", FIGURES_DIR / "class_distribution.png"),
        ("Message Length Distribution", FIGURES_DIR / "message_length_distribution.png"),
        ("Spam Word Cloud", FIGURES_DIR / "spam_wordcloud.png"),
        ("Ham Word Cloud", FIGURES_DIR / "ham_wordcloud.png"),
    ]
    for title, img_path in dataset_plots:
        if img_path.exists():
            st.markdown(f"**{title}**")
            st.image(str(img_path), use_container_width=True)

elif page == "Model Performance":
    st.subheader("Model Performance")
    comp_df = load_results()
    if comp_df is not None:
        st.dataframe(comp_df, use_container_width=True)
    else:
        st.info("`results/model_comparison.csv` was not found.")

    perf_plots = [
        ("Model Comparison", FIGURES_DIR / "model_comparison.png"),
        ("ROC Curves", FIGURES_DIR / "roc_curves.png"),
        ("Confusion Matrix", RESULTS_DIR / "confusion_matrix.png"),
        ("Linear SVM Confusion Matrix", FIGURES_DIR / "svm_confusion_matrix.png"),
        ("Naive Bayes Confusion Matrix", FIGURES_DIR / "naive_bayes_confusion_matrix.png"),
        ("Logistic Regression Confusion Matrix", FIGURES_DIR / "logistic_regression_confusion_matrix.png"),
    ]
    for title, img_path in perf_plots:
        if img_path.exists():
            st.markdown(f"**{title}**")
            st.image(str(img_path), use_container_width=True)

elif page == "About Project":
    st.subheader("About Project")
    st.write(
        "This project was built for **CS432 – Artificial Intelligence** as an SMS spam detection system "
        "using basic text cleaning (`preprocessing.py`), TF-IDF features, and machine learning models "
        "(Naive Bayes, Logistic Regression, and Linear SVM)."
    )
    st.write(
        "In our part of the work, we connected the best model to a simple Streamlit app, "
        "checked privacy and real-world limitations (like English-only data and false alarms), "
        "and put the project files together cleanly. Any message typed into the detector is only checked "
        "on the spot and is not saved."
    )