from pathlib import Path
import joblib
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
    path = MODELS_DIR / "best_model.joblib"
    if path.exists():
        pipeline = joblib.load(path)
        return pipeline, type(pipeline.steps[-1][1]).__name__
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

    margin = float(model.decision_function([cleaned])[0])
    return label, margin, cleaned


st.title("SMS Spam Detection System")
st.caption("CS432 | Linear SVM trained on English messages")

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
            label, margin, cleaned = classify_message(model, sms_text)
            if label == "Spam":
                st.error("Result: **Spam**")
            else:
                st.success("Result: **Ham**")

            st.info(f"Linear SVM decision score: {margin:+.3f}")
            st.caption("Positive scores indicate spam. This score is not a probability.")

            with st.expander("See cleaned text used by the model"):
                st.code(cleaned if cleaned else "(empty)")

elif page == "Dataset Analysis":
    st.subheader("Dataset Analysis")
    st.caption("Raw counts before deduplication. Word clouds use training data only.")
    if df is not None:
        col_a, col_b = st.columns(2)
        col_a.write("**Messages per Class**")
        col_a.dataframe(
            df["label"].value_counts().rename_axis("Class").reset_index(name="Count"),
            width="stretch",
        )
        col_b.write("**Average Length (Characters)**")
        col_b.dataframe(
            df.groupby("label")["char_length"].mean().round(1).rename_axis("Class").reset_index(name="Avg Length"),
            width="stretch",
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
            st.image(str(img_path), width="stretch")

elif page == "Model Performance":
    st.subheader("Model Performance")
    st.write("Selected by five-fold spam F1: Linear SVM. The table shows test scores.")
    comp_df = load_results()
    if comp_df is not None:
        st.dataframe(comp_df, width="stretch")
    else:
        st.info("`results/model_comparison.csv` was not found.")

    perf_plots = [
        ("Model Comparison", FIGURES_DIR / "model_comparison.png"),
        ("ROC Curves", FIGURES_DIR / "roc_curves.png"),
        ("Training validation scores", FIGURES_DIR / "validation.png"),
        ("Linear SVM Confusion Matrix", FIGURES_DIR / "svm_confusion_matrix.png"),
        ("Naive Bayes Confusion Matrix", FIGURES_DIR / "naive_bayes_confusion_matrix.png"),
        ("Logistic Regression Confusion Matrix", FIGURES_DIR / "logistic_regression_confusion_matrix.png"),
    ]
    for title, img_path in perf_plots:
        if img_path.exists():
            st.markdown(f"**{title}**")
            st.image(str(img_path), width="stretch")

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