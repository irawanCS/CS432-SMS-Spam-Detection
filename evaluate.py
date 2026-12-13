from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from preprocessing import normalize_text

def run_evaluation():
    df = pd.read_csv("data/SMSSpamCollection", sep="\t", header=None, names=["label", "message"], encoding="utf-8", quoting=3)
    df = df.dropna(subset=["label", "message"]).copy()
    df = df[df["label"].isin(["ham", "spam"])]
    df["clean_message"] = df["message"].map(normalize_text)
    df = df[df["clean_message"].ne("")]
    conflicts = df.groupby("clean_message")["label"].transform("nunique").gt(1)
    df = df.loc[~conflicts].drop_duplicates("clean_message").reset_index(drop=True)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    _, X_test, _, y_test = train_test_split(
        df["clean_message"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    models_dir = Path("models")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model_paths = {
        "Naive Bayes": models_dir / "Naive_Bayes.joblib",
        "Logistic Regression": models_dir / "Logistic_Regression.joblib",
        "Linear SVM": models_dir / "Linear_SVM.joblib",
    }

    rows = []
    for name, path in model_paths.items():
        model = joblib.load(path)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Spam Precision": round(precision_score(y_test, y_pred, pos_label=1), 4),
            "Spam Recall": round(recall_score(y_test, y_pred, pos_label=1), 4),
            "Spam F1-Score": round(f1_score(y_test, y_pred, pos_label=1), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_score), 4),
        })

    comparison_df = pd.DataFrame(rows).sort_values(by="Spam F1-Score", ascending=False)
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
    print(comparison_df.to_string(index=False))

if __name__ == "__main__":
    run_evaluation()
