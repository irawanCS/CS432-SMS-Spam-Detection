# Intelligent SMS Spam Detection System (CS432)

An English SMS classifier using text normalization, TF-IDF, Multinomial Naive Bayes, Logistic Regression, Linear SVM, and a Streamlit interface.

**Qassim University – College of Computer**

## Team Members and Task Distribution
| Part | Student | Responsibility |
|------|---------|----------------|
| Part 1 | Rawan | Introduction & Dataset Analysis |
| Part 2 | Reem | Data Preprocessing & NLP |
| Part 3 | Jory | Algorithms & Model Training |
| Part 4 | Mariam | Model Evaluation & Results |
| Part 5 | Aliyah | System Implementation, Ethics & Integration |

## Files

- `SMS_Spam_Detection.ipynb`: full analysis, preprocessing, training, and evaluation notebook.
- `data/SMSSpamCollection`: labeled SMS data from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- `preprocessing.py`: shared normalization and vectorizer configuration.
- `evaluate.py`: evaluates saved models on the reproducible cleaned test split.
- `app.py`: Streamlit interface.
- `models/`: trained models; `best_model.joblib` is the selected Linear SVM pipeline.
- `results/`: comparison CSV, prediction examples, and confusion matrix.
- `figures/`: dataset and evaluation visualizations.
- `CS432_Report.docx`: project report.
- `CS432_Presentation.pptx`: project presentation.

## Google Colab

[Open the project in Google Colab](https://colab.research.google.com/github/irawanCS/CS432-SMS-Spam-Detection/blob/main/SMS_Spam_Detection.ipynb)

Use Runtime → Run all on CPU. The first cell checks the dataset and preprocessing file against a fixed project revision. Use the SMS detector in Part 5. No Drive mount is needed.

## Local setup

Use Python 3.12 from the repository root. Activate the environment with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS/Linux after creating it.

```sh
python -m venv .venv
# Activate as described above before continuing
python -m pip install -r requirements.txt
python -m pip check
```

Saved pipelines use scikit-learn 1.9.1. Colab trains fresh pipelines in its own environment.

## Run

From the project root:

```powershell
python evaluate.py
python -m streamlit run app.py
```

Open `SMS_Spam_Detection.ipynb` in VS Code to review or rerun the notebook. Re-running training will overwrite generated models and results; retain a backup if needed.

## Reproducible evaluation

The cleaned dataset contains 5,159 messages (4,517 ham, 642 spam). A stratified 80/20 split (`random_state=42`) gives 4,127 training and 1,032 test messages. The notebook fits TF-IDF inside each model pipeline during five-fold stratified cross-validation. The final test metrics are:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.9903 | 0.9836 | 0.9375 | 0.9600 | 0.9880 |
| Linear SVM | 0.9874 | 0.9832 | 0.9141 | 0.9474 | 0.9911 |
| Logistic Regression | 0.9806 | 0.9737 | 0.8672 | 0.9174 | 0.9939 |

Part 3 selects **Linear SVM (C = 10)** on the training split. Mean spam F1 was 0.9585 for SVM, 0.9511 for Naive Bayes and 0.9398 for logistic regression. See `results/validation.csv`. The selected pipeline flagged 2 legitimate texts and missed 11 spam texts. Naive Bayes scored higher on this test split. Earlier project versions had already examined these test results, so independent confirmation needs new data.

## Notes

- English-language research dataset; predictions are not guaranteed on modern or Arabic SMS.
- Do not commit `.venv/`, `__pycache__/`, or other machine-specific files.
- Only load `.joblib` / `.pkl` model files from trusted sources.
