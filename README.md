# Customer Churn Prediction

**Live demo (Vercel):** https://customer-churn-prediction-ashy.vercel.app/

**Streamlit version:** https://customer-churn-prediction-q5kxzl9kzqgf6putmyc6yt.streamlit.app/

A machine learning project that predicts whether a customer is likely to churn based on customer demographics, service usage, contract details, and billing information.

## Project Overview

Customer churn refers to customers discontinuing a service.

This project uses machine learning to:

- Analyze customer information
- Preprocess numerical and categorical features
- Train multiple classification models
- Evaluate model performance
- Predict customer churn probability
- Provide an interactive Streamlit application

## Dataset

The project uses the Telco Customer Churn dataset.

The dataset contains:

- 7,043 customer records
- 19 input features after removing the customer ID
- 1 target variable: `Churn`

Target classes:

- `No` → 0
- `Yes` → 1

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook
- Git & GitHub

## Machine Learning Workflow

```text
Dataset
   ↓
Data Cleaning
   ↓
Feature Selection
   ↓
Train / Validation / Test Split
   ↓
Data Preprocessing
   ↓
Model Training
   ↓
Threshold Selection
   ↓
Model Evaluation
   ↓
Churn Prediction
   ↓
Streamlit Application
```

## Results

See [MODEL_CARD.md](MODEL_CARD.md) for the intended use, data split, metrics and limitations in one place.

Model: XGBoost inside a scikit-learn preprocessing pipeline. Data split: 64% train, 16% validation, 20% test (stratified, `random_state=42`). The decision threshold is picked on the validation set (best F1 among 0.3 to 0.7) and comes out at 0.4.

Test set results (1,409 customers) for the saved model in `models/churn_model.pkl`, which the app uses:

| Metric | Score |
| --- | --- |
| Accuracy | 0.7814 |
| Precision (churn) | 0.5797 |
| Recall (churn) | 0.6417 |
| F1 (churn) | 0.6091 |
| ROC-AUC | 0.8425 |

Confusion matrix (rows are actual, columns are predicted, order No Churn / Churn):

```text
[[861 174]
 [134 240]]
```

Re-running `python src/train.py` with current library versions gives almost the same numbers (accuracy 0.7814, F1 0.6101, ROC-AUC 0.8423), so small differences between versions are expected.

## Setup and Run

```bash
git clone https://github.com/laya-khathoon/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Train the model and print the metrics (writes `models/churn_model.pkl`):

```bash
python src/train.py
```

Predict for a sample customer from the command line:

```bash
python src/predict.py
```

`predict_customer` checks the input row first and raises a clear error for a
missing field, more than one row, a negative or non-numeric tenure or charge,
a `SeniorCitizen` value other than 0 or 1, a Yes/No field that is not exactly `Yes` or `No`, or an unknown gender, contract or internet service. A blank `TotalCharges` is
allowed, because brand new customers have none in the Telco data.

To score several customers at once, pass a DataFrame of rows:

```python
from src.predict import (count_at_risk, expected_churners, predict_many,
                         risk_band_counts, risk_level, top_risk_customers)

results = predict_many(customers, model_data)
count_at_risk(results)      # {"customers": 40, "high_risk": 6, "predicted_churn": 9}
risk_band_counts(results)   # {"Low": 26, "Medium": 8, "High": 6}
top_risk_customers(results, limit=5)   # the five most likely to churn, first
expected_churners(results)  # how many the batch is expected to lose, e.g. 40.5
```

`predict_many` returns one dict per row (probability, yes/no at the saved
threshold and the Low/Medium/High band) and names the failing row number when
one row is bad, instead of failing the whole batch. `top_risk_customers` ranks
those results for the retention call list, `expected_churners` adds the
probabilities up so a batch of 100 customers at 40% each is expected to lose
40 of them even though none is over the line, and `risk_band_counts` gives the
three band totals with every band always present.

Run the Streamlit app:

```bash
streamlit run app.py
```

If `models/churn_model.pkl` is missing or was saved with a different library version, the app retrains it once on startup.

Run the test suite (offline, uses the bundled CSV and saved model):

```bash
python -m pytest tests/
```

184 tests across 27 files. They are offline: they use the bundled CSV and the
saved model, so no training run and no network are needed.

## Project Structure

```text
app.py               Streamlit app
web_model.py         Model wrapper used by the serverless API
api/index.py         Vercel Python function behind the static page
public/index.html    Static page the Vercel function serves
scripts/             export_web_model.py, which writes api/model_web.json
src/train.py         Training and evaluation pipeline (importable functions)
src/predict.py       Sample prediction script (importable functions)
tests/               Offline pytest suite for training and prediction
data/                Telco customer churn CSV
models/              Saved model and preprocessing pipeline
notebooks/           Data exploration
MODEL_CARD.md        What the model is, what it was trained on and its limits
VERCEL_DEPLOYMENT.md Deploy steps for the serverless version
vercel.json          Vercel build and security headers
requirements.txt     Direct dependencies
```

## Deployment

The app runs on two hosts from the same repository:

- **Streamlit Community Cloud** builds `app.py` from `main`. This is the version with the full training and evaluation pages.
- **Vercel** serves `public/index.html` and calls the Python function in `api/index.py`, which reads the model exported by `scripts/export_web_model.py` into `api/model_web.json`. That keeps the serverless function small. Steps and environment notes: [VERCEL_DEPLOYMENT.md](VERCEL_DEPLOYMENT.md).

After retraining, run `python scripts/export_web_model.py` before deploying, or
the Vercel version keeps answering with the old model.

## Risk bands

The probability the model prints is turned into a display band by
`risk_level` in `src/predict.py`, and the Vercel page in `api/index.py` uses
the same numbers, so one probability never gets two labels:

| Band | Probability |
| --- | --- |
| Low | below 30% |
| Medium | 30% up to 60% |
| High | 60% and above |

The bands are for reading the result, not for the decision: whether a
customer is predicted to churn still uses the threshold saved with the model.

## Pinned versions

`requirements.txt` pins pandas, numpy, scikit-learn, xgboost, joblib and
pytest to the versions the suite last ran with (184 tests, 2026-12-17).
Streamlit stays on a range because the dashboard is exercised on the live
Streamlit app rather than in the offline suite.
