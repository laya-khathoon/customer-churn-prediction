"""Predict churn for one customer with the saved model.

Run as a script from the repo root:

    python src/predict.py

The loading and prediction steps are functions so they can be
imported and tested offline; running the file directly behaves
exactly as before.
"""

import joblib
import pandas as pd


# ==========================================
# 1. Load saved model
# ==========================================

def load_model(path="models/churn_model.pkl"):
    """Load the pickle with preprocessor, model and threshold."""
    return joblib.load(path)


# ==========================================
# 2. Validate the input row
# ==========================================

# Every field the preprocessor was trained on (the Telco dataset columns
# after dropping customerID and the Churn target).
REQUIRED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def validate_customer(customer):
    """Raise a clear error when a required customer field is missing.

    The preprocessor fails with a long traceback on missing columns; naming
    the missing fields makes the real problem obvious. Extra columns are
    ignored by the preprocessor, so they are allowed.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in customer.columns]
    if missing:
        raise ValueError(
            "Missing customer fields: " + ", ".join(missing)
        )
    if len(customer) != 1:
        raise ValueError(
            f"predict_customer expects exactly one customer row, got {len(customer)}."
        )
    validate_numbers(customer)
    validate_senior_citizen(customer)
    validate_yes_no(customer)
    validate_choices(customer)
    validate_services(customer)


NUMBER_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def validate_numbers(customer):
    """Raise a clear error when tenure or a charge is negative or not a number.

    TotalCharges may be blank for a brand new customer (the Telco data has
    blanks there), so an empty value is allowed and left to the preprocessor.
    """
    for column in NUMBER_COLUMNS:
        if column not in customer.columns:
            continue
        for value in customer[column]:
            if isinstance(value, str) and not value.strip() and column == "TotalCharges":
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{column} must be a number, got {value!r}.")
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError(f"{column} must be a finite number, got {value!r}.")
            if number < 0:
                raise ValueError(f"{column} cannot be negative, got {value!r}.")


def validate_senior_citizen(customer):
    """Raise a clear error unless SeniorCitizen is 0 or 1.

    The Telco data stores it as 0 or 1. Any other value (for example the text
    "Yes") would pass through the preprocessor as an unseen number.
    """
    if "SeniorCitizen" not in customer.columns:
        return
    for value in customer["SeniorCitizen"]:
        if isinstance(value, bool) or value not in (0, 1):
            raise ValueError(f"SeniorCitizen must be 0 or 1, got {value!r}.")


YES_NO_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]


def validate_yes_no(customer):
    """Raise a clear error unless the Yes/No fields hold exactly "Yes" or "No".

    The Telco data only has those two spellings. Something like "yes" or "Y"
    would reach the encoder as an unseen category and be silently ignored.
    """
    for column in YES_NO_COLUMNS:
        if column not in customer.columns:
            continue
        for value in customer[column]:
            if value not in ("Yes", "No"):
                raise ValueError(f"{column} must be 'Yes' or 'No', got {value!r}.")


# The service fields each allow the plain Yes/No plus one "not subscribed"
# spelling, and PaymentMethod has its own four values. The dataset uses
# exactly these, so anything else would reach the encoder as an unseen
# category and be dropped without a word.
SERVICE_CHOICES = {
    "MultipleLines": ("Yes", "No", "No phone service"),
    "OnlineSecurity": ("Yes", "No", "No internet service"),
    "OnlineBackup": ("Yes", "No", "No internet service"),
    "DeviceProtection": ("Yes", "No", "No internet service"),
    "TechSupport": ("Yes", "No", "No internet service"),
    "StreamingTV": ("Yes", "No", "No internet service"),
    "StreamingMovies": ("Yes", "No", "No internet service"),
    "PaymentMethod": ("Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"),
}


def validate_services(customer):
    """Raise a clear error when a service field holds an unknown spelling.

    These fields used to pass through unchecked: a lowercase "no" or a bare
    "None" reached the encoder as an unseen category and was ignored, so the
    prediction quietly used the wrong customer. The error names the field and
    lists what it accepts.
    """
    for column, allowed in SERVICE_CHOICES.items():
        if column not in customer.columns:
            continue
        for value in customer[column]:
            if value not in allowed:
                raise ValueError(
                    f"{column} must be one of {', '.join(allowed)}, got {value!r}."
                )


CHOICES = {
    "gender": ("Female", "Male"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "InternetService": ("DSL", "Fiber optic", "No"),
}


def validate_choices(customer):
    """Raise a clear error when gender, Contract or InternetService is unknown.

    The error lists the allowed values so the fix is obvious.
    """
    for column, allowed in CHOICES.items():
        if column not in customer.columns:
            continue
        for value in customer[column]:
            if value not in allowed:
                raise ValueError(
                    f"{column} must be one of {', '.join(allowed)}, got {value!r}."
                )


# ==========================================
# 3. Predict churn probability for one customer
# ==========================================

def predict_customer(customer, model_data):
    """Return (churn_probability, prediction) for a one-row DataFrame."""
    validate_customer(customer)

    customer_processed = model_data["preprocessor"].transform(
        customer
    )

    churn_probability = model_data["model"].predict_proba(
        customer_processed
    )[:, 1][0]

    prediction = (
        churn_probability >= model_data["threshold"]
    )

    return churn_probability, bool(prediction)


# ==========================================
# 3b. Predict several customers at once
# ==========================================

def predict_many(customers, model_data):
    """Return one result dict per row of a many-row DataFrame.

    Every row is checked with the same rules as a single customer, so a bad
    row names its own problem instead of failing the whole batch with a
    traceback. Each result holds the probability, the yes/no decision at the
    saved threshold and the plain-language risk band.
    """
    if not isinstance(customers, pd.DataFrame):
        raise ValueError("predict_many expects a pandas DataFrame.")
    if len(customers) == 0:
        raise ValueError("predict_many needs at least one customer row.")

    # Every row is checked on its own first, so a bad row still names its own
    # problem. The checking is pure pandas and cheap; the transform and the
    # predict are the expensive steps, so they run once for the whole frame
    # instead of once per row.
    for position in range(len(customers)):
        try:
            validate_customer(customers.iloc[[position]])
        except ValueError as exc:
            raise ValueError(f"Row {position + 1}: {exc}") from None

    processed = model_data["preprocessor"].transform(customers)
    probabilities = model_data["model"].predict_proba(processed)[:, 1]
    threshold = model_data["threshold"]

    return [
        {
            "row": position + 1,
            "churn_probability": float(probability),
            "will_churn": bool(probability >= threshold),
            "risk": risk_level(float(probability)),
        }
        for position, probability in enumerate(probabilities)
    ]


def count_at_risk(results):
    """Return how many results are High risk and how many are predicted to churn."""
    if not results:
        return {"customers": 0, "high_risk": 0, "predicted_churn": 0}
    return {
        "customers": len(results),
        "high_risk": sum(1 for item in results if item["risk"] == "High"),
        "predicted_churn": sum(1 for item in results if item["will_churn"]),
    }


def expected_churners(results):
    """Return how many customers the batch is expected to lose.

    Each churn probability is the chance that one customer leaves, so adding
    the probabilities up gives the number of customers a batch of this shape
    would lose on average. It answers a different question from
    `count_at_risk`, which counts the ones already over the line: 100
    customers at 40% each are expected to lose 40, while none of them counts
    as predicted churn. An empty batch is 0.0, and the total is rounded to two
    decimals so the same batch always prints the same number.
    """
    total = sum(float(item.get("churn_probability") or 0.0)
                for item in results or [])
    return round(total, 2)


def top_risk_customers(results, limit=5):
    """Return the results most likely to churn, highest probability first.

    The retention call list is the first thing anyone asks for, so this keeps
    the ranking in one tested place. Ties keep their original row order, so the
    same batch always produces the same list. limit must be a whole number of
    at least 1.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a whole number of at least 1.")
    if not results:
        return []
    ranked = sorted(results, key=lambda item: item["churn_probability"],
                    reverse=True)
    return ranked[:limit]


def risk_band_counts(results):
    """Count the results in each risk band, always with all three keys.

    The counts always carry Low, Medium and High so a page can show three
    numbers without checking whether a band was empty.
    """
    counts = {"Low": 0, "Medium": 0, "High": 0}
    for item in results or []:
        band = item.get("risk")
        if band in counts:
            counts[band] += 1
    return counts


# ==========================================
# 4. Plain-language risk level
# ==========================================

LOW_RISK_BELOW = 0.30
HIGH_RISK_FROM = 0.60


def risk_level(churn_probability):
    """Return "Low", "Medium" or "High" for a churn probability.

    Bands: below 30% is Low, 30% up to 60% is Medium, 60% and above is High.
    These are display bands only; the churn prediction itself still uses the
    model's saved threshold.
    """
    if not 0 <= churn_probability <= 1:
        raise ValueError("Churn probability must be between 0 and 1.")
    if churn_probability < LOW_RISK_BELOW:
        return "Low"
    if churn_probability < HIGH_RISK_FROM:
        return "Medium"
    return "High"


# ==========================================
# Sample customer used by the script
# ==========================================

SAMPLE_CUSTOMER = pd.DataFrame([
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.0,
        "TotalCharges": 960.0
    }
])


# ==========================================
# Script entry point (same output as before)
# ==========================================

def main():
    model_data = load_model()
    threshold = model_data["threshold"]

    churn_probability, prediction = predict_customer(
        SAMPLE_CUSTOMER,
        model_data
    )

    print("\nCustomer Churn Prediction")
    print("-------------------------")

    print(
        f"Churn Probability: "
        f"{churn_probability:.2%}"
    )

    print(f"Risk Level: {risk_level(churn_probability)}")

    print(
        f"Classification Threshold: "
        f"{threshold:.2f}"
    )

    if prediction:
        print("Prediction: Customer is likely to churn.")
    else:
        print("Prediction: Customer is likely to stay.")


if __name__ == "__main__":
    main()
