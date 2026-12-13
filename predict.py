"""
Score customers with the trained churn model.

Usage (run `python model.py` first to create models/churn_model.joblib):
    python predict.py                      # demo with two example customers
    python predict.py new_customers.csv    # score every row of a CSV file

The CSV must have the same columns as data/cleaned.csv (customerID and Churn
are optional), with the same formatting (e.g. lowercase text values).
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

bundle = joblib.load("models/churn_model.joblib")
pipeline, threshold, features = bundle["pipeline"], bundle["threshold"], bundle["features"]

if len(sys.argv) > 1:
    customers = pd.read_csv(sys.argv[1])
else:
    # Demo: one high-risk and one low-risk profile (values copied from the dataset's format)
    customers = pd.DataFrame([
        {"customerID": "demo-high-risk", "gender": "male", "SeniorCitizen": 0, "Partner": "no",
         "Dependents": "no", "tenure": 2, "PhoneService": "yes", "MultipleLines": "no",
         "InternetService": "fiber optic", "OnlineSecurity": "no", "OnlineBackup": "no",
         "DeviceProtection": "no", "TechSupport": "no", "StreamingTV": "no",
         "StreamingMovies": "no", "Contract": "month-to-month", "PaperlessBilling": "yes",
         "PaymentMethod": "electronic check", "MonthlyCharges": 75.0, "TotalCharges": 150.0},
        {"customerID": "demo-low-risk", "gender": "female", "SeniorCitizen": 0, "Partner": "yes",
         "Dependents": "yes", "tenure": 60, "PhoneService": "yes", "MultipleLines": "yes",
         "InternetService": "dsl", "OnlineSecurity": "yes", "OnlineBackup": "yes",
         "DeviceProtection": "yes", "TechSupport": "yes", "StreamingTV": "no",
         "StreamingMovies": "no", "Contract": "two year", "PaperlessBilling": "no",
         "PaymentMethod": "bank transfer (automatic)", "MonthlyCharges": 65.0, "TotalCharges": 3900.0},
    ])

missing = [c for c in features if c not in customers.columns]
if missing:
    sys.exit(f"Missing columns: {missing}")

prob = pipeline.predict_proba(customers[features])[:, 1]
leaving = prob >= threshold
out = pd.DataFrame({
    "customerID": customers.get("customerID", range(len(customers))),
    "churn_probability": prob.round(3),
    "churn": ["yes" if x else "no" for x in leaving],   # yes = predicted to leave
})

print(f"Model: {bundle['name']} | threshold: {threshold:.2f}\n")
print(out.to_string(index=False))

n_leave, n_stay = int(leaving.sum()), int((~leaving).sum())
print(f"\nTotal customers : {len(out)}")
print(f"Predicted to leave (churn = yes): {n_leave}  ({n_leave / len(out):.1%})")
print(f"Predicted to stay  (churn = no) : {n_stay}  ({n_stay / len(out):.1%})")

# Save the full results so they can be opened in Excel
Path("data/model").mkdir(parents=True, exist_ok=True)
out.to_csv("data/model/predictions.csv", index=False)
print("\nFull results saved to data/model/predictions.csv")