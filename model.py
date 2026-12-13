"""
Churn prediction: Logistic Regression vs Decision Tree vs Random Forest.

Method (in order):
1. Stratified 80/20 split. The test set is only used ONCE, at the very end.
2. Hyperparameters (tree depth, forest settings) are tuned with 5-fold CV on the
   TRAINING data only, scoring ROC-AUC.
3. The decision threshold is chosen from out-of-fold predictions on the TRAINING
   data (maximising F1 for the churn class), not from the test set.
4. Final evaluation on the untouched test set at both 0.5 and the chosen threshold.

Run from the project root:  python model.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve,
    precision_recall_curve,
)

RANDOM_STATE = 42

categorical_features = [
    "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
numerical_features = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# ------------------------------------------------------------------ data
df = pd.read_csv("data/cleaned.csv")
X = df.drop(columns=["Churn", "customerID"])  # customerID is an identifier, not a feature
y = (df["Churn"] == "yes").astype(int)         # 1 = churn (positive class)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE) #for settings tuning

# ------------------------------------------------------------------ models
# Each entry: (pipeline, param grid for tuning on the training set)
candidates = {
    "Logistic Regression": (
        Pipeline([("prep", preprocessor),
                  ("clf", LogisticRegression(max_iter=1000))]),
        {"clf__C": [0.01, 0.1, 1, 10]},
    ),
    # An unpruned tree memorises the training data, so depth/leaf size are tuned.
    "Decision Tree": (
        Pipeline([("prep", preprocessor),
                  ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
        {"clf__max_depth": [3, 4, 5, 7, 10],
         "clf__min_samples_leaf": [10, 30, 60]},
    ),
    "Random Forest": (
        Pipeline([("prep", preprocessor),
                  ("clf", RandomForestClassifier(n_estimators=300,
                                                 random_state=RANDOM_STATE,
                                                 n_jobs=-1))]),
        {"clf__max_depth": [5, 8, 12, None],
         "clf__min_samples_leaf": [1, 5, 10]},
    ),
}


def best_f1_threshold(y_true, prob):
    """Threshold that maximises churn-class F1 (used on TRAINING out-of-fold probs)."""
    thresholds = np.arange(0.10, 0.91, 0.01)
    scores = [f1_score(y_true, (prob >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def metrics_row(y_true, prob, t):
    pred = (prob >= t).astype(int)
    return {
        "threshold": round(t, 2),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


results, fitted, test_probs = [], {}, {}
thresholds, cv_scores = {}, {}

for name, (pipe, grid) in candidates.items():
    # tune on training data only
    search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    fitted[name] = best
    cv_scores[name] = search.best_score_

    # choose threshold from TRAIN probabilities
    oof_prob = cross_val_predict(best, X_train, y_train, cv=cv,
                                 method="predict_proba")[:, 1]
    t_star = best_f1_threshold(y_train, oof_prob)
    thresholds[name] = t_star

    # single, final look at the test set
    prob = best.predict_proba(X_test)[:, 1]
    test_probs[name] = prob

    print("=" * 70)
    print(name)
    print("Best params (CV on train):", search.best_params_)
    print(f"CV ROC-AUC (train, 5-fold): {search.best_score_:.3f}")
    print(f"Threshold chosen on train out-of-fold predictions: {t_star:.2f}")
    print(f"TEST ROC-AUC: {roc_auc_score(y_test, prob):.3f}   "
          f"TEST PR-AUC: {average_precision_score(y_test, prob):.3f}")

    for label, t in [("0.50", 0.5), (f"{t_star:.2f} (chosen)", t_star)]:
        row = metrics_row(y_test, prob, t)
        print(f"\n  Threshold {label}:")
        print(f"    accuracy {row['accuracy']:.3f} | precision {row['precision']:.2f} | "
              f"recall {row['recall']:.2f} | F1 {row['f1']:.2f}")
        print("    confusion matrix [[TN FP] [FN TP]]:",
              confusion_matrix(y_test, (prob >= t).astype(int)).tolist())
        results.append({"model": name, "cv_auc": search.best_score_,
                        "test_auc": roc_auc_score(y_test, prob),
                        "test_pr_auc": average_precision_score(y_test, prob),
                        **row, "label": label})

summary = pd.DataFrame(results)
print("\n" + "=" * 70)
print("SUMMARY")
print(summary.round(3).to_string(index=False))

Path("data/model").mkdir(parents=True, exist_ok=True)
Path("figures/model").mkdir(parents=True, exist_ok=True)
summary.to_csv("data/model/model_results.csv", index=False)


# ------------------------------------------------------------------ save model
# The model to deploy is chosen by cross-validated AUC on the TRAINING data,
# so the test set still plays no role in selection.
chosen = max(cv_scores, key=cv_scores.get)
Path("models").mkdir(exist_ok=True)
joblib.dump(
    {"pipeline": fitted[chosen], "threshold": thresholds[chosen], "name": chosen,
     "features": categorical_features + numerical_features},
    "models/churn_model.joblib",
)
print(f"\nSaved '{chosen}' (threshold {thresholds[chosen]:.2f}) to models/churn_model.joblib")

# ------------------------------------------------------------------ figures
# ROC and precision-recall curves (threshold-independent comparison)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name, prob in test_probs.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, prob):.2f})")
    p, r, _ = precision_recall_curve(y_test, prob)
    ax[1].plot(r, p, label=f"{name} (AP {average_precision_score(y_test, prob):.2f})")
ax[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
ax[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
ax[1].axhline(y_test.mean(), color="k", ls="--", alpha=0.4)
ax[1].set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
plt.savefig("figures/model/roc_pr_curves.png", dpi=200)
plt.close()

# Logistic Regression coefficients: which features push churn up or down
lr = fitted["Logistic Regression"]
names = lr.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
top = pd.concat([coefs.head(10), coefs.tail(10)])
top.index = [n.replace("num__", "").replace("cat__", "") for n in top.index]
plt.figure(figsize=(8, 7))
top.plot(kind="barh", color=["tab:green" if v < 0 else "tab:red" for v in top])
plt.title("Logistic Regression: strongest coefficients\n(red = raises churn odds, green = lowers)")
plt.tight_layout()
plt.savefig("figures/model/lr_coefficients.png", dpi=200)
plt.close()
print("\nLR coefficients (top 5 up / down):")
print(coefs.tail(5).round(2).to_string())
print(coefs.head(5).round(2).to_string())

# Random Forest feature importance
rf = fitted["Random Forest"]
imp = pd.Series(rf.named_steps["clf"].feature_importances_,
                index=rf.named_steps["prep"].get_feature_names_out()).sort_values()
imp.index = [n.replace("num__", "").replace("cat__", "") for n in imp.index]
plt.figure(figsize=(8, 7))
imp.tail(15).plot(kind="barh")
plt.title("Random Forest: top 15 feature importances")
plt.tight_layout()
plt.savefig("figures/model/rf_importance.png", dpi=200)
plt.close()
print("\nRF top 5 importances:")
print(imp.tail(5).round(3).to_string())