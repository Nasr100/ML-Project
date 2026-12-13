import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from config import binary_mapping,binary_columns,numerical_features
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

categorical_features = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod"
]


df = pd.read_csv("data/cleaned.csv")

# Remove the customer ID because it doesn't help predict churn
X = df.drop(columns=["Churn", "customerID"])

# Target
y = df["Churn"]







X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#mapping binary to yes or no columns

for col in binary_columns[:-1]:
    df[col] = df[col].map(binary_mapping)

df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

df["Churn"] = df["Churn"].map(binary_mapping)




preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


###################################LOGISTIC REGRESSION#############################
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

threshold = 0.3

y_pred = (y_prob >= threshold).astype(int)
y_pred = pd.Series(y_pred, index=y_test.index).map({
    0: "no",
    1: "yes"
})
print("Logistical Regression")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))



###################################Decision Tree#############################
dt_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        random_state=42
    ))
])

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)


print("DECISION TREE")
print("Accuracy:", accuracy_score(y_test, dt_pred))

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))


##################################Rondom forest########################
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_pred = (rf_prob >= 0.3).astype(int)
rf_pred = pd.Series(rf_pred, index=y_test.index).map({
    0: "no",
    1: "yes"
})
print("RANDOM FOREST")
print("Accuracy:", accuracy_score(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))



#########################for better tuning###########################
# for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:
#     y_pred = (y_prob >= threshold).astype(int)

#     print(f"\nThreshold: {threshold}")
#     print(classification_report(
#         y_test,
#         pd.Series(y_pred, index=y_test.index).map({
#             0: "no",
#             1: "yes"
#         })
#     ))