import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numerical_features = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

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

binary_columns = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling"
]



df = pd.read_csv("data/cleaned.csv")
df["gender"] = df["gender"].map({
    "female": 0,
    "male": 1
})

for col in binary_columns:
    df[col] = df[col].map({
        "yes": 1,
        "no": 0
    })
X = df.drop(columns=["Churn", "customerID"])


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

kmeans_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("clustering", KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ))
])


print(df[numerical_features].dtypes)
print(df[numerical_features].head())


clusters = kmeans_model.fit_predict(X)

cluster_data = df.copy()
cluster_data["Cluster"] = clusters
cluster_data["Churn"] = cluster_data["Churn"].map({
    "no": 0,
    "yes": 1
})
cluster_report = cluster_data.groupby("Cluster").agg(
    Customers=("Cluster", "count"),
    Churn_Rate=("Churn", "mean")
)

cluster_report["Churn_Rate"] *= 100

print(cluster_report)

cluster_characteristics = cluster_data.groupby("Cluster").agg({
    "tenure": "mean",
    "MonthlyCharges": "mean",
    "TotalCharges": "mean",
    "Churn": "mean"
})

print(cluster_characteristics)
import matplotlib.pyplot as plt

cluster_means = cluster_data.groupby("Cluster").agg({
    "tenure": "mean",
    "MonthlyCharges": "mean",
    "TotalCharges": "mean",
    "Churn": "mean"
})

cluster_means["Churn"] *= 100

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Average tenure
cluster_means["tenure"].plot(
    kind="bar", ax=axes[0, 0], title="Average Tenure"
)

# Average monthly charges
cluster_means["MonthlyCharges"].plot(
    kind="bar", ax=axes[0, 1], title="Average Monthly Charges"
)

# Average total charges
cluster_means["TotalCharges"].plot(
    kind="bar", ax=axes[1, 0], title="Average Total Charges"
)

# Churn rate
cluster_means["Churn"].plot(
    kind="bar", ax=axes[1, 1], title="Churn Rate (%)"
)

for ax in axes.flat:
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Average Value")
    ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(f"figures/K-means/K-means.png", dpi=300)
plt.show()