"""
Choose the number of clusters for K-Means using the elbow method (inertia)
and silhouette score. Uses the same preprocessing as kmeans.py.
Run from the project root:  python kmeans_k_selection.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score

numerical_features = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                      "PaperlessBilling", "tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                        "Contract", "PaymentMethod"]

df = pd.read_csv("data/cleaned.csv")
df["gender"] = df["gender"].map({"female": 0, "male": 1})
for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
    df[col] = df[col].map({"yes": 1, "no": 0})
df["churn"] = (df["Churn"] == "yes").astype(int)
X = df.drop(columns=["Churn", "churn", "customerID"])   # churn is NOT used for clustering

prep = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])
Xt = prep.fit_transform(X)

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xt)
    sil = silhouette_score(Xt, km.labels_, sample_size=5000, random_state=42)
    churn = df.groupby(km.labels_)["churn"].mean()
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil,
                 "min_cluster_size": int(pd.Series(km.labels_).value_counts().min()),
                 "churn_rate_spread": churn.max() - churn.min()})
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

Path("data/model").mkdir(parents=True, exist_ok=True)
Path("figures/k-means").mkdir(parents=True, exist_ok=True)
res.to_csv("data/model/kmeans_k_selection.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(res.k, res.inertia, "o-"); ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
ax[1].plot(res.k, res.silhouette, "o-", color="tab:orange")
ax[1].set(title="Silhouette score (higher = better separated)", xlabel="k", ylabel="Silhouette")
for a in ax: a.set_xticks(res.k)
plt.tight_layout()
plt.savefig("figures/k-means/k_selection.png", dpi=200)