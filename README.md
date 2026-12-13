# Telecom Customer Churn Analysis and Prediction

## Project overview

This project uses the Telco Customer Churn dataset to study customer churn and build machine-learning models that predict whether a customer is likely to leave a telecommunications company.

The project follows a practical data-science workflow:

1. Inspect the raw dataset.
2. Clean and standardize the data.
3. Validate the cleaned dataset.
4. Perform exploratory data analysis (EDA).
5. Train and evaluate supervised classification models.
6. Apply K-Means clustering to explore customer segments.

The project is implemented in Python using pandas, Matplotlib, and scikit-learn.

## Dataset

- **Dataset:** Telco Customer Churn
- **Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Rows:** 7,043 customers
- **Columns:** 21
- **Target:** `Churn` (`yes` or `no`)

The `customerID` column identifies customers. It is retained in the cleaned dataset but excluded from model features because it is an identifier rather than a useful customer-behavior feature.

## Project structure

```text
ML-Project-main/
├── data/
│   ├── RAW.csv
│   ├── cleaned.csv
│   ├── cleaning/
│   │   └── cleaning_report.csv
│   ├── inspection/
│   │   ├── inspection_before_summary.csv
│   │   ├── inspection_before_columns.csv
│   │   ├── inspection_after_summary.csv
│   │   └── inspection_after_columns.csv
│   ├── validation/
│   │   └── validation_report.csv
│   ├── EDA/
│   │   ├── target_distribution.csv
│   │   ├── categorical/
│   │   └── numerical/
│   └── model/
│       ├── model_results.csv
│       └── kmeans_k_selection.csv
├── figures/
│   ├── EDA plots
│   ├── model/
│   └── k-means/
├── cleaning.py
├── config.py
├── eda.py
├── inspection.py
├── kmeans.py
├── kmeans_k_selection.py
├── main.py
├── model.py
├── standardization.py
├── utility.py
├── validation.py
├── validators.py
├── EDA_COMMENTS.md
├── PROJECT_REPORT.md
└── README.md
```

## Requirements

Install the required Python packages:

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
```

The project was developed with Python. Run the commands from the project root directory so that the relative paths such as `data/RAW.csv` work correctly.

## How to run

### 1. Data preparation, validation, and EDA

```bash
python main.py
```

`main.py` loads `data/RAW.csv`, converts `TotalCharges` to a numeric column, generates inspection reports, calls the cleaning pipeline, validates the result, saves `data/cleaned.csv`, and creates EDA reports and figures.

### 2. Supervised machine learning

```bash
python model.py
```

This script trains and evaluates three classifiers:

- Logistic Regression
- Decision Tree
- Random Forest

It uses a stratified 80/20 split and a preprocessing pipeline (`StandardScaler` for numerical features, `OneHotEncoder` for categorical features). Hyperparameters and the decision threshold are selected with cross-validation on the training set only; the test set is used once for final evaluation. Results are saved to `data/model/` and `figures/model/`. It takes about a minute to run.

### 3. Customer segmentation

```bash
python kmeans.py
```

This script applies K-Means clustering with four clusters. It excludes both `customerID` and `Churn` from the clustering inputs. To see how the number of clusters was chosen, run `python kmeans_k_selection.py`. After assigning clusters, it examines the churn rate and average numerical characteristics of each cluster. Churn is used only to describe the resulting clusters, not to create them.

## Data cleaning and validation

The cleaning pipeline is implemented in `cleaning.py`, with configuration in `config.py`.

The pipeline supports:

- Removing selected columns.
- Dropping rows with missing values in configured columns.
- Filling missing values using a configured callable strategy.
- Replacing inconsistent category values using mappings.
- Normalizing text by trimming whitespace, converting to lowercase, and collapsing repeated spaces.
- Converting configured columns to datetime.
- Removing exact and subset-based duplicate rows.
- Producing a cleaning summary.

### `TotalCharges` handling

The raw `TotalCharges` column contained 11 whitespace-only values. These were converted to missing values and then filled with `0`. In this dataset, those records correspond to customers with a tenure of zero months, so zero accumulated charges is a domain-based assumption for these records.

### Cleaning results

| Measure | Result |
|---|---:|
| Rows before cleaning | 7,043 |
| Rows after cleaning | 7,043 |
| Rows dropped | 0 |
| Duplicate rows removed | 0 |
| Missing values filled | 11 |
| Missing values after cleaning | 0 |

The validation report contains 27 checks, and all checks passed in the supplied project outputs.

## Exploratory data analysis

EDA is implemented in `eda.py`. It includes:

- Target distribution counts and percentages.
- Categorical feature comparisons against churn using row-wise percentages.
- Numerical feature summaries grouped by churn.
- Boxplots for numerical features by churn.
- Saved CSV reports and Matplotlib figures.

### Target distribution

| Churn status | Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The target is imbalanced: approximately 26.54% of customers churned and 73.46% did not. Therefore, accuracy should not be used as the only measure of model performance.

The EDA findings are descriptive associations. They do not establish that a feature causes a customer to churn. More detailed observations are recorded in [`EDA_COMMENTS.md`](EDA_COMMENTS.md).

## Supervised learning

### Features and preprocessing

- **Target:** `Churn` (`yes` = positive class, encoded as 1)
- **Excluded identifier:** `customerID`
- **Numerical features:** `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
- **Categorical features:** `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaymentMethod`

The data is split 80/20 with `train_test_split` (`random_state=42`, `stratify=y`). Preprocessing and classifier are combined in one scikit-learn `Pipeline`, so scaling and encoding are fitted on training data only.

### Evaluation procedure

1. **Tuning:** hyperparameters are tuned with 5-fold stratified cross-validation on the **training set only**, scoring ROC-AUC.
2. **Threshold:** the decision threshold is chosen from out-of-fold predictions on the **training set** (the value that maximizes churn-class F1). The test set is not used to choose it.
3. **Final evaluation:** the test set is used once, at the end, at both the default 0.5 threshold and the chosen threshold.

Selected hyperparameters: Logistic Regression `C=10`; Decision Tree `max_depth=5`, `min_samples_leaf=60`; Random Forest `n_estimators=300`, `max_depth=8`, `min_samples_leaf=10`.

### Results (test set, 1,409 customers, 374 churners)

**Threshold-independent metrics**

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.846 | 0.841 | 0.628 |
| Decision Tree (pruned) | 0.832 | 0.829 | 0.620 |
| Random Forest | 0.848 | 0.843 | 0.654 |

**Default threshold (0.5)**

| Model | Accuracy | Churn precision | Churn recall | Churn F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.5% | 0.66 | 0.56 | 0.60 |
| Decision Tree | 79.6% | 0.64 | 0.52 | 0.58 |
| Random Forest | 80.6% | 0.68 | 0.51 | 0.58 |

**Threshold chosen on training data (about 0.31-0.34)**

| Model | Threshold | Accuracy | Churn precision | Churn recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.31 | 75.1% | 0.52 | 0.74 | 0.61 |
| Decision Tree | 0.34 | 75.5% | 0.53 | 0.74 | 0.62 |
| Random Forest | 0.31 | 76.4% | 0.54 | 0.77 | **0.63** |

**Interpretation.** The three models perform very similarly. Random Forest is marginally ahead on PR-AUC and on F1 at the chosen threshold, and Logistic Regression is marginally ahead of the Decision Tree, but the differences are small and the test set contains only 374 churners, so the project does not claim that any one model is significantly better. Logistic Regression is the simplest and easiest to explain; Random Forest is slightly stronger on the ranking metrics. Tuning mattered more than model choice: the Decision Tree is competitive once its depth is limited.

**Threshold trade-off.** Lowering the threshold from 0.5 to about 0.31 raises churn recall from roughly 0.51-0.56 to 0.74-0.77, but lowers precision to about 0.52-0.54 and accuracy to about 75-76%. In other words, the model catches more churners but roughly half of the customers it flags would have stayed. The right threshold depends on the relative cost of missing a churner versus contacting a loyal customer, which the dataset does not specify.

#### Confusion matrices at the chosen threshold

Rows are actual classes and columns are predicted classes, in the order `no`, `yes`.

Logistic Regression (threshold 0.31):

|  | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | 781 | 254 |
| Actual yes | 97 | 277 |

Random Forest (threshold 0.31):

|  | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | 787 | 248 |
| Actual yes | 85 | 289 |

### Which features matter

Random Forest importances are highest for `tenure`, month-to-month contract, `TotalCharges`, and the absence of tech support and online security, which agrees with the EDA. Logistic Regression coefficients (fiber-optic internet increases churn odds; longer tenure, DSL and longer contracts decrease them) are consistent, but they should be read cautiously: `tenure`, `MonthlyCharges` and `TotalCharges` are correlated, and the "no internet service" level is repeated across six columns, so individual coefficients are not clean causal effects. Plots are saved in `figures/model/`.

**Reproducibility note:** results were produced with scikit-learn 1.9.1 and `random_state=42`. Other library versions may give slightly different numbers. Running `python model.py` also writes `data/model/model_results.csv` and the figures in `figures/model/`.

## Unsupervised learning: K-Means

K-Means is used to group customers according to similarities in their available features.

- `customerID` is excluded because it is an identifier.
- `Churn` is excluded from the clustering inputs to avoid using the target to form the groups.
- Numerical features are scaled.
- Categorical features are one-hot encoded.
- The current experiment uses `n_clusters=4`, `random_state=42`, and `n_init=10`.

### Choosing the number of clusters

`kmeans_k_selection.py` evaluates k = 2 to 8 using inertia (elbow method) and the silhouette score, with the same preprocessing as `kmeans.py`.

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 88,608 | 0.199 |
| 3 | 74,888 | 0.203 |
| **4** | 66,644 | **0.223** |
| 5 | 62,357 | 0.209 |
| 6 | 59,551 | 0.190 |
| 7 | 57,046 | 0.168 |
| 8 | 55,104 | 0.159 |

The silhouette score is highest at k=4, which is why four clusters are used. The inertia curve shows no sharp elbow. A silhouette of about 0.22 indicates that the clusters overlap considerably, so they should be read as rough customer profiles rather than sharply separated groups. The plot is saved as `figures/k-means/k_selection.png`.

After clustering, churn is compared across clusters to help interpret the segments. This post-clustering comparison does not mean churn was used to train K-Means.

### Reported cluster summary

| Cluster | Customers | Average tenure (months) | Average monthly charges | Average total charges | Churn rate |
|---|---:|---:|---:|---:|---:|
| 0 | 682 | 31.74 | 42.03 | 1,496.03 | 24.93% |
| 1 | 2,737 | 14.91 | 73.77 | 1,110.31 | 45.93% |
| 2 | 1,526 | 30.55 | 21.08 | 662.60 | 7.40% |
| 3 | 2,098 | 56.69 | 92.17 | 5,236.33 | 15.68% |

Cluster 1 has the highest observed churn rate and the shortest average tenure. Cluster 2 has the lowest observed churn rate and the lowest average monthly charges. Cluster 3 has the longest average tenure and highest average charges. These are descriptive profiles, not evidence that the listed characteristics cause churn. Cluster numbers are arbitrary labels and do not represent a ranking.

## Limitations and possible future improvements

- Results come from one stratified train-test split; the test set has only 374 churners, so small differences between models are not statistically meaningful. Repeated cross-validation or confidence intervals would quantify this.
- The threshold was chosen to maximize F1, not from a business cost model. A cost-based threshold (cost of a missed churner versus cost of a retention offer) would be more appropriate in practice.
- Only a small hyperparameter grid was searched; other models (e.g. gradient boosting) and class weighting were not compared.
- Tenure, monthly charges and total charges are correlated, and "no internet service" is repeated across several columns, which limits how far individual coefficients can be interpreted.
- K-Means clusters overlap (silhouette about 0.22), and the number of clusters was chosen with only two criteria.
- EDA patterns, feature importances and cluster differences are associations, not causal conclusions.

## Main files

| File | Purpose |
|---|---|
| `main.py` | Runs loading, inspection, cleaning, validation, and EDA |
| `config.py` | Stores cleaning, validation, and EDA configuration |
| `cleaning.py` | Implements the data cleaning pipeline |
| `inspection.py` | Generates dataset inspection reports |
| `standardization.py` | Implements category mapping, text normalization, and date conversion |
| `validators.py` | Contains reusable validation functions |
| `validation.py` | Applies validation rules and creates a report |
| `eda.py` | Creates EDA summaries and plots |
| `model.py` | Tunes, trains and evaluates classification models (cross-validation, threshold selection, AUC, feature importance) |
| `kmeans.py` | Performs customer clustering and cluster analysis |
| `kmeans_k_selection.py` | Compares k = 2 to 8 with inertia and silhouette score |
| `EDA_COMMENTS.md` | Records written EDA observations |
| `PROJECT_REPORT.md` | Full written report |
