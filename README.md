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
│   └── EDA/
│       ├── target_distribution.csv
│       ├── categorical/
│       └── numerical/
├── figures/
│   ├── EDA plots
│   └── k-means/
├── cleaning.py
├── config.py
├── eda.py
├── inspection.py
├── kmeans.py
├── main.py
├── model.py
├── standardization.py
├── utility.py
├── validation.py
├── validators.py
├── EDA_COMMENTS.md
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

It uses an 80/20 train-test split with stratification and a preprocessing pipeline. Numerical features are scaled with `StandardScaler`; categorical features are encoded with `OneHotEncoder`.

### 3. Customer segmentation

```bash
python kmeans.py
```

This script applies K-Means clustering with four clusters. It excludes both `customerID` and `Churn` from the clustering inputs. After assigning clusters, it examines the churn rate and average numerical characteristics of each cluster. Churn is used only to describe the resulting clusters, not to create them.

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

- **Target:** `Churn`
- **Excluded identifier:** `customerID`
- **Numerical features:** `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
- **Categorical features:** `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaymentMethod`

The data is split using `train_test_split` with `test_size=0.2`, `random_state=42`, and `stratify=y`. The preprocessing and classifier are combined in scikit-learn pipelines.

### Latest reported model comparison

The following results are from the latest evaluation shared for this project, using the same stratified test split and a 0.5 classification threshold:

| Model | Accuracy | Churn precision | Churn recall | Churn F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 74.95% | 0.52 | 0.75 | **0.62** |
| Decision Tree | 72.18% | 0.48 | 0.51 | 0.49 |
| Random Forest | **75.09%** | 0.52 | 0.74 | 0.61 |

For this project, the positive class is `yes` (customers who churn).

Logistic Regression is a reasonable choice when the priority is identifying customers who may churn: it has the highest churn recall and churn F1-score among these three reported runs. Random Forest has a marginally higher overall accuracy, but its churn recall and F1-score are slightly lower. The difference in accuracy is very small.

#### Logistic Regression confusion matrix

Rows represent actual classes and columns represent predicted classes, in the order `no`, `yes`:

|  | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | 774 | 261 |
| Actual yes | 92 | 282 |

The model correctly identified 282 churn cases and missed 92 churn cases. It also flagged 261 customers as likely to churn who were actually in the `no` class.

**Reproducibility note:** In the supplied `model.py` file, the Logistic Regression and Random Forest probability thresholds are currently set to `0.3`, while the results documented above are from the latest run at `0.5`. To reproduce the comparison table exactly, set both thresholds in `model.py` to `0.5` before running it. The Decision Tree uses its default prediction threshold.

## Unsupervised learning: K-Means

K-Means is used to group customers according to similarities in their available features.

- `customerID` is excluded because it is an identifier.
- `Churn` is excluded from the clustering inputs to avoid using the target to form the groups.
- Numerical features are scaled.
- Categorical features are one-hot encoded.
- The current experiment uses `n_clusters=4`, `random_state=42`, and `n_init=10`.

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

- Evaluate models with cross-validation in addition to a single train-test split.
- Tune model hyperparameters using training data and keep the test set for final evaluation.
- Examine precision-recall trade-offs and choose a classification threshold based on the project's business objective.
- Investigate feature importance or model interpretation methods.
- Evaluate clustering choices (including the number of clusters) more systematically.
- Treat EDA patterns and cluster differences as associations, not causal conclusions.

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
| `model.py` | Trains and evaluates classification models |
| `kmeans.py` | Performs customer clustering and cluster analysis |
| `EDA_COMMENTS.md` | Records written EDA observations |
