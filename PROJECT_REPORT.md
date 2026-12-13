# Telecom Customer Churn: Data Preparation, Analysis, and Machine Learning

## 1. Introduction

Customer churn occurs when a customer stops using a company's services. Understanding churn is important for telecommunications companies because retaining existing customers can be an important business objective.

This project applies a data-science workflow to the Telco Customer Churn dataset. It covers data inspection, cleaning, validation, exploratory data analysis, supervised classification, and unsupervised customer segmentation.

## 2. Project objectives

The objectives are to:

1. Inspect and understand the raw customer dataset.
2. Clean inconsistent and missing data.
3. Validate the cleaned data against selected rules.
4. Explore relationships between customer characteristics and churn.
5. Train and compare machine-learning classifiers for churn prediction.
6. Explore customer segments using K-Means clustering.

## 3. Dataset description

The project uses the Telco Customer Churn dataset published on Kaggle:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

The dataset contains 7,043 customer records and 21 columns. The target variable is `Churn`, with two classes: `yes` and `no`.

The `customerID` column is an identifier. It is retained for record identification but excluded from supervised model features and K-Means inputs.

## 4. Data inspection and preparation

The project begins by inspecting the dataset's dimensions, columns, data types, summary statistics, duplicate records, and missing values. Before-cleaning and after-cleaning inspection reports are saved under `data/inspection/`.

### 4.1 Missing-value handling

The raw dataset's `TotalCharges` column contained 11 whitespace-only entries. These entries were stripped and converted to missing values before numeric conversion. The 11 affected records had a tenure of zero months. The project fills these values with zero, based on the interpretation that customers with zero months of tenure have not accumulated total charges.

This is a domain-based assumption and should be documented as such.

### 4.2 Cleaning operations

The cleaning module supports configurable operations:

- Dropping selected columns.
- Removing rows with missing values in selected columns.
- Filling missing values using per-column callable strategies.
- Standardizing category values through mappings.
- Normalizing text values.
- Converting date columns.
- Removing exact duplicates and duplicates based on selected columns.

The current configuration normalizes the text values in the categorical columns and `Churn`. The cleaning report records the operations and row counts.

### 4.3 Cleaning results

| Measure | Before / result |
|---|---:|
| Initial rows | 7,043 |
| Final rows | 7,043 |
| Rows dropped | 0 |
| Duplicate rows removed | 0 |
| Missing values filled | 11 |
| Missing values after cleaning | 0 |

The resulting cleaned dataset contains 7,043 rows and 21 columns.

## 5. Data validation

After cleaning, the project applies validation functions to check data quality. The rules cover:

- Customer ID presence, non-empty values, and uniqueness.
- Valid gender categories.
- Integer and binary constraints for `SeniorCitizen`.
- Valid tenure range (0–72 months).
- Numeric and non-negative charge values.
- Allowed values for churn, contract, internet service, payment method, and service-related categories.

The supplied validation output contains 27 checks. All 27 checks passed, with zero invalid values reported for each check.

The validation implementation separates reusable validators (`validators.py`) from the function that applies configured rules and creates the report (`validation.py`).

## 6. Exploratory data analysis

EDA is implemented with pandas and Matplotlib. The analysis includes target distribution, categorical comparisons, numerical descriptive statistics, and boxplots.

### 6.1 Target distribution

| Churn status | Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The classes are imbalanced, with the `no` class representing approximately three quarters of the observations. This makes it important to inspect class-specific precision, recall, and F1-score rather than relying only on accuracy.

### 6.2 Categorical features

Categorical features are compared with churn using row-normalized cross-tabulations. These percentages show the churn distribution within each category. The analysis notes patterns involving contract type, payment method, internet service, optional services, partner status, and paperless billing.

The EDA notes report higher churn among customers using electronic checks and month-to-month contracts, and among customers without certain optional services such as online security and tech support. These findings describe associations in this dataset; they do not establish causal relationships.

### 6.3 Numerical features

Numerical features are summarized by churn class and visualized with boxplots. The analyzed features include tenure, monthly charges, and total charges.

The EDA notes indicate that customers who churn tend to have higher median monthly charges than customers who stay. Tenure is the strongest numerical signal: the median tenure is 10 months for customers who churn versus 38 months for those who stay. The plots and CSV summaries are saved in the `figures/` and `data/EDA/` directories.

## 7. Supervised machine learning

### 7.1 Task and preprocessing

The supervised-learning task is binary classification: predict whether a customer churns.

- Target variable: `Churn`.
- Excluded column: `customerID`.
- Numerical inputs: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`.
- Categorical inputs: gender, customer relationship indicators, phone and internet service attributes, contract, and payment method.

The data is split into 80% training and 20% testing data. Stratification is used to preserve the target class proportions. The split uses `random_state=42`.

A scikit-learn `ColumnTransformer` applies `StandardScaler` to numerical features and `OneHotEncoder(handle_unknown="ignore")` to categorical features. Each classifier is placed in a pipeline with this preprocessing step.

### 7.2 Models evaluated

Three classification algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

### 7.3 Evaluation procedure

To avoid using the test set for model selection, the evaluation follows this order:

1. Hyperparameters are tuned with 5-fold stratified cross-validation on the training set only, scoring ROC-AUC. The selected settings are Logistic Regression `C=10`; Decision Tree `max_depth=5`, `min_samples_leaf=60`; Random Forest `n_estimators=300`, `max_depth=8`, `min_samples_leaf=10`.
2. The classification threshold is chosen from out-of-fold predictions on the training set, as the value that maximizes churn-class F1.
3. The test set (1,409 customers, 374 of whom churned) is used once, at the end, at both the default 0.5 threshold and the chosen threshold.

The decision tree's depth is limited because an unrestricted tree memorizes the training data and generalizes poorly.

### 7.4 Evaluation results

**Threshold-independent metrics**

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.846 | 0.841 | 0.628 |
| Decision Tree | 0.832 | 0.829 | 0.620 |
| Random Forest | 0.848 | 0.843 | 0.654 |

**Default threshold (0.5)**

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.5% | 0.66 | 0.56 | 0.60 |
| Decision Tree | 79.6% | 0.64 | 0.52 | 0.58 |
| Random Forest | 80.6% | 0.68 | 0.51 | 0.58 |

**Threshold chosen on training data**

| Model | Threshold | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.31 | 75.1% | 0.52 | 0.74 | 0.61 |
| Decision Tree | 0.34 | 75.5% | 0.53 | 0.74 | 0.62 |
| Random Forest | 0.31 | 76.4% | 0.54 | 0.77 | **0.63** |

The `yes` class is the positive (churn) class. Accuracy is highest at the 0.5 threshold, but at that threshold the models identify only about half of the churners (recall 0.51-0.56). Lowering the threshold trades accuracy and precision for recall.

The three models perform similarly. Random Forest is slightly ahead on PR-AUC and on F1 at the chosen threshold, but the differences are small relative to the uncertainty of a test set with 374 churners, so no model is claimed to be significantly better. Tuning mattered more than the choice of algorithm: the pruned Decision Tree reaches a test ROC-AUC of 0.83.

### 7.5 Confusion matrices at the chosen threshold

Logistic Regression (threshold 0.31):

| Actual class | Predicted no | Predicted yes |
|---|---:|---:|
| No | 781 | 254 |
| Yes | 97 | 277 |

Random Forest (threshold 0.31):

| Actual class | Predicted no | Predicted yes |
|---|---:|---:|
| No | 787 | 248 |
| Yes | 85 | 289 |

Logistic Regression catches 277 of 374 churners and misses 97, while flagging 254 customers who would have stayed. Random Forest catches 289 and misses 85, with 248 false alarms. Both show the same trade-off, and the preferred threshold should depend on the relative cost of missing a churner versus contacting a customer who would have stayed.

### 7.6 Feature importance

Random Forest importances are highest for `tenure`, month-to-month contract, `TotalCharges`, and the absence of tech support and online security, which is consistent with the EDA. Logistic Regression coefficients agree in direction: fiber-optic internet raises churn odds, while longer tenure, DSL and longer contracts lower them. These coefficients should be interpreted with care, since `tenure`, `MonthlyCharges` and `TotalCharges` are correlated and the "no internet service" level is repeated across six columns. The plots are saved in `figures/model/`.

**Reproducibility note:** results were produced with scikit-learn 1.9.1 and `random_state=42`; other versions may give slightly different values. Running `python model.py` regenerates the results table in `data/model/model_results.csv` and the figures.

## 8. Unsupervised learning: customer segmentation

K-Means clustering is used to explore whether customers can be grouped according to similarities in their characteristics.

The clustering input excludes `customerID` and `Churn`. Numerical features are standardized, and categorical features are one-hot encoded. The current experiment uses four clusters, `random_state=42`, and `n_init=10`.

After the clusters are assigned, the project compares churn rates and average customer characteristics across clusters. Churn is used only for this post-clustering interpretation; it is not included in the clustering inputs.

### 8.1 Cluster characteristics

| Cluster | Customers | Average tenure (months) | Average monthly charges | Average total charges | Churn rate |
|---|---:|---:|---:|---:|---:|
| 0 | 682 | 31.74 | 42.03 | 1,496.03 | 24.93% |
| 1 | 2,737 | 14.91 | 73.77 | 1,110.31 | 45.93% |
| 2 | 1,526 | 30.55 | 21.08 | 662.60 | 7.40% |
| 3 | 2,098 | 56.69 | 92.17 | 5,236.33 | 15.68% |

Cluster 1 has the highest churn rate (45.93%) and the lowest average tenure (approximately 14.91 months). Cluster 2 has the lowest churn rate (7.40%) and the lowest average monthly charges (approximately 21.08). Cluster 3 has the longest average tenure and the highest average monthly and total charges.

These profiles help describe the groups, but they do not show that any characteristic causes churn. K-Means cluster numbers are arbitrary labels.

### 8.2 Choosing the number of clusters

The number of clusters was compared for k = 2 to 8 using inertia and the silhouette score (`kmeans_k_selection.py`).

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 88,608 | 0.199 |
| 3 | 74,888 | 0.203 |
| **4** | 66,644 | **0.223** |
| 5 | 62,357 | 0.209 |
| 6 | 59,551 | 0.190 |
| 7 | 57,046 | 0.168 |
| 8 | 55,104 | 0.159 |

The silhouette score is highest at k=4, so four clusters are used. The inertia curve has no pronounced elbow. Because the silhouette score is only about 0.22, the clusters overlap considerably and are best understood as approximate customer profiles rather than well-separated groups. The plot is in `figures/k-means/k_selection.png`.

## 9. Discussion

The supervised and unsupervised parts of the project answer different questions.

- **Classification** learns from the known churn labels and predicts churn for customers in the test data.
- **Clustering** groups customers without using the churn label. Churn rates are then examined to help describe the resulting groups.

The three classifiers reach similar performance (test ROC-AUC 0.83-0.84). Random Forest is marginally strongest on PR-AUC and on F1 at the chosen threshold, while Logistic Regression is nearly as good and much easier to interpret. With only 374 churners in the test set, the data does not support a claim that one of these models is clearly better. The more important practical choice is the threshold: at the default 0.5 the models miss about half of churners, whereas at about 0.31 they catch roughly three quarters at the cost of more false alarms.

The model and EDA results agree: tenure, contract type, internet service type and support/security add-ons are the most informative variables. The clustering experiment identifies a segment of short-tenure, mid-to-high-charge customers with a comparatively high observed churn rate (about 46%). This may help guide further investigation, but the cluster analysis is exploratory and should not be interpreted as a causal explanation.

## 10. Limitations and future work

- Results come from one train-test split with 374 churners in the test set; repeated cross-validation or bootstrap confidence intervals would show how much of the model differences is noise.
- The threshold maximizes F1 rather than a business cost. A cost-based threshold would require estimates of the cost of a lost customer and the cost of a retention offer.
- Only small hyperparameter grids were searched, and other approaches (gradient boosting, class weighting, feature selection) were not compared.
- Correlated features (`tenure`, `TotalCharges`, `MonthlyCharges`) and repeated "no internet service" levels limit the interpretation of individual coefficients.
- K-Means clusters overlap (silhouette about 0.22), and k was chosen using two criteria only.
- The dataset is a single snapshot from one company, so the reported metrics should be interpreted as results from this experiment, not as a guarantee of performance on future customers.

## 11. Conclusion

This project demonstrates a complete machine-learning workflow on a telecommunications churn dataset. It includes a configurable pandas cleaning pipeline, data validation, exploratory analysis, supervised classification with cross-validated tuning and a threshold chosen without using the test set, and unsupervised customer segmentation.

The cleaning stage produced a dataset with no missing values and all 27 validation checks passing; the raw dataset was already fairly clean, with only 11 blank `TotalCharges` values. Logistic Regression, a pruned Decision Tree and a tuned Random Forest performed similarly (test ROC-AUC 0.83-0.84), with Random Forest slightly ahead. Short tenure, month-to-month contracts and fiber-optic internet were the strongest indicators of churn across the EDA and the models. K-Means with four clusters gave a descriptive view of customer segments and their observed churn rates.
