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

The EDA notes indicate that customers who churn tend to have higher median monthly charges than customers who stay. The plots and CSV summaries are saved in the `figures/` and `data/EDA/` directories.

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

### 7.3 Evaluation results

The following table records the latest evaluation results shared for this project. The models use the same stratified test split and a 0.5 classification threshold.

| Model | Accuracy | Precision (churn) | Recall (churn) | F1-score (churn) |
|---|---:|---:|---:|---:|
| Logistic Regression | 74.95% | 0.52 | 0.75 | **0.62** |
| Decision Tree | 72.18% | 0.48 | 0.51 | 0.49 |
| Random Forest | **75.09%** | 0.52 | 0.74 | 0.61 |

The `yes` class is treated as the positive churn class.

Logistic Regression obtains the highest churn recall and churn F1-score among the three reported models. It identifies a larger proportion of actual churn cases than the other two models in these runs. Random Forest has the highest overall accuracy, but its accuracy is only marginally higher than Logistic Regression's. Decision Tree has the lowest scores in this comparison.

### 7.4 Logistic Regression confusion matrix

| Actual class | Predicted no | Predicted yes |
|---|---:|---:|
| No | 774 | 261 |
| Yes | 92 | 282 |

The Logistic Regression model correctly predicts 774 non-churning customers and 282 churning customers. It incorrectly predicts churn for 261 customers who did not churn, and misses 92 customers who did churn.

The results show a trade-off: the model catches many churn cases, but also produces false positive churn predictions. The choice of threshold should depend on the relative cost of missing a customer who will churn versus contacting a customer who would have stayed.

**Implementation consistency note:** The supplied copy of `model.py` currently sets the probability thresholds for Logistic Regression and Random Forest to `0.3`. The evaluation results above are from the latest reported run at `0.5`. Set both threshold values in the script to `0.5` if the script is to reproduce the results in this section. The Decision Tree uses its default classifier predictions.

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

## 9. Discussion

The supervised and unsupervised parts of the project answer different questions.

- **Classification** learns from the known churn labels and predicts churn for customers in the test data.
- **Clustering** groups customers without using the churn label. Churn rates are then examined to help describe the resulting groups.

The classification results show that Logistic Regression and Random Forest perform similarly in this experiment. Logistic Regression is the strongest of the three on churn recall and churn F1-score, while Random Forest has a very slightly higher accuracy. Given the project's focus on identifying churn, Logistic Regression is a reasonable model to select from these results.

The clustering experiment identifies a segment with a comparatively high observed churn rate. This may help guide further investigation, but the cluster analysis is exploratory and should not be interpreted as a causal explanation.

## 10. Limitations and future work

The current results are based on one train-test split and a limited set of model configurations. Further work could include:

- Cross-validation for more robust model evaluation.
- Hyperparameter tuning using training data.
- Threshold selection based on an explicit business objective.
- Additional model interpretation.
- A more systematic evaluation of the number of K-Means clusters.
- Further investigation of the characteristics of high-churn segments.

The reported metrics should be interpreted as results from this experiment, not as a guarantee of performance on future customer data.

## 11. Conclusion

This project demonstrates a complete introductory machine-learning workflow using a telecommunications churn dataset. It includes a configurable pandas cleaning pipeline, data validation, exploratory analysis, supervised classification, and unsupervised clustering.

The cleaning and validation stages produced a dataset with no reported missing values and all configured validation checks passing. Logistic Regression achieved the highest churn recall and F1-score among the three compared classifiers in the latest reported evaluation. K-Means provided an additional descriptive view of customer segments and their observed churn rates.

Overall, the project provides a foundation for further work in predictive modeling and customer analytics.
