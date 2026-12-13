# Data Cleaning Pipeline

A Python-based data cleaning and validation pipeline developed as part of an academic Machine Learning project.

The goal of this project is to inspect a real-world dataset, identify data quality issues, clean the data, validate the results, and prepare it for Machine Learning.

## Dataset

**Telco Customer Churn**

Source: [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains information about telecommunications customers and whether they left the company.

- **Rows:** 7,043
- **Columns:** 21
- **Target column:** `Churn`
- **Problem type:** Binary classification

The target variable:
- `Yes`: Customer left the company.
- `No`: Customer stayed.

## Project Structure

```text
CLEANING PIPELINE/
│
├── main.py
├── inspection.py
├── cleaning.py
├── validation.py
├── validators.py
├── standardization.py
├── configurations.py
│
└── data/
    ├── raw.csv
    ├── cleaned.csv
    │
    ├── inspection_before_summary.csv
    ├── inspection_before_columns.csv
    ├── inspection_after_summary.csv
    ├── inspection_after_columns.csv
    │
    ├── cleaning_report.csv
    └── validation_report.csv
```

## Implemented Features

### 1. Dataset Inspection

The inspection module provides information about the dataset before and after cleaning.

It includes:
- Dataset shape.
- First and last rows.
- Data types and statistical summaries.
- Column names.
- Duplicate records.
- Missing values.
- Empty strings.

Inspection reports can be exported to CSV files, providing a record of the dataset's condition before and after cleaning.

### 2. Data Cleaning

The cleaning module provides configurable cleaning operations.

Implemented operations include:

- Removing duplicate records.
- Removing rows based on missing values in selected columns.
- Filling missing values using configurable strategies.
- Dropping unnecessary columns.
- Standardizing categorical values using replacement mappings.
- Normalizing text values.
- Converting columns to datetime.

Cleaning operations are controlled through configuration parameters rather than being hardcoded for a specific dataset.

### 3. Data Standardization

The standardization module contains reusable functions for:

- Standardizing categorical values.
- Normalizing text (trimming whitespace, converting to lowercase, and handling repeated spaces).
- Converting values to datetime.

Column names can also be normalized separately.

### 4. Data Validation

The validation module checks whether the cleaned dataset satisfies predefined rules.

Implemented validators include:

- Numeric values.
- Integer values.
- Positive values.
- Value ranges.
- Non-null values.
- Non-empty values.
- Allowed categorical values.
- Pattern matching.
- Uniqueness.

The validation module generates a report containing:

- Column name.
- Validation rule.
- Invalid row indices.
- Number of invalid values.
- Number of valid values.
- Invalid rows.
- Whether the rule passed.

### 5. Cleaning Reports

The cleaning module generates a report documenting the operations performed.

The report includes:
- Rows before and after cleaning.
- Number of dropped rows.
- Number of removed duplicates.
- Number of missing values filled.
- Dropped columns.
- Standardized columns.
- Normalized columns.
- Converted date columns.

### 6. Inspection Reports

Inspection reports are generated before and after cleaning.

They provide:
- Overall dataset statistics.
- Individual column information.
- Data types.
- Missing value counts and percentages.
- Unique value counts.
- Empty string counts.

This makes it possible to compare the original dataset with the cleaned dataset.

## Current Dataset Cleaning

The Telco Customer Churn dataset required a small correction in `TotalCharges`.

The original dataset contained 11 whitespace-only values in this column.

These records belonged to customers with zero tenure. Since they had not accumulated any charges, the missing values were converted to zero after converting the column to numeric.

The original dataset contained no exact duplicate rows.

## Project Workflow

The current pipeline follows this workflow:

1. Load the raw dataset.
2. Inspect the original dataset.
3. Configure cleaning operations.
4. Clean the dataset.
5. Generate the cleaning report.
6. Inspect the cleaned dataset.
7. Generate before-and-after inspection reports.
8. Validate the cleaned dataset.
9. Export the cleaned dataset and reports.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib

## Future Work

The next stages of the academic project are:

- Exploratory Data Analysis (EDA).
- Investigating relationships between customer characteristics and churn.
- Feature preparation and encoding.
- Train/test splitting.
- Machine Learning model training using Scikit-learn.
- Model evaluation and comparison.

## Purpose

This project aims to build a reusable data cleaning and validation pipeline that can be applied to datasets beyond the Telco Customer Churn dataset, rather than implementing cleaning operations specifically for one dataset.