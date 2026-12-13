import pandas as pd;
from pathlib import Path;
from inspection import generateInspectionReport;
from cleaning import cleanDataSet;
from utility import mode_fill;
from config import *;
from eda import analyzeTarget,analyzeCategoricalFeature,analyzeNumericalFeature;
from validation import validateDataSet;
from validators import *;
import numpy as np;



def loadFile(filePath=None) -> pd.DataFrame : #return a dataFrame
    if filePath is None :
        raise ValueError("define a file path")
    file_path = Path(filePath)
    extension = file_path.suffix.lower() # 'csv', 'xlsx'
    match extension : 
        case ".csv" : 
            return pd.read_csv(filePath,na_values=["unknown", "N/A"])
        case ".xlsx" | ".xls":
            return pd.read_excel(filePath,na_values=["unknown", "N/A"])
        case _:
            raise ValueError(f"Unsupported file extension: {extension!r}")


df = loadFile("data/RAW.csv")


# Convert TotalCharges to numeric.
# Blank strings become NaN, which the cleaning function can fill.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype("string").str.strip().replace("", pd.NA),
    errors="coerce"
)

before_summary, before_columns = generateInspectionReport(df)

before_summary.to_csv("data/inspection/inspection_before_summary.csv", index=False)
before_columns.to_csv("data/inspection/inspection_before_columns.csv")


# Clean
cleaned_df, cleaning_report = cleanDataSet(
    df,
    partialDupCol=partial_dup_cols,
    fillableCols=fillable_cols,
    rejctedCols=rejected_cols,
    dropCols=drop_cols,
    standardizeCols=standardize_cols,
    normalizeCols=normalize_cols,
    dateCols=date_cols
)


cleaning_report.to_csv(
    "data/cleaning/cleaning_report.csv",
    index=False
)
validation_report = validateDataSet(cleaned_df, rules)

print(validation_report)
# Save cleaned dataset
cleaned_df.to_csv("data/cleaned.csv", index=False)

# Save validation report
validation_report.to_csv("data/validation/validation_report.csv", index=False)




target_report = analyzeTarget(cleaned_df)#how many left and how many stayed 
target_report.to_csv("data/EDA/target_distribution.csv")

after_summary, after_columns = generateInspectionReport(cleaned_df)#report after handling

after_summary.to_csv("data/inspection/inspection_after_summary.csv", index=False)
after_columns.to_csv("data/inspection/inspection_after_columns.csv")




for feature in categorical_features: #report for categrical features (feature vs CHURN)
    report = analyzeCategoricalFeature(cleaned_df, feature)
    report.to_csv(f"data/EDA/categorical/{feature}_churn_report.csv")


for feature in numerical_features:#report for numerical features (feature vs CHURN)
    report = analyzeNumericalFeature(cleaned_df, feature)
    report.to_csv(f"data/EDA/numerical/{feature}_churn_report.csv")


# cleaning checks
print("Shape:", cleaned_df.shape)
print("Duplicates:", cleaned_df.duplicated().sum())
print("Missing values:")
print(cleaned_df.isnull().sum())

# Validation checks
print("All validation rules passed:",
      validation_report["Passed"].all())

# Show failed rules, if any
print(validation_report[
    validation_report["Passed"] == False
])