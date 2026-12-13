import pandas as pd


def generateInspectionReport(df):

    report = {
        "Rows": len(df),
        "Columns": len(df.columns),
        "Duplicate_Rows": df.duplicated().sum(),
        "Total_Missing_Values": df.isna().sum().sum(),
        "Total_Empty_Strings": 0,
    }

    # Count empty strings
    text_cols = df.select_dtypes(include=["object", "string"])

    report["Total_Empty_Strings"] = (
        text_cols.apply(
            lambda col: col.astype("string").str.strip().eq("").sum()
        ).sum()
    )

    # Per-column information
    column_report = pd.DataFrame({
        "Data_Type": df.dtypes.astype(str),
        "Non_Null_Count": df.notna().sum(),
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (df.isna().mean() * 100).round(2),
        "Unique_Values": df.nunique()
    })

    summary_report = pd.DataFrame([report])

    return summary_report, column_report