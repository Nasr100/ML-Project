import pandas as pd

def standardize_categories(series, mapping):#replace mappings
    return series.replace(mapping)


def normalize_text(series): #only to non-case sensitive cols
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

def standardize_dates(series):
    return pd.to_datetime(series, errors="coerce")


def normalizeColumnNames(df): #normalize columns name
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    return df