


import pandas as pd
from standardization import *;

def validateInputs(df, partialDupCol, fillableCols, rejctedCols, dropCols):

    # Validate DataFrame
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    # Validate argument types
    if partialDupCol is not None and not isinstance(partialDupCol, list):
        raise TypeError("partialDupCol must be a list")

    if fillableCols is not None and not isinstance(fillableCols, dict):
        raise TypeError("fillableCols must be a dictionary")

    if rejctedCols is not None and not isinstance(rejctedCols, list):
        raise TypeError("rejctedCols must be a list")

    if dropCols is not None and not isinstance(dropCols, list):
        raise TypeError("dropCols must be a list")

    # Validate column existence
    requestedCols = []

    if partialDupCol is not None:
        requestedCols.extend(partialDupCol)

    if fillableCols is not None:
        requestedCols.extend(fillableCols.keys())

    if rejctedCols is not None:
        requestedCols.extend(rejctedCols)

    if dropCols is not None:
        requestedCols.extend(dropCols)

    missingCols = set(requestedCols) - set(df.columns)

    if missingCols:
        raise ValueError(f"Columns not found in DataFrame: {missingCols}")

    # Validate filling functions
    if fillableCols is not None:
        for col, func in fillableCols.items():
            if not callable(func):
                raise TypeError(f"Filling strategy for '{col}' must be callable")


            
#partialDupCols : array of columns selected for partial duplication
#rejctedCols : array of columns where missing values should cause row deletion.
#fillableCols : dictionnay key=colName,value:how im gonna fill it (mean,median,mode,...)
def cleanDataSet(df,partialDupCol=None,fillableCols=None,rejctedCols=None,dropCols=None,standardizeCols=None,normalizeCols=None,dateCols=None): 
    validateInputs(df, partialDupCol, fillableCols, rejctedCols, dropCols)
    
    report = {
        "Rows_Before": len(df),
        "Rows_After": 0,
        "Rows_Dropped": 0,
        "Duplicates_Removed": 0,
        "Missing_Values_Filled": 0,
        "Columns_Dropped": [],
        "Columns_Standardized": [],
        "Columns_Normalized": [],
        "Date_Columns_Converted": []
    }

    df = df.copy()


    if dropCols is not None :
        existing = [col for col in dropCols if col in df.columns]
        df.drop(columns=existing, inplace=True)
        report["Columns_Dropped"] = existing



    # Drop rows with missing values in rejected columns
    if rejctedCols:
        before = len(df)
        df.dropna(subset=rejctedCols, inplace=True)
        report["Rows_Dropped"] += before - len(df)


    ###############################Handling NULL VALUES#########################
    
    # Fill missing values
    if fillableCols:
        for col, strategy in fillableCols.items():
            before = df[col].isna().sum()

            df[col] = df[col].fillna(strategy(df[col]))

            after = df[col].isna().sum()
            report["Missing_Values_Filled"] += before - after


##################################NORMALIZATION##############################################

    # Standardize categories
    if standardizeCols:
        for col, mapping in standardizeCols.items():
            df[col] = standardize_categories(df[col], mapping)
            report["Columns_Standardized"].append(col)
    # Normalize text
    if normalizeCols:
        for col in normalizeCols:
            df[col] = normalize_text(df[col])
            report["Columns_Normalized"].append(col)
    # Convert dates
    if dateCols:
        for col in dateCols:
            df[col] = standardize_dates(df[col])
            report["Date_Columns_Converted"].append(col)

    # Remove exact duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    report["Duplicates_Removed"] += before - len(df)

##################################HANDLING DUPS##################################
    # Remove exact duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    report["Duplicates_Removed"] += before - len(df)
    # Remove partial duplicates
    if partialDupCol:
        before = len(df)
        df.drop_duplicates(subset=partialDupCol, inplace=True)
        report["Duplicates_Removed"] += before - len(df)

    report["Rows_After"] = len(df)

    return df, pd.DataFrame([report])
