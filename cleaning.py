


import pandas as pd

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
def cleanDataSet(df,partialDupCol=None,fillableCols=None,rejctedCols=None,dropCols=None): 
    validateInputs(df, partialDupCol, fillableCols, rejctedCols, dropCols)

    if dropCols is not None :
        df = df.drop(columns=dropCols)


    if rejctedCols is not None:
        df = df.dropna(subset=rejctedCols) #delete unwanted rows


    ###############################Handling NULL VALUES#########################
    
    if fillableCols is not None:
        for col, func in fillableCols.items():
            fill_value = func(df[col])
            df[col] = df[col].fillna(fill_value)

##################################HANDLING DUPS##################################
    df_exact_dups = df[df.duplicated()] #get exact dups
    df = df.drop_duplicates() # delete exact dups
    if partialDupCol is not None :
        df_partial_dups = df[df.duplicated(subset=partialDupCol)]#get partial dups
        df = df.drop_duplicates(subset=partialDupCol)# delete partial dups

   
    return df

