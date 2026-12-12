import pandas as pd





def validateDataSet(df,ruleSet=None):
    if ruleSet is None :
        return pd.DataFrame()

    #handling cols 
    missing_cols = set(ruleSet.keys()) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Columns not found: {missing_cols}")
    #generate a report (testing one)
    validation_report = []
    for col, validators in ruleSet.items():#running the validators
        for validator in validators:
            result = validator(df[col])
            invalid_indices = df.index[~result].tolist()
            invalid_rows = df.loc[~result]
            validation_report.append({
                "Column": col,
                "Rule": validator.__name__,
                "Invalid_Indices": invalid_indices,
                "Invalid_Count": (~result).sum(),
                "Valid_Count": result.sum(),
                "Invalid_Rows": invalid_rows,
                "Passed": result.all()
            })
                
    report_df = pd.DataFrame(validation_report) 

    return report_df