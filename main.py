import pandas as pd;
from pathlib import Path;
from inspection import DataSetInspection;
from cleaning import cleanDataSet;
from utility import mode_fill;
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

#mean,median,mode
# Fill missing values using mode
fillCols = {
    "MeetTown": mode_fill,
    # "MeetState": mode_fill
}



DataSetInspection(df)

df = cleanDataSet(
    df,
    fillableCols=fillCols,
    rejctedCols=["MeetState"],
    dropCols=["MeetPath"],
    partialDupCol=["Federation", "Date", "MeetName"]
)

print(df.isnull().sum())
print(df.duplicated(subset=["Federation", "Date", "MeetName"]).sum())
print("MeetPath" in df.columns)
df.to_csv('data/clean.csv')
