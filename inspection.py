

def DataSetInspection(df,head=10,tail=10) :
    print("===================HEAD====================")
    print(df.head(head))
    print("===================TAIL====================")
    print(df.tail(tail))
    print("===================INFO====================")
    df.info()
    print("===================Describe====================")
    print(df.describe())
    print("=======================COLUMNS NAME====================")
    print(list(df.columns))
    print("==========================Number of Duplicates=====================")
    print(df.duplicated().sum())
    print("==========================Duplicated ROWS=====================")
    print(df[df.duplicated()])
    print("==========================Sum of Missing Values=====================")
    print(df.isna().sum())
    print("==========================Missing Values ROWS=====================")
    print(df[df.isnull().any(axis = 1)])

