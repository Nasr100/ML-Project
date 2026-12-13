import numpy as np;
from validators import *;

# fillable_cols = {#function wanted to fill NULL values (mean,median,mode)
#     "Rating": np.nanmedian
# }

# rejected_cols = ["Age"]#where any null val = delete row
# drop_cols = ["UnnecessaryColumn"]#drop unwanted cols
# partialDupCol=["Federation", "Date", "MeetName"]#subset partial dups



# standardize_cols = { #MAPPING DICTIONANRIES (standardization)
#     "City": {
#         "NY": "New York",
#         "new york": "New York"
#     },
# }

# normalize_cols = ["Country", "Category"] #gonna strip,lower
# date_cols = ["Date"]#date normalisation


# ruleSet = { #VALIDATION RULE SET
#     "colNAme" : [],
# }





# Cleaning configuration

partial_dup_cols = None

  
fillable_cols = {
    "TotalCharges": lambda series: 0,
    #colNAme: s.mode().iloc[0] ?:

}

rejected_cols = None

drop_cols = None

standardize_cols = None

normalize_cols = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "Churn"
]

date_cols = None


# Validation configuration

from validators import (
    is_numeric,
    is_integer,
    is_between,
    is_not_null,
    is_not_empty,
    is_in,
    is_unique
)

rules = {
    
    "customerID": [is_not_null, is_not_empty, is_unique],

    "gender": [is_valid_gender],

    "SeniorCitizen": [is_integer, is_binary],

    "tenure": [is_integer, is_between_0_72],

    "MonthlyCharges": [is_numeric, is_non_negative],

    "TotalCharges": [is_numeric, is_non_negative],

    "Churn": [is_yes_no],

    "Contract": [is_valid_contract],

    "InternetService": [is_valid_internet_service],

    "PaymentMethod": [is_valid_payment_method],

    "Partner": [is_yes_no],
    "Dependents": [is_yes_no],
    "PhoneService": [is_yes_no],
    "PaperlessBilling": [is_yes_no],

    "MultipleLines": [is_valid_multiple_lines],

    "OnlineSecurity": [is_valid_internet_dependent_service],
    "OnlineBackup": [is_valid_internet_dependent_service],
    "DeviceProtection": [is_valid_internet_dependent_service],
    "TechSupport": [is_valid_internet_dependent_service],
    "StreamingTV": [is_valid_internet_dependent_service],
    "StreamingMovies": [is_valid_internet_dependent_service]
}



#for eda
categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]


numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]



#mapping for MODEL
binary_mapping = {
    "Yes": 1,
    "No": 0
}

binary_columns = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "gender"
]

