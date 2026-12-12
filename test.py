import pandas as pd;
import numpy as np;
from validation import validateDataSet
from validators import *;

test_df = pd.DataFrame({
    "City": ["Agadir", np.nan,"Rabat"],
    "Age": [4, -2, 90],
    "Rating": [6, 2, 5]
})
rules = {
    "Age": [
        is_numeric,
        is_integer,
        is_positive
    ],
    "Rating": [
        lambda s: is_between(s, 0, 5)
    ],
    "City": [
        is_not_null,
        is_not_empty
    ]
}
df = validateDataSet(test_df,ruleSet=rules)
print(df)