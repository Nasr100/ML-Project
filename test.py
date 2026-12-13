import pandas as pd;
import numpy as np;
from validation import validateDataSet
from validators import *;
from standardization import *;

import pandas as pd

df = pd.DataFrame({
    "Date": [
        "2025-12-31",
        "2024-05-20",
        "invalid_date",
        None
    ]
})

result = standardize_dates(df["Date"])

print(result)
print(result.dtype)