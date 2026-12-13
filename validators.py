######DROP ALL THE VALIDATIONS ########################
import pandas as pd


# Numeric validators

def is_numeric(series):
    return pd.to_numeric(series, errors="coerce").notna()


def is_integer(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna() & (numeric % 1 == 0)


def is_positive(series):
    return series > 0


def is_between(series, min_value, max_value):
    return series.between(min_value, max_value)


# missing value validators

def is_not_null(series):
    return series.notna()


def is_not_empty(series):
    return series.notna() & series.astype(str).str.strip().ne("")


#categorical validators

def is_in(series, allowed_values):
    return series.isin(allowed_values)


# string validators

def matches_pattern(series, pattern):
    return series.astype("string").str.fullmatch(pattern, na=False)


# uniqueness validator

def is_unique(series):
    return ~series.duplicated(keep=False)


# dataFrame level validator

#def has_required_columns(df, required_columns):
 #   return set(required_columns).issubset(df.columns)




############################################################CHURN DATASET###########################################

# Binary values
def is_binary(series):
    return is_in(series, [0, 1])

def is_yes_no(series):
    return is_in(series, ["yes", "no"])


# Categorical values
def is_valid_gender(series):
    return is_in(series, ["female", "male"])

def is_valid_contract(series):
    return is_in(series, ["month-to-month", "one year", "two year"])

def is_valid_internet_service(series):
    return is_in(series, ["dsl", "fiber optic", "no"])

def is_valid_payment_method(series):
    return is_in(series, [
        "electronic check",
        "mailed check",
        "bank transfer (automatic)",
        "credit card (automatic)"
    ])

def is_valid_multiple_lines(series):
    return is_in(series, ["yes", "no", "no phone service"])

def is_valid_internet_dependent_service(series):
    return is_in(series, ["yes", "no", "no internet service"])

def is_between_0_72(series):
    return is_between(series, 0, 72)

def is_non_negative(series):
    return is_between(series, 0, float("inf"))