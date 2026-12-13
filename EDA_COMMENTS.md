# Data Analysis Findings: Customer Churn Drivers

**Dataset:** Telco Customer Churn (7,043 customers)
**Target variable:** Churn (yes/no). Overall churn rate: **26.5%** (1,869 of 7,043).
**Date:** 12/12/26

All figures below come from the EDA reports in `data/EDA/` (row-wise churn percentages) and describe
**associations**, not causes.

## 1. Objective
Identify which customer attributes, services and billing choices are associated with churn, to guide
feature selection and interpretation of the models.

## 2. Executive summary
The three strongest signals are **contract type**, **tenure** and **internet service type**.
Month-to-month customers, new customers (short tenure) and fiber-optic customers churn far more than
others. Payment by electronic check, lack of online security / tech support, and having no partner or
dependents are also associated with higher churn. Gender and phone service show essentially no relationship.

## 3. Detailed findings

### 3.1 Contract type (strongest categorical signal)
| Contract | Churn rate |
|---|---:|
| Month-to-month | 42.7% |
| One year | 11.3% |
| Two year | 2.8% |

Month-to-month customers churn about 15 times more often than two-year customers.

### 3.2 Tenure (strongest numerical signal)
Median tenure is **10 months for churners vs 38 months for customers who stayed**. 25% of churners left within
their first 2 months. Churn is concentrated among new customers.
Median total charges follow the same pattern (about $704 vs $1,680), but this mostly reflects tenure:
`tenure` and `TotalCharges` are strongly correlated (r = 0.83).

### 3.3 Monthly charges
Churners have a higher median monthly charge (about $79.65 vs $64.43). Charges are largely explained by service
mix: fiber-optic customers have a median of about $92 vs $56 for DSL.

### 3.4 Internet service
| Internet service | Churn rate |
|---|---:|
| Fiber optic | 41.9% |
| DSL | 19.0% |
| No internet | 7.4% |

Fiber customers churn at more than twice the DSL rate. They are also more likely to be on month-to-month
contracts (55% vs 32% for DSL), so part of this effect overlaps with contract type.

### 3.5 Add-on services
Customers **without** these services churn much more than customers **with** them:

| Service | No | Yes |
|---|---:|---:|
| Online security | 41.8% | 14.6% |
| Tech support | 41.6% | 15.2% |
| Online backup | 39.9% | 21.5% |
| Device protection | 39.1% | 22.5% |

Streaming TV/Movies show only a small difference (about 33-34% without vs 30% with), so streaming is a weak
signal. Multiple lines (25-29%) and phone service (25% vs 27%) are also weak.

**Important:** customers with **"No internet service"** have the **lowest** churn in the whole dataset (7.4%),
and this is identical across all six internet-dependent columns. These columns are therefore partly a
duplicate of `InternetService = no`. This matters for encoding and for interpreting model coefficients.

### 3.6 Payment method and billing
| Payment method | Churn rate |
|---|---:|
| Electronic check | 45.3% |
| Mailed check | 19.1% |
| Bank transfer (automatic) | 16.7% |
| Credit card (automatic) | 15.2% |

Paperless billing: 33.6% churn vs 16.3% on paper bills.
Electronic check and paperless billing may be proxies for other customer traits (e.g. newer, month-to-month
customers), so they should not be read as direct causes.

### 3.7 Demographics
| Attribute | Churn rate |
|---|---|
| No partner / partner | 33.0% / 19.7% |
| No dependents / dependents | 31.3% / 15.5% |
| Senior citizen / not senior | 41.7% / 23.6% |
| Female / male | 26.9% / 26.2% (no real difference) |

Having a partner or dependents is associated with **lower** churn. Gender is not informative.

## 4. Takeaways for modeling
1. **High-risk profile:** month-to-month contract, short tenure, fiber-optic internet, electronic check,
   no online security or tech support.
2. **Low-risk profile:** one- or two-year contract, long tenure, automatic payment, has security/support add-ons,
   has a partner or dependents.
3. **Redundancy:** `tenure`, `MonthlyCharges` and `TotalCharges` overlap (TotalCharges is roughly
   tenure x monthly charges), and the "No internet service" level repeats across six columns. This is fine for
   tree-based models but makes Logistic Regression coefficients harder to interpret.
4. **Imbalance:** only 26.5% of customers churn, so accuracy alone is misleading; use recall, precision, F1 and
   ROC/PR-AUC.
5. These findings are descriptive. Features are correlated with each other, so a single bar in an EDA chart
   cannot say which factor "causes" churn.
