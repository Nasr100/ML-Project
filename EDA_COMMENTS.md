
# Data Analysis Findings: Customer Churn Drivers

**Dataset:** Telecommunications Customer Churn

**Target Variable:** Churn (Yes/No)

**Date:** 12/12/26
<!-- **Prepared by:** [Your Name] -->

## 1. Objective
To identify key customer attributes, service subscriptions, and billing factors that correlate with customer churn. The goal is to isolate features that indicate high risk of customer attrition.

## 2. Executive Summary
The analysis reveals that **service type (Fiber Optic), contract/payment methods, and lack of value-added services (security/tech support)** are the strongest indicators of churn. Conversely, having a partner, no dependents, and using automatic payment methods correlate with higher retention. Monthly charges are notably higher for customers who churn compared to those who stay.

## 3. Detailed Findings by Feature

### 3.1 Monthly Charges
*   **Finding:** Customers who churn have a significantly higher median monthly charge compared to those who stay. 
*   **Observation:** The median monthly charge for churned customers is around **$80**, whereas the median for retained customers is around **$65**. The interquartile range (IQR) for churned customers is also higher, indicating they are generally paying premium prices. 
*   *Actionable Insight:* Price sensitivity or perceived lack of value at higher price points may be driving churn.

### 3.2 Payment Method
*   **Finding:** Payment method is a strong differentiator. 
*   **Observation:** Customers using **Electronic Check** have the highest churn rate (approximately **45%** churn vs 55% retention). Conversely, customers using **Credit Card (automatic)** or **Bank Transfer (automatic)** have much lower churn rates (approx. **15-17%**).
*   *Actionable Insight:* Incentivizing customers to switch to automatic payments may improve retention.

### 3.3 Service Subscriptions (Internet & Phone)
*   **Multiple Lines:** Customers with multiple lines and those with no phone service churn at slightly higher rates than those with a single line.
*   **Online Security & Online Backup:** Customers **without** these services have a massive churn rate (~40-45%). Those **with** these services retain at over 80%. 
*   *Actionable Insight:* Bundling security and backup services is a strong retention tool.

### 3.4 Streaming Services (TV & Movies)
*   **Finding:** Interestingly, customers without internet service or without streaming services churn at a higher rate than those who subscribe to streaming. 
*   **Observation:** Churn among those with "No internet service" is very high. For those with internet, having Streaming TV/Movies correlates with slightly better retention.

### 3.5 Demographics & Billing
*   **Partner:** Customers **without a partner** churn at a much higher rate (~34% churn) compared to those with a partner (~20% churn).
*   **Paperless Billing:** Customers on paperless billing churn at a higher rate (~33%) than those who receive paper bills (~16%).

## 4. Key Takeaways for Modeling & Strategy
1.  **High-Risk Profile:** A customer paying high monthly charges (>$80), paying via electronic check, lacking online security, and having no partner is highly likely to churn.
2.  **Low-Risk Profile:** A customer on automatic payments, with online security/backup, and a partner is highly likely to stay.
3.  **Data Preparation Note:** Categorical variables like `OnlineSecurity` and `OnlineBackup` have a "No internet service" category that behaves differently and should be handled carefully during encoding. 



