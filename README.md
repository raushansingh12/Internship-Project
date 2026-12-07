# Bank GoodCredit: Credit Risk Prediction

**Project Reference:** PM-PR-0015  
**Client:** Bank GoodCredit  
**Domain:** Banking – Credit Risk  
**Project Type:** Machine Learning – Binary Classification

## 1. Executive Summary

The objective of this project was to develop a machine learning model to predict the creditworthiness of existing credit-card customers and help the bank identify customers with a higher risk of credit default.

The analysis used three datasets: customer account information, customer enquiry information and customer demographic/application information.

After data cleaning, feature engineering, exploratory data analysis and model comparison, Gradient Boosting was selected as the champion model based on its validation performance.

The final independent test evaluation produced:

- ROC-AUC: 0.6565
- Gini: 31.29%
- PR-AUC: 0.0684

The project's benchmark Gini is 37.9%. The final model therefore falls short of the benchmark by 6.61 percentage points.

The model demonstrates some ability to distinguish higher-risk customers, but its performance and false-positive rate indicate that further improvement is required before production deployment.

## 2. Business Objective

Bank GoodCredit wants to predict the creditworthiness of its existing credit-card customers. The resulting credit-risk score can help the bank identify customers who may be more likely to default.

The target variable is `Bad_label`:

- 0: Customer has a good credit history.
- 1: Customer has a bad credit history and falls into the 30 DPD+ bucket.

The project benchmark is a Gini coefficient of 37.9%.

## 3. Dataset Description

The project contains three source tables.

| Dataset | Description |
|---|---|
| Cust_Account | Historical customer account and payment information |
| Cust_Enquiry | Historical customer enquiry information, including enquiry amount and purpose |
| Cust_Demographics | Current customer application and demographic information |

The demographic dataset contains 79 anonymized features. Their original meanings are not available in the supplied data.

### Dataset size

| Dataset | Original records | Unique customers |
|---|---:|---:|
| Cust_Account | 186,329 | 23,896 |
| Cust_Enquiry | 413,188 | 23,896 |
| Cust_Demographics | 23,896 | 23,896 |

The three datasets contained the same set of 23,896 customer IDs.

Account and enquiry datasets contained multiple records per customer. Therefore, account and enquiry records were aggregated separately to customer level before merging with demographics. This avoided many-to-many joins and duplicate customer rows.

## 4. Data Cleaning and Preparation

The following data preparation activities were performed:

1. Removed exact duplicate records from the account and enquiry datasets.
2. Parsed date fields using the identified date format.
3. Converted monetary and numerical fields into appropriate numeric types.
4. Converted the target variable into integer format.
5. Standardized categorical values by trimming whitespace and normalizing case.
6. Reviewed missing values and their relationship with the target.
7. Identified duplicate, constant, identifier-like and highly sparse demographic features.
8. Removed redundant or unsuitable features.
9. Created customer-level account and enquiry aggregates.
10. Merged the resulting datasets into one customer-level modelling table.

### Duplicate removal

| Dataset | Records before | Records after | Removed |
|---|---:|---:|---:|
| Demographics | 23,896 | 23,896 | 0 |
| Account | 186,329 | 183,928 | 2,401 |
| Enquiry | 413,188 | 399,361 | 13,827 |

The final merged dataset contained 23,896 customers and 105 columns before subsequent feature selection.

### Missing-value observations

Important missing-value findings included:

- `total_past_due`: 96.71% missing.
- `average_interest_rate`: 45.67% missing.
- `average_cash_limit`: 22.85% missing.
- `average_payment_amount`: 19.62% missing.
- `total_credit_limit`: 16.84% missing.

Missing values were not automatically interpreted as zero. Missingness indicators and imputation were handled through the modelling preprocessing pipeline.

## 5. Exploratory Data Analysis

### Target distribution

| Target | Customer type | Customers | Percentage |
|---|---|---:|---:|
| 0 | Good credit | 22,892 | 95.80% |
| 1 | Bad credit | 1,004 | 4.20% |
| Total | | 23,896 | 100% |

The target variable is highly imbalanced.

Consequently, accuracy alone is not an appropriate model-selection metric. ROC-AUC, Gini, PR-AUC, class-1 precision, recall, F1-score and confusion matrices were considered.

### Important observed patterns

The exploratory analysis indicated:

- Bad-credit customers had lower median values for `feature_7` and `feature_52`.
- Bad-credit customers had lower median total credit limits.
- Bad-credit customers had higher median credit utilization.
- Bad-credit customers had more recent credit enquiries on average.

The demographic feature names are anonymized, so their business meanings should not be inferred without a feature dictionary.

## 6. Feature Engineering

Account-level features were aggregated by customer, including:

- Total number of accounts.
- Total high-credit amount.
- Total current balance.
- Total past-due amount.
- Average and total credit limits.
- Average cash limit.
- Average interest rate.
- Average payment amount.
- Latest payment date.
- Latest and earliest account opening dates.
- Credit utilization.
- Account age in days.

Enquiry-level features included:

- Total number of enquiries.
- Total enquiry amount.
- Average enquiry amount.
- Maximum enquiry amount.
- Number of distinct enquiry purposes.
- Latest enquiry date.
- Enquiry count in the previous 90 days.
- Enquiry count in the previous 365 days.

Date-derived and customer-age features were also created from suitable demographic fields.

## 7. Feature Importance Analysis

Permutation importance was calculated on the validation dataset using ROC-AUC as the scoring metric.

A higher value indicates a larger reduction in model performance when that feature is randomly shuffled.

| Rank | Feature | Permutation importance |
|---:|---|---:|
| 1 | feature_7 | 0.037330 |
| 2 | total_credit_limit | 0.023615 |
| 3 | feature_3 | 0.020018 |
| 4 | count_enquiry_recency_90 | 0.016355 |
| 5 | count_enquiry_recency_365 | 0.013110 |
| 6 | customer_age | 0.011290 |
| 7 | credit_utilisation | 0.007344 |
| 8 | total_high_credit | 0.007337 |
| 9 | total_accounts | 0.007258 |
| 10 | feature_52 | 0.006087 |
| 11 | feature_14 | 0.003799 |
| 12 | feature_12 | 0.003755 |
| 13 | account_age_days | 0.003236 |
| 14 | average_credit_limit | 0.002952 |
| 15 | total_current_balance | 0.002717 |
| 16 | feature_50 | 0.002248 |
| 17 | average_enquiry_amount | 0.001711 |
| 18 | feature_1 | 0.001473 |
| 19 | feature_15 | 0.001430 |
| 20 | feature_24 | 0.001255 |

The most influential features included anonymized demographic features, credit-limit information, recent enquiry activity and customer account characteristics.

**Note:** These are validation permutation-importance scores, not the official feature gain values from a fitted tree model. They should not be presented as identical measures.

## 8. Model Development and Comparison

Several classification algorithms were evaluated.

The following comparison uses the same validation split for a fair comparison.

| Model | ROC-AUC | Gini | PR-AUC |
|---|---:|---:|---:|
| Gradient Boosting – initial | 0.6751 | 35.02% | 0.1093 |
| Random Forest | 0.6716 | 34.33% | 0.0817 |
| Extra Trees | 0.6043 | 20.86% | 0.0562 |
| Tuned Gradient Boosting | 0.6766 | 35.32% | 0.1058 |
| CatBoost | 0.6636 | 32.71% | 0.0812 |

### Selected model

Gradient Boosting was selected because it achieved the highest validation ROC-AUC and Gini among the evaluated models.

The selected configuration used:

- Learning rate: 0.07
- Maximum iterations: 250
- Maximum leaf nodes: 20
- L2 regularization: 5.0
- Random state: 42

## 9. Threshold Optimization

The default classification threshold of 0.50 was not ideal for identifying the minority bad-credit class.

Threshold analysis was performed using validation predictions.

| Target recall | Threshold | Precision | Actual recall | F1-score |
|---:|---:|---:|---:|---:|
| 30% | 0.0711 | 10.54% | 30.43% | 0.1565 |
| 40% | 0.0583 | 8.62% | 40.37% | 0.1421 |
| 50% | 0.0507 | 8.43% | 50.31% | 0.1444 |
| 60% | 0.0390 | 6.63% | 60.25% | 0.1195 |

A threshold of 0.0711 was selected as the validation operating point because it produced the highest F1-score among the evaluated threshold choices.

This threshold was then kept fixed for the final test evaluation.

## 10. Final Test Evaluation

The selected Gradient Boosting model was evaluated on the untouched test dataset containing 4,780 customers.

### Final test metrics

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.6565 |
| Gini | 31.29% |
| PR-AUC | 0.0684 |
| Accuracy | 86% |
| Bad-credit precision | 8.02% |
| Bad-credit recall | 22.39% |
| Bad-credit F1-score | 0.12 |

### Confusion matrix

| Actual / Predicted | Good (0) | Bad (1) |
|---|---:|---:|
| Good (0) | 4,063 | 516 |
| Bad (1) | 156 | 45 |

Interpretation:

- 4,063 good customers were correctly classified.
- 516 good customers were incorrectly flagged as bad.
- 45 bad customers were correctly identified.
- 156 bad customers were missed by the model.

The model identified 22.39% of bad-credit customers at the selected threshold.

## 11. Benchmark Comparison

| Measure | Value |
|---|---:|
| Project benchmark Gini | 37.90% |
| Validation Gini | 35.32% |
| Final test Gini | 31.29% |
| Gap against benchmark | 6.61 percentage points |

The final model did not achieve the project benchmark.

The validation-to-test Gini reduction was 4.03 percentage points, indicating weaker generalization on unseen data.

The benchmark should therefore be treated as an improvement target rather than a result achieved by this model.

## 12. Model Limitations

1. **Class imbalance:** Only 4.20% of customers belong to the bad-credit class, making reliable identification difficult.

2. **Low precision:** Only approximately 8% of customers flagged as bad were actually bad in the final test evaluation.

3. **Missed risky customers:** The selected threshold missed 156 of the 201 bad-credit customers in the test dataset.

4. **Generalization gap:** Test performance was lower than validation performance.

5. **Anonymized demographic features:** The business interpretation of many demographic features is unavailable.

6. **Missing information:** Several account-related variables contain substantial missingness.

7. **Limited feature interpretation:** Permutation importance identifies predictive contribution but does not establish causality or explain the underlying business meaning of anonymized fields.

8. **Benchmark gap:** The final test Gini of 31.29% is below the 37.9% benchmark.

## 13. Business Recommendations

### A. Improve model performance

- Investigate additional payment-history and delinquency features.
- Review missing-value patterns and the information they may carry.
- Perform cross-validation and systematic hyperparameter tuning using training data only.
- Evaluate class-imbalance approaches such as carefully controlled resampling and class weighting.
- Reassess the model after feature improvements using a new independent evaluation dataset.

### B. Improve risk identification

- Use predicted risk scores to prioritize customers for further review rather than automatically rejecting customers.
- Evaluate different operating thresholds according to the bank's cost of missed defaults and unnecessary investigations.
- Monitor false-positive and false-negative rates.
- Use human review for borderline or high-impact credit decisions.

### C. Establish model monitoring

- Monitor ROC-AUC, Gini, PR-AUC, precision and recall over time.
- Track changes in customer characteristics and prediction distributions.
- Reassess model performance when new repayment outcomes become available.
- Establish a retraining and validation process before deployment.

### D. Improve explainability

- Obtain a reliable feature dictionary for anonymized demographic fields.
- Use SHAP or comparable explainability techniques to understand individual predictions.
- Document the reasons behind risk classifications for internal review and governance.

## 14. Conclusion

The Bank GoodCredit project successfully completed data integration, data cleaning, exploratory analysis, customer-level feature engineering and comparative model development.

Gradient Boosting was selected as the champion model based on validation performance, achieving a validation Gini of 35.32%.

However, final test evaluation produced a Gini of 31.29%, below the project benchmark of 37.9%.

The model provides a starting point for credit-risk ranking and further investigation, but its current precision, recall and generalization performance are not sufficient to recommend automated production credit decisions.

Further improvements in feature quality, model generalization, class-imbalance handling and business threshold selection are recommended before deployment.

**Final project status:** Model development and evaluation completed; benchmark not achieved; further model improvement recommended.
