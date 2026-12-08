# Bank GoodCredit: Credit Risk Prediction

**Project Reference:** PM-PR-0015  
**Client:** Bank GoodCredit  
**Domain:** Banking – Credit Risk  
**Project Type:** Machine Learning – Binary Classification

---

## 1. Executive Summary

The objective of this project was to develop a machine learning model to predict the creditworthiness of existing credit-card customers and help Bank GoodCredit identify customers with a higher risk of credit default.

The analysis used three datasets: customer account information, customer enquiry information and customer demographic/application information. These datasets were cleaned, aggregated and combined at customer level before exploratory analysis and model development.

Multiple classification algorithms were evaluated. Tuned Gradient Boosting was selected as the champion model because it achieved the strongest validation ROC-AUC and Gini among the evaluated models.

The final Gradient Boosting test evaluation produced:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.6565 |
| Gini | 31.29% |
| PR-AUC | 0.0684 |
| Accuracy | 89% |
| Bad-credit precision | 7.09% |
| Bad-credit recall | 13.93% |
| Bad-credit F1-score | 0.09 |

The project benchmark Gini is 37.9%. The final test Gini is therefore 6.61 percentage points below the benchmark.

The model demonstrates some ability to rank customers by credit risk. However, its current classification performance, particularly its low bad-credit precision and recall, indicates that further improvement is required before operational deployment.

## 2. Business Objective

Bank GoodCredit wants to predict the creditworthiness of its existing credit-card customers. A predictive credit-risk score can help the bank prioritize customers who may be more likely to default.

The target variable is `Bad_label`:

- **0:** Customer has a good credit history.
- **1:** Customer has a bad credit history and falls into the 30 DPD+ bucket.

The project benchmark is a Gini coefficient of 37.9%.

The objective is to develop a model that can distinguish between good-credit and bad-credit customers and provide a useful risk ranking for further business review.

## 3. Dataset Description

The project contains three source tables.

| Dataset | Description |
|---|---|
| Cust_Account | Historical customer account and payment information |
| Cust_Enquiry | Historical customer enquiry information, including enquiry amount and purpose |
| Cust_Demographics | Customer application and demographic information |

The demographic dataset contains 79 anonymized features. Their original business meanings are not available in the supplied data, so no unsupported interpretation has been assigned to them.

### 3.1 Dataset size

| Dataset | Original records | Unique customers |
|---|---:|---:|
| Cust_Account | 186,329 | 23,896 |
| Cust_Enquiry | 413,188 | 23,896 |
| Cust_Demographics | 23,896 | 23,896 |

The three datasets contained the same set of 23,896 customer IDs.

Account and enquiry datasets contained multiple records per customer. These were aggregated separately to customer level before being merged with the demographic dataset. This avoided many-to-many joins and prevented unintended row multiplication.

## 4. Data Cleaning and Preparation

The following preparation activities were performed:

1. Removed exact duplicate records.
2. Parsed date fields using the identified date format.
3. Converted monetary and numerical fields into appropriate data types.
4. Converted the target variable into integer format.
5. Standardized categorical values.
6. Reviewed missing values and their distribution.
7. Identified duplicate, constant, identifier-like and highly sparse demographic features.
8. Removed redundant or unsuitable features.
9. Created customer-level account and enquiry aggregates.
10. Merged the resulting datasets into a customer-level modelling table.

### 4.1 Duplicate removal

| Dataset | Records before | Records after | Removed |
|---|---:|---:|---:|
| Demographics | 23,896 | 23,896 | 0 |
| Account | 186,329 | 183,928 | 2,401 |
| Enquiry | 413,188 | 399,361 | 13,827 |

The final merged dataset contained **23,896 customers and 105 columns** before subsequent feature selection and modelling preparation.

### 4.2 Missing-value observations

Important missing-value findings included:

| Feature | Missing percentage |
|---|---:|
| total_past_due | 96.71% |
| average_interest_rate | 45.67% |
| average_cash_limit | 22.85% |
| average_payment_amount | 19.62% |
| total_credit_limit | 16.84% |

Missing values were not automatically interpreted as zero. Numerical and categorical missing-value treatment was handled through the model preprocessing pipelines.

## 5. Exploratory Data Analysis

### 5.1 Target distribution

| Target | Customer type | Customers | Percentage |
|---|---|---:|---:|
| 0 | Good credit | 22,892 | 95.80% |
| 1 | Bad credit | 1,004 | 4.20% |
| **Total** | | **23,896** | **100%** |

The target variable is highly imbalanced, with only 4.20% of customers belonging to the bad-credit class.

Therefore, accuracy alone is not an appropriate model-selection metric. ROC-AUC, Gini, PR-AUC, class-1 precision, recall, F1-score and confusion matrices were considered.

### 5.2 Important observed patterns

The exploratory analysis indicated:

- Bad-credit customers had lower median values for `feature_7` and `feature_52`.
- Bad-credit customers had lower median total credit limits.
- Bad-credit customers had higher median credit utilization.
- Bad-credit customers had more recent credit enquiries on average.

These are observed statistical patterns, not evidence of causation. The meanings of anonymized demographic features should not be inferred without an official feature dictionary.

## 6. Feature Engineering

Customer-level features were created by aggregating account and enquiry records.

### 6.1 Account-level features

The account aggregation included:

- Total number of accounts.
- Total high-credit amount.
- Total current balance.
- Total past-due amount.
- Average and total credit limits.
- Average cash limit.
- Average interest rate.
- Average payment amount.
- Latest payment date.
- Earliest and latest account opening dates.
- Credit utilization.
- Account age in days.

### 6.2 Enquiry-level features

The enquiry aggregation included:

- Total number of enquiries.
- Total enquiry amount.
- Average enquiry amount.
- Maximum enquiry amount.
- Number of distinct enquiry purposes.
- Latest enquiry date.
- Enquiry count in the previous 90 days.
- Enquiry count in the previous 365 days.

Date-derived and customer-age features were also created from suitable demographic fields.

Account and enquiry information was aggregated independently before merging, ensuring one modelling row per customer.

## 7. Feature Importance Analysis

Two complementary feature-importance approaches were used.

### 7.1 Gradient Boosting permutation importance

Permutation importance was calculated on the validation dataset using ROC-AUC as the scoring metric.

A higher score indicates a larger reduction in validation ROC-AUC when the feature is randomly shuffled.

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

The results indicate that credit-limit information, anonymized demographic variables, recent enquiry activity and account characteristics contributed to the predictive performance of the Gradient Boosting model.

These scores represent permutation importance, not tree split gain.

### 7.2 XGBoost feature gain analysis

XGBoost was trained as a supplementary model to obtain a native tree-based feature gain matrix.

Its validation performance was:

| Metric | XGBoost validation result |
|---|---:|
| ROC-AUC | 0.6748 |
| Gini | 34.97% |
| PR-AUC | 0.0916 |

The transformed feature matrix contained 1,042 features. XGBoost used 289 features with non-zero total gain.

The following table shows the top 20 transformed features ranked by total gain.

| Rank | Feature | Gain | Total Gain | Gain Contribution |
|---:|---|---:|---:|---:|
| 1 | numeric__total_credit_limit | 150.2093 | 14,119.6777 | 6.3786% |
| 2 | numeric__feature_7 | 113.4585 | 13,047.7217 | 5.8943% |
| 3 | numeric__count_enquiry_recency_90 | 117.3226 | 9,972.4170 | 4.5051% |
| 4 | numeric__feature_3 | 82.9464 | 9,372.9482 | 4.2343% |
| 5 | numeric__average_credit_limit | 88.0582 | 9,334.1719 | 4.2167% |
| 6 | numeric__feature_52 | 91.5883 | 8,792.4736 | 3.9720% |
| 7 | numeric__feature_2_days_before_snapshot | 73.8312 | 7,826.1069 | 3.5355% |
| 8 | numeric__count_enquiry_recency_365 | 109.8176 | 7,357.7817 | 3.3239% |
| 9 | numeric__average_enquiry_amount | 75.3683 | 6,707.7778 | 3.0303% |
| 10 | numeric__feature_39 | 88.6815 | 6,385.0698 | 2.8845% |
| 11 | numeric__total_accounts | 76.3100 | 5,570.6284 | 2.5165% |
| 12 | numeric__credit_utilisation | 69.4633 | 5,487.5981 | 2.4790% |
| 13 | numeric__total_enquiry_amount | 77.9181 | 5,454.2666 | 2.4640% |
| 14 | numeric__average_interest_rate | 73.5123 | 4,778.3022 | 2.1586% |
| 15 | numeric__account_age_days | 61.7649 | 4,570.6030 | 2.0648% |
| 16 | numeric__customer_age | 63.4535 | 4,378.2910 | 1.9779% |
| 17 | numeric__average_payment_amount | 61.4349 | 4,116.1372 | 1.8595% |
| 18 | numeric__total_current_balance | 63.5546 | 3,622.6118 | 1.6365% |
| 19 | numeric__feature_53_days_before_snapshot | 71.8790 | 3,593.9475 | 1.6236% |
| 20 | numeric__feature_30 | 60.7066 | 2,853.2117 | 1.2889% |

The top 20 features account for approximately 62.04% of total gain.

The complete feature gain matrix, including all 1,042 transformed features, was exported as:

`XGBoost_Feature_Gain_Matrix.csv`

This file contains the feature name, gain, total gain, gain percentage and a selected indicator.

**Important distinction:** XGBoost gain values belong to the supplementary XGBoost model. They are not the feature importance values of the selected Gradient Boosting champion model. The two methods measure importance differently and should be interpreted separately.

## 8. Model Development and Comparison

Several classification algorithms were evaluated using the validation dataset.

| Model | ROC-AUC | Gini | PR-AUC |
|---|---:|---:|---:|
| Gradient Boosting – initial | 0.6751 | 35.02% | 0.1093 |
| Random Forest | 0.6716 | 34.33% | 0.0817 |
| Extra Trees | 0.6043 | 20.86% | 0.0562 |
| Tuned Gradient Boosting | **0.6766** | **35.32%** | 0.1058 |
| CatBoost | 0.6636 | 32.71% | 0.0812 |
| XGBoost | 0.6748 | 34.97% | 0.0916 |

### 8.1 Selected champion model

Tuned Gradient Boosting was selected as the champion model because it achieved the highest validation ROC-AUC and Gini among the evaluated models.

The selected configuration used:

- Learning rate: 0.07
- Maximum iterations: 250
- Maximum leaf nodes: 20
- L2 regularization: 5.0
- Random state: 42

The model was trained using the training portion of the data and evaluated on the validation portion for model selection.

XGBoost was retained as a supplementary model for its native feature gain analysis, rather than replacing the selected champion model.

## 9. Threshold Optimization

The default classification threshold of 0.50 was not suitable for identifying the minority bad-credit class.

Threshold optimization was performed using validation predictions from the selected Gradient Boosting model. The threshold was selected to maximize the validation F1-score.

| Measure | Validation result |
|---|---:|
| Selected threshold | 0.0824 |
| Precision | 12.99% |
| Recall | 24.84% |
| F1-score | 0.1706 |

The selected threshold of 0.0824 was then applied to the final Gradient Boosting test predictions.

This threshold represents a validation-based operating point. It should not be interpreted as a universally optimal business threshold; the bank's costs of missed defaults and unnecessary investigations would also need to be considered.

## 10. Final Test Evaluation

The selected Gradient Boosting model was evaluated on the test split containing 4,780 customers.

### 10.1 Final test metrics

| Metric | Test result |
|---|---:|
| Classification threshold | 0.0824 |
| ROC-AUC | 0.6565 |
| Gini | 31.29% |
| PR-AUC | 0.0684 |
| Accuracy | 89% |
| Bad-credit precision | 7.09% |
| Bad-credit recall | 13.93% |
| Bad-credit F1-score | 0.09 |

### 10.2 Confusion matrix

| Actual / Predicted | Good (0) | Bad (1) |
|---|---:|---:|
| Good (0) | 4,212 | 367 |
| Bad (1) | 173 | 28 |

Interpretation:

- 4,212 good-credit customers were correctly classified.
- 367 good-credit customers were incorrectly flagged as bad.
- 28 bad-credit customers were correctly identified.
- 173 bad-credit customers were missed by the model.

The model identified approximately 13.93% of bad-credit customers at the selected threshold.

Although overall accuracy was approximately 89%, the low bad-credit precision and recall show why accuracy alone would give an incomplete picture of model performance.

### 10.3 Test decile analysis

Customers were ranked by predicted bad-credit probability, from highest to lowest. The ranked test population was divided into ten equal-sized groups.

| Risk decile | Customers | Bad customers | Bad rate | Cumulative bad capture |
|---:|---:|---:|---:|---:|
| 1 – Highest risk | 478 | 39 | 8.16% | 19.40% |
| 2 | 478 | 31 | 6.49% | 34.83% |
| 3 | 478 | 30 | 6.28% | 49.75% |
| 4 | 478 | 23 | 4.81% | 61.19% |
| 5 | 478 | 23 | 4.81% | 72.64% |
| 6 | 478 | 15 | 3.14% | 80.10% |
| 7 | 478 | 20 | 4.18% | 90.05% |
| 8 | 478 | 10 | 2.09% | 95.02% |
| 9 | 478 | 5 | 1.05% | 97.51% |
| 10 – Lowest risk | 478 | 5 | 1.05% | 100.00% |

The highest-risk 30% of test customers contained 49.75% of all bad-credit customers. The highest-risk 50% contained 72.64%.

The bad rate does not decrease perfectly at every successive decile; for example, decile 7 has a higher bad rate than decile 6. This indicates that the ranking has useful concentration in higher-risk groups but is not perfectly monotonic.

## 11. Benchmark Comparison

| Measure | Value |
|---|---:|
| Project benchmark Gini | 37.90% |
| Tuned Gradient Boosting validation Gini | 35.32% |
| Final Gradient Boosting test Gini | 31.29% |
| Gap against benchmark | 6.61 percentage points |
| Validation-to-test Gini reduction | 4.03 percentage points |

The final model did not achieve the project benchmark of 37.9%.

The reduction in Gini from validation to test indicates weaker performance on the test split and suggests that generalization requires further improvement.

**Test-set evaluation limitation:** Random Forest was also evaluated on the same test split earlier in the notebook. Consequently, the test split was not completely untouched by all model experimentation. The final Gradient Boosting test metrics are reported as observed, but they should be interpreted with this limitation in mind. A newly reserved independent test dataset would provide a stronger final estimate of generalization.

## 12. Model Limitations

1. **Class imbalance:** Only 4.20% of customers belong to the bad-credit class, making reliable identification challenging.

2. **Low bad-credit precision:** Approximately 7.09% of customers classified as bad were actually bad in the final test evaluation.

3. **Low bad-credit recall:** The model identified 28 of the 201 bad-credit customers in the test split and missed 173.

4. **Generalization gap:** Test Gini was lower than validation Gini.

5. **Anonymized demographic features:** The business interpretation of many demographic variables is unavailable.

6. **Missing information:** Several account-related variables contain substantial missingness.

7. **Feature-importance limitations:** Permutation importance and XGBoost gain measure different aspects of model behaviour. Neither establishes causality.

8. **Test-set reuse:** The test split was used for an earlier Random Forest evaluation, limiting its status as a fully independent final holdout.

9. **Benchmark gap:** The final test Gini of 31.29% is below the required benchmark of 37.9%.

## 13. Business Recommendations

### 13.1 Improve model performance

- Investigate additional payment-history and delinquency features.
- Review missing-value patterns and assess whether missingness carries useful predictive information.
- Perform systematic hyperparameter tuning and cross-validation using training data only.
- Evaluate class-imbalance approaches such as carefully controlled resampling and class weighting.
- Reassess the model after feature improvements using a new independent evaluation dataset.

### 13.2 Improve risk identification

- Use predicted risk scores to prioritize customers for further review rather than automatically rejecting customers.
- Evaluate operating thresholds based on the bank's cost of missed defaults and unnecessary investigations.
- Monitor false-positive and false-negative rates.
- Include human review for borderline or high-impact credit decisions.

### 13.3 Establish model monitoring

- Monitor ROC-AUC, Gini, PR-AUC, precision and recall over time.
- Track changes in customer characteristics and prediction distributions.
- Reassess model performance when new repayment outcomes become available.
- Establish a retraining and validation process before deployment.

### 13.4 Improve explainability

- Obtain an official feature dictionary for anonymized demographic fields.
- Use SHAP or comparable explainability techniques to understand individual predictions.
- Document the reasons behind risk classifications for internal review and governance.

## 14. Conclusion

The Bank GoodCredit project completed data integration, data cleaning, exploratory data analysis, customer-level feature engineering and comparative machine learning model development.

Tuned Gradient Boosting was selected as the champion model based on validation performance, achieving a validation Gini of 35.32%.

The final test evaluation produced a Gini of 31.29%, below the project benchmark of 37.9%. The test classification results also show low precision and recall for the bad-credit class.

The decile analysis indicates that the model can concentrate a portion of bad-credit customers in higher-risk groups. However, the current performance is not sufficient to recommend automated production credit decisions.

Further improvements in feature quality, model generalization, class-imbalance handling, explainability and business threshold selection are recommended before deployment.

**Final project status:** Data preparation, feature engineering, model development and evaluation completed. The project benchmark was not achieved. Further model improvement and independent validation are recommended before production use.

---

## Appendix: Project Deliverables

| Deliverable | Status | Evidence |
|---|---|---|
| Data exploration and insights | Completed | EDA, target distribution and missing-value analysis |
| Feature matrix and feature gain | Completed | XGBoost feature gain matrix with 1,042 transformed features and 289 non-zero-gain features |
| Model evaluation and rank ordering | Completed | Model comparison, final test metrics and decile analysis |

**Exported feature-gain file:** `XGBoost_Feature_Gain_Matrix.csv`
