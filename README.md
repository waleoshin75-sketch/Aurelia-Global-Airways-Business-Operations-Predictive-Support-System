# Aurelia Global Airways Business Operations Predictive Support System

**A Complete Predictive Support System that Forecasts Demand, Improves Safety & Margins, Prevents Fraud, Reduces Churn, and Powers Route Expansion.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)

**Live app:** https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/

**Tools used:** SQL Server (T-SQL, SSMS) for audit, cleaning, features and the star schema · Python (pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, pyodbc, SQLAlchemy, joblib) for EDA, modelling and evaluation · Power BI (PBIP report, dark blue theme) for the executive dashboards · Streamlit for the prediction app · GitHub for the repository.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Overview](#2-dataset-overview)
3. [Data Dictionary](#3-data-dictionary)
4. [Data Quality Audit](#4-data-quality-audit)
5. [Data Cleaning and Error Checking](#5-data-cleaning-and-error-checking)
6. [Feature Engineering](#6-feature-engineering)
7. [Create Relationship Table](#7-create-relationship-table)
8. [Exploratory Data Analysis](#8-exploratory-data-analysis)
9. [Analytical Base Table (SQL build and Python load)](#9-analytical-base-table-sql-build-and-python-load)
10. [Encode Categorical Columns](#10-encode-categorical-columns)
11. [Separate X and Y](#11-separate-x-and-y)
12. [Train Test Split](#12-train-test-split)
13. [Feature Scaling of Numerical Columns](#13-feature-scaling-of-numerical-columns)
14. [Train Model](#14-train-model)
15. [Predict x_test](#15-predict-x_test)
16. [Compare X and Y](#16-compare-x-and-y)
17. [Evaluate Model](#17-evaluate-model)
18. [Business Analysis](#18-business-analysis)
19. [Machine Learning Objectives](#19-machine-learning-objectives)
19b. [Save Model, Scaler and Features](#19b-save-model-scaler-and-features)
20. [Download Model, Scaler and Features](#20-download-model-scaler-and-features)
21. [Key Findings and Insights](#21-key-findings-and-insights)
22. [Recommendations](#22-recommendations)
23. [Business Impact (Power BI)](#23-business-impact-power-bi)
24. [Conclusion (Power BI)](#24-conclusion-power-bi)
- [Repository Structure](#repository-structure)

---

## 1. Project Overview

Aurelia Global Airways is a fictional international airline: 18 served airports across six regions, a 42-aircraft fleet, six sales channels and a loyalty programme. This project builds one predictive system, from raw dirty tables to a deployed app, that answers five business questions.

| # | Business objective | ML task | What it tells the business |
|---|---|---|---|
| 1 | Sales and Channel Demand Forecaster | Regression | Tickets and revenue per channel for the next months |
| 2 | Operational Safety and Profit Margin Predictor | Classification + regression | Which flights are likely to be delayed, have an incident or lose margin |
| 3 | Booking and Account Fraud Detector | Classification | Which bookings and loyalty redemptions to review before they cost money |
| 4 | Churn and Satisfaction Predictor | Classification + regression + clustering | Who is about to leave, who is unhappy, and the customer groups |
| 5 | Customer and Route Expansion Engine | Regression + clustering | Which unserved destinations to launch first |

**Tools and where each one is used**

| Tool | Used for |
|---|---|
| **SQL Server (T-SQL)** | Data quality audit, cleaning, feature engineering, star schema and relationship table, analytical base tables, `bi_*` tables for Power BI |
| **Python** | EDA, encoding, X/y split, train/test split, scaling, training, prediction, evaluation, business analysis, findings, recommendations, impact, saving models |
| **Power BI** | Eight-page executive dashboard built on the `bi_*` tables |
| **Streamlit** | Prediction app with one page per objective, single case and batch scoring |

**Rules I set for myself:** only classification, regression and clustering. No test-data leakage. Every model must beat a simple baseline or it is not recommended. Every money figure is labelled illustrative.

---

## 2. Dataset Overview

The data is synthetic and deliberately dirty (generated with `generate_aurelia_raw_data.py`, fixed seed). It covers **1 Jan 2022 to 31 Dec 2024**, plus a flight schedule to 31 Mar 2025.

| Table | Raw rows | What it holds |
|---|---|---|
| bookings | 320,448 | One row per passenger ticket, channel, fare, fraud signals |
| payments | 340,712 | Payment attempts and 3-D Secure results |
| digital_account_events | 104,735 | Logins, password resets, new devices |
| feedback | 52,144 | Surveys and inflight ratings |
| customers | 31,827 | CRM and loyalty |
| route_search_demand | 22,308 | Weekly searches, served and candidate routes |
| fx_rates | 21,257 | Daily exchange rates |
| support_tickets | 16,308 | Complaints and resolution |
| loyalty_redemptions | 15,024 | Points redemptions |
| flights | 1,759 | Delays, incidents, costs and revenue parts |
| channel_performance | 1,437 | Monthly marketing spend and sessions |
| maintenance_logs | 1,180 | Scheduled and unscheduled maintenance |
| routes | 95 | Route master |
| aircraft | 42 | Fleet and safety limits |
| airports | 30 | 18 served and 12 expansion candidates |

About **929,000 rows across 15 tables**. The generator also writes `_dirty_issue_log.csv`, which lists **320 injected problems**, so every fix can be checked against a known answer.

---

## 3. Data Dictionary

Full column-by-column dictionary: [`Aurelia_Business_Objectives_and_Data_Dictionary.md`](Aurelia_Business_Objectives_and_Data_Dictionary.md). The essentials:

| Table | Key columns |
|---|---|
| customers | `customer_id`, `loyalty_tier`, `signup_channel`, `preferred_cabin`, `home_country`, `signup_date` |
| bookings | `booking_id`, `customer_id`, `flight_id`, `booking_ts`, `sales_channel`, `fare_class`, `fare_amount_local`, `currency`, `device_id`, `ip_country`, `billing_country`, `booking_status`, `confirmed_fraud` |
| flights | `flight_id`, `route_id`, `aircraft_id`, `scheduled_departure`, `arr_delay_min`, `delay_cause`, `weather_severity`, `crew_duty_hours`, `incident_flag`, revenue and cost columns |
| aircraft | `aircraft_id`, `min_turnaround_minutes`, `maintenance_interval_days`, `age_years` |
| airports | `iata`, `safety_rating`, `weather_risk`, `population_m`, `tourism_index`, `business_index`, `served` |
| feedback | `overall_satisfaction` (1-10), inflight ratings 1-5, `safety_concern_reported` |
| loyalty_redemptions | `redemption_id`, `points_redeemed`, `points_balance_before`, `confirmed_fraud` |
| digital_account_events | `event_type`, `device_id`, `ip_country`, `event_ts` |

**Targets**

| Objective | Target | Type |
|---|---|---|
| 1 | `tickets`, `revenue_usd` per month and channel | Regression |
| 2 | `is_delayed_15`, `incident_flag`, `net_profit_margin` | Classification, classification, regression |
| 3 | `is_fraud` for bookings and for redemptions | Classification |
| 4 | `churned`, `overall_satisfaction`, customer segment | Classification, regression, clustering |
| 5 | `avg_net_profit_margin`, `incident_rate` per route | Regression |

---

## 4. Data Quality Audit

Script: `sql/01_data_quality_audit_star_schema.sql`. It is **read-only** on the data. It finds the tables and columns from the system catalog and writes every finding into audit tables.

| Output table | What it holds |
|---|---|
| `dq_audit_results` | One row per check: issue rows, total rows, issue %, severity |
| `dq_column_profile` | Rows, nulls, distinct values, min and max for every column |
| `dq_numeric_profile` | Min, median, P99, max and mean for every numeric column |
| `dq_category_values` | Value counts for low-cardinality columns |
| `dq_row_counts` | Rows per table |

**What it checks:** duplicate rows and duplicate keys, blank and placeholder values (`N/A`, `-`, `?`), spelling and case variants, impossible dates, negative values, extreme outliers, orphan foreign keys, and business rules (delays, capacity, profit, ratings, coordinates, e-mail format).

The cleaning step reads these results, so it only fixes what the audit actually found.

---

## 5. Data Cleaning and Error Checking

Script: `sql/02_data_cleaning.sql`. Nothing is lost silently:
- The first run copies every table to schema `bkp`, so the original is always there.
- `dq_audit_before` keeps the audit from before cleaning.
- `dq_cleaning_log` records the rows changed by every step.

**Cleaning policy, in the order applied**

| Step | Problem | Fix |
|---|---|---|
| 1 | Leading and trailing spaces | Trimmed |
| 2 | Blank text and placeholders (`N/A`, `NULL`, `?`) | Set to NULL |
| 3 | Spelling and case variants | Mapped to the most frequent spelling |
| 4 | Whole-row duplicates and duplicate business keys | Kept the first row, deleted the rest |
| 5 | Impossible dates | Set to NULL |
| 6 | Negatives where they cannot exist | Absolute value |
| 7 | Extreme outliers (above 3 x the 99th percentile) | Replaced with the column median |
| 8 | Business-rule breaks (taxes above fare, bad ratings, bad dates) | Recomputed, capped or set to NULL |
| 9 | Orphan foreign keys | Pointed to an unknown member (-1) or NULL |

**Missing values are left as NULL on purpose.** Filling them before the train/test split would leak information, so imputation happens later in Python, on training data only.

### 5.1 Cleaning code (excerpt)

Extreme outliers replaced with the median, driven by the audit's own percentile profile:

```sql
UPDATE t
SET    t.{col} = ROUND(p.median_v, {r})
FROM   {table} t
CROSS JOIN (SELECT median_v, p99_v
            FROM dbo.dq_numeric_profile
            WHERE table_name = '{t}' AND column_name = '{c}') p
WHERE  p.p99_v > 0 AND t.{col} > 3 * p.p99_v;
```

Duplicate business keys, keep one row:

```sql
;WITH x AS (
    SELECT rn = ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY {pk})
    FROM {table} WHERE {key_not_null})
DELETE FROM x WHERE rn > 1;
```

Business rule example (taxes cannot exceed the fare):

```sql
UPDATE Fact_Booking SET tax_usd = ROUND(0.13 * fare_usd, 2) WHERE tax_usd > fare_usd;
```

---

## 6. Feature Engineering

Script: `sql/03_feature_engineering.sql` (plus `03b_fraud_feature_tables.sql`, which rebuilds only the two fraud tables). Everything lands in schema `feat` and is rebuilt on every run.

| Feature table | One row per | Feeds |
|---|---|---|
| `feat.Booking_Base` | booking | Shared base: fares in USD, standard channel |
| `feat.Flight_Features` | flight | Objective 2: safety buffers, delay, incident, margin |
| `feat.Customer_Features` | customer, as of 2024-06-30 | Objective 4: churn and segments |
| `feat.Booking_Fraud_Features` | booking | Objective 3 |
| `feat.Redemption_Fraud_Features` | redemption | Objective 3 |
| `feat.Channel_Month` | month x channel | Objective 1 |
| `feat.Route_Profile` | served route | Objective 5 |
| `feat.Route_Candidates` | candidate x 4 nearest hubs | Objective 5 |
| `feat.Feedback_Features` | survey | Objective 4 satisfaction |

**The features that carry the story**
- **Safety buffers:** `maintenance_overdue_ratio` (days since last check divided by the allowed interval), `turnaround_buffer` (scheduled minus minimum turnaround), `crew_duty_ratio`, weather severity, airport safety rating.
- **Fraud at booking time:** account age, lead time, night booking, IP versus billing country, payment attempts, 3-D Secure failures, accounts seen on the same device, failed logins, password reset, e-mail change and MFA disabled in the previous 24 to 48 hours.
- **Churn:** bookings in the last 3, 6 and 12 months, recency, tenure, spend, channel and cabin mix, delayed or cancelled flights, safety incidents, inflight ratings, support tickets and CSAT.
- **Demand:** lags and rolling means, month and season, promo flag, sessions, marketing spend, commission rate.
- **Routes:** safety rating, weather risk, population, GDP, tourism and business indices, distance, search demand.

**Leakage rules built into the SQL**
- Churn features only use data on or before **2024-06-30**. The label uses bookings after that date.
- Fraud features only use what is known at booking or redemption time. The legacy rule engine columns are kept as `baseline_*` for comparison and never used as inputs.
- Flight history features only use flights that had already landed.
- Demand lags only use earlier months.
- Outcome columns (delay minutes, revenue, costs) are never used as features for the model that predicts them.

### 6.1 Feature engineering code (excerpt)

Churn label and recency features (data up to the cutoff, label from what happens after):

```sql
DECLARE @cutoff DATE = '2024-06-30', @end DATE = '2024-12-31';

n_bookings_12m = SUM(CASE WHEN b.booking_date > DATEADD(MONTH, -12, @cutoff) THEN 1 ELSE 0 END),
recency_days   = DATEDIFF(DAY, p.last_booking_date, @cutoff),
tenure_days    = DATEDIFF(DAY, c.signup_date, @cutoff),
...
churned = CASE WHEN ISNULL(po.n_post, 0) = 0 THEN 1 ELSE 0 END   -- no real booking after the cutoff
```

Fraud features known at booking time:

```sql
account_age_days = DATEDIFF(DAY, c.signup_date, b.booking_date),
is_night         = CASE WHEN DATEPART(HOUR, b.booking_ts) < 6 THEN 1 ELSE 0 END,
lead_days        = DATEDIFF(DAY, b.booking_date, CAST(f.scheduled_departure AS DATE)),
is_short_lead    = CASE WHEN DATEDIFF(DAY, b.booking_date, CAST(f.scheduled_departure AS DATE)) <= 1 THEN 1 ELSE 0 END,
fare_to_base_ratio = b.fare_usd / NULLIF(r.base_fare_usd, 0)
```

---

## 7. Create Relationship Table

Script: `sql/04_relationship_table.sql`. It finds every link between the `Dim_*` and `Fact_*` tables (declared foreign keys, matching key names, airport and currency codes) and builds:

| Table or view | Purpose |
|---|---|
| `dbo.Relationship_Table` | Every link with cardinality, orphan count and a Power BI active flag |
| `dbo.Star_Schema_Tables` | Every table with its role, grain, rows and primary key |
| `dbo.vw_PowerBI_Relationships` | The list laid out for the Power BI model view |

It can also create real `FOREIGN KEY` constraints so SSMS diagrams and Power BI pick up the star schema automatically. Safe to re-run.

**Star schema**

![Star schema](images/star_schema.png)

---

## 8. Exploratory Data Analysis

Script: `python/05_exploratory_data_analysis.py`. It reads the `feat.*` tables, changes nothing in the data, and saves every chart. Eight datasets are profiled, one per modelling table. Each gets missing values, target balance, distributions, categories against target, correlation with target, a heatmap and top features by class.

**Booking fraud**

![Missing values](images/eda_Booking_Fraud_01_missing_values.png)
![Target distribution](images/eda_Booking_Fraud_02_target_distribution.png)
![Numeric distributions](images/eda_Booking_Fraud_03_numeric_distributions.png)
![Categories vs target](images/eda_Booking_Fraud_04_categories_vs_target.png)
![Correlation with target](images/eda_Booking_Fraud_05_correlation_with_target.png)
![Correlation heatmap](images/eda_Booking_Fraud_06_correlation_heatmap.png)
![Top features by class](images/eda_Booking_Fraud_07_top_features_by_class.png)

**Redemption fraud**

![Target distribution](images/eda_Redemption_Fraud_02_target_distribution.png)
![Categories vs target](images/eda_Redemption_Fraud_04_categories_vs_target.png)
![Correlation with target](images/eda_Redemption_Fraud_05_correlation_with_target.png)

**Customer churn**

![Missing values](images/eda_Customer_Churn_01_missing_values.png)
![Target distribution](images/eda_Customer_Churn_02_target_distribution.png)
![Numeric distributions](images/eda_Customer_Churn_03_numeric_distributions.png)
![Categories vs target](images/eda_Customer_Churn_04_categories_vs_target.png)
![Correlation with target](images/eda_Customer_Churn_05_correlation_with_target.png)
![Correlation heatmap](images/eda_Customer_Churn_06_correlation_heatmap.png)
![Top features by class](images/eda_Customer_Churn_07_top_features_by_class.png)

**Feedback (satisfaction)**

![Target distribution](images/eda_Feedback_02_target_distribution.png)
![Categories vs target](images/eda_Feedback_04_categories_vs_target.png)
![Correlation with target](images/eda_Feedback_05_correlation_with_target.png)

**Flight safety and margin (incident flag)**

![Target distribution](images/eda_Flight_Safety_incident_flag_02_target_distribution.png)
![Correlation with target](images/eda_Flight_Safety_incident_flag_05_correlation_with_target.png)
![Top features by class](images/eda_Flight_Safety_incident_flag_07_top_features_by_class.png)

**Flight safety and margin (net profit margin)**

![Target distribution](images/eda_Flight_Safety_net_profit_margin_02_target_distribution.png)
![Correlation with target](images/eda_Flight_Safety_net_profit_margin_05_correlation_with_target.png)

**Channel demand (tickets)**

![Target distribution](images/eda_Channel_Demand_tickets_02_target_distribution.png)
![Correlation with target](images/eda_Channel_Demand_tickets_05_correlation_with_target.png)
![Monthly trend](images/eda_Channel_Demand_tickets_08_monthly_trend.png)

**Route profile (margin)**

![Target distribution](images/eda_Route_Profile_avg_net_profit_margin_02_target_distribution.png)
![Correlation with target](images/eda_Route_Profile_avg_net_profit_margin_05_correlation_with_target.png)

**What I did about what the EDA showed**
- Fraud is rare (3.26% of bookings, 3.96% of redemptions), so accuracy is useless. Fraud models are judged on **PR AUC and recall at a fixed review share**.
- Missing values are imputed on training data only, and missing flags are kept as features.
- Money and count columns are skewed, so they are scaled with a robust method (step 13).
- Churn is balanced enough (29.6%) to use PR AUC and lift directly.

---

## 9. Analytical Base Table (SQL build and Python load)

**SQL build:** `sql/06_analytical_base_table.sql` creates one model-ready table per task in schema `abt`.

| ABT | Objective | Target | Grain |
|---|---|---|---|
| `abt.Channel_Demand` | 1 | `tickets`, `revenue_usd` | month x channel |
| `abt.Flight_Safety` | 2 | `is_delayed_15`, `incident_flag`, `net_profit_margin` | completed flight |
| `abt.Booking_Fraud` | 3 | `is_fraud` | labelled booking |
| `abt.Redemption_Fraud` | 3 | `is_fraud` | labelled redemption |
| `abt.Customer_Churn` | 4 | `churned` (also feeds segmentation) | customer |
| `abt.Customer_Satisfaction` | 4 | `overall_satisfaction` | survey |
| `abt.Route_Training` | 5 | `avg_net_profit_margin`, `incident_rate` | served route |
| `abt.Route_Candidates` | 5 | none | unserved destination |

It also builds three documentation tables: `abt.ABT_Summary` (rows, duplicate keys, train and test sizes), `abt.Column_Dictionary` (every column tagged `id`, `target`, `feature`, `date`, `baseline_only`, `leakage_risk`, `weight` or `split_hint`) and `abt.Target_Summary`.

What the ABT does that the feature tables do not: keeps only usable rows (labelled, completed, served), removes outcome columns that would leak the answer, and adds a time split hint. Nothing is imputed, encoded or scaled here.

**Python load:** `python/06b_load_abt_python.py` reads each ABT from SQL Server, fixes data types, checks sizes and targets, and keeps the tables in memory for the next steps. `06c_diagnose_abt.py` is a helper that explains any empty or wrongly typed table.

---

## 10. Encode Categorical Columns

Script: `python/07_encode_categorical_columns.py`.

| Column kind | Encoding | Naming |
|---|---|---|
| Ordered (loyalty tier, fare class, preferred cabin, priority) | Ordinal | `col_ord` |
| Unordered, few levels (channel, payment method, country) | One-hot, most frequent level dropped as the baseline, rare levels grouped as `Other` | `col__level` |
| Two levels | Binary | `col_bin` |
| Many levels | Frequency encoding | `col_freq` |

Missing text becomes its own level. Unseen values at prediction time fall back to the baseline. No target is used, so there is no leakage. The recipe is saved (`encoding/_spec.pkl`) and the Streamlit app reuses it, so a new customer is encoded exactly like the training data.

---

## 11. Separate X and Y

Script: `python/08_separate_x_and_y.py`. Each task gets its own features (X) and target (y). IDs, dates, baseline columns and anything flagged `leakage_risk` stay out of X.

| Task | y | Kept out of X |
|---|---|---|
| Demand_Tickets, Demand_Revenue | `tickets`, `revenue_usd` | The other target, IDs |
| Flight_Delay, Flight_Incident, Flight_Margin | `is_delayed_15`, `incident_flag`, `net_profit_margin` | Actual delay, revenue and cost columns |
| Booking_Fraud, Redemption_Fraud | `is_fraud` | `confirmed_fraud`, chargeback status, rule engine columns |
| Customer_Churn | `churned` | IDs, dates |
| Customer_Satisfaction | `overall_satisfaction` | IDs, dates |
| Customer_Segmentation | none | Both targets |
| Route_Margin, Route_Incident | `avg_net_profit_margin`, `incident_rate` | IDs, profit and incident outcome columns |

---

## 12. Train Test Split

Script: `python/09_train_test_split.py`. The split matches how each model is used.

| Task | Split | Why |
|---|---|---|
| Demand, flights, booking fraud, redemption fraud | **Time-based**: oldest rows train, newest 20% test (demand test = Oct to Dec 2024) | A model must predict the future from the past, so a random split would leak |
| Churn | Random 80/20, **stratified on churn** | Both sets keep the same churn rate. 4,651 test customers |
| Satisfaction, segmentation, routes | Random 80/20 | 10,114 test surveys |
| Unserved route candidates | Never split | They are the list the final route model scores |

Fraud labels are empty for the last 45 days (chargeback window), so only labelled rows are used.

---

## 13. Feature Scaling of Numerical Columns

Script: `python/10_feature_scaling.py`. **Everything is fitted on train only**, then applied to test.

- Standard scaling for well-behaved numeric columns.
- Robust scaling for skewed money and count columns.
- 0/1 flag columns left untouched.
- Missing values imputed from the training data, with a missing-flag column added where it matters.

The fitted preprocessor (a `ColumnTransformer`) is saved per task and reused by the app.

---

## 14. Train Model

Scripts: `python/11_train_model_obj1..5_*.py`. Every task is trained with several candidates and compared with a **simple baseline**.

| Task type | Candidates | Baseline to beat |
|---|---|---|
| Classification | Logistic Regression, Random Forest, Gradient Boosting, XGBoost | A rule a business would use today (for example, route history, days since last booking, the legacy fraud rules) |
| Regression | Ridge, Random Forest, Gradient Boosting, XGBoost | Train mean or last-period forecast |
| Segmentation | K-Means and Gaussian Mixture, 3 groups | Fit and stability checks |

The winner is chosen with cross-validation on training data, then scored once on the held-out test set. Class weights are used for rare fraud.

---

## 15. Predict x_test

Scripts: `python/12_predict_x_test_obj1..5_*.py`. Each loads the models and predicts the test set only. No scores are calculated here.

**Objective 1: demand**

![Obj 1 test predictions](images/obj1_test_predictions.png)

**Objective 2: safety and margin**

![Obj 2 test predictions](images/obj2_test_predictions.png)

**Objective 3: fraud**

![Obj 3 test predictions](images/obj3_test_predictions.png)

**Objective 4: churn and satisfaction**

![Obj 4 test predictions](images/obj4_test_predictions.png)

**Objective 5: routes**

![Obj 5 test predictions](images/obj5_test_predictions.png)
![Obj 5 expansion ranking](images/obj5_expansion_ranking.png)

---

## 16. Compare X and Y

Scripts: `python/13_compare_features_and_target_obj1..5_*.py`. Actual against predicted, and which features drive each model (tree importances and coefficients side by side). A driver is only trusted when the methods agree.

**Objective 1: demand**

![Seasonality and channels](images/obj1_seasonality_and_channels.png)
![Tickets importance](images/obj1_Demand_Tickets_importance.png)
![Revenue importance](images/obj1_Demand_Revenue_importance.png)

**Objective 2: safety and margin**

![Flag effects](images/obj2_flag_effects.png)
![Delay importance](images/obj2_Flight_Delay_importance.png)
![Incident importance](images/obj2_Flight_Incident_importance.png)
![Margin importance](images/obj2_Flight_Margin_importance.png)

**Objective 3: fraud**

![Flag effects](images/obj3_flag_effects.png)
![Booking fraud importance](images/obj3_Booking_Fraud_importance.png)
![Booking fraud feature families](images/obj3_Booking_Fraud_families.png)
![Redemption fraud importance](images/obj3_Redemption_Fraud_importance.png)

**Objective 4: churn and satisfaction**

![Flag effects](images/obj4_flag_effects.png)
![Segment profile](images/obj4_segment_profile.png)
![Churn importance](images/obj4_Customer_Churn_importance.png)
![Satisfaction importance](images/obj4_Customer_Satisfaction_importance.png)

**Objective 5: routes**

![Tier profile](images/obj5_tier_profile.png)
![Route margin importance](images/obj5_Route_Margin_importance.png)

---

## 17. Evaluate Model

Scripts: `python/14_evaluate_model_obj1..5_*.py`. Every winner is scored on the test data against its baseline.

| Task | Metrics | Result on the test set |
|---|---|---|
| Demand_Tickets | WAPE, bias | WAPE **11.6%**, bias 2.3%. No better than the baseline (about 11%), so this model adds little over the simple forecast |
| Demand_Revenue | WAPE | WAPE **62.6%** against 75% for the baseline. Better, but revenue is hard to forecast by channel |
| Flight_Delay | ROC AUC, PR AUC | Logistic Regression: ROC AUC 0.56, PR AUC 0.60 against 0.46 and 0.52 for the route-history baseline |
| Flight_Incident | ROC AUC, PR AUC | Random Forest: PR AUC 0.11 against 0.07 for the baseline. Rare events, modest signal |
| Booking_Fraud | PR AUC, recall at a review share | Top 5% reviewed catches **87%** of fraud, 57% precision |
| Redemption_Fraud | PR AUC, recall at a review share | Top 5% reviewed catches **97%** of fraud, 76.9% precision |
| Customer_Churn | ROC AUC, PR AUC, lift, recall top 20% | XGBoost: ROC AUC 0.686, PR AUC 0.457 (1.54x the churn rate) against 0.424 for the days-since-last-booking baseline |
| Customer_Satisfaction | RMSE, MAE, R2 | XGBoost: RMSE **0.906** against 1.489 for the baseline, R2 **0.63**, bias 0.004 |
| Customer_Segmentation | Silhouette, Davies-Bouldin, churn spread | Gaussian Mixture, 3 groups: silhouette 0.332, churn from 15.6% to 42.2% |

**Churn model checks (honest version):** PR AUC beats the baseline by 8% and the high-risk band churns at 1.9x the average, but ROC AUC (0.686) and recall in the top 20% (33%) miss my own bars of 0.70 and 40%. I treat churn as a **ranking aid, not an automatic decision**.

**Objective 4 on one line:** the churn model is a useful ranking aid, satisfaction is the strongest result in the objective, and the three customer groups genuinely differ in churn.

![Obj 1 tickets evaluation](images/obj1_Demand_Tickets_evaluation.png)
![Obj 1 tickets model comparison](images/obj1_Demand_Tickets_model_comparison.png)
![Obj 1 revenue evaluation](images/obj1_Demand_Revenue_evaluation.png)
![Obj 2 delay evaluation](images/obj2_Flight_Delay_evaluation.png)
![Obj 2 incident evaluation](images/obj2_Flight_Incident_evaluation.png)
![Obj 2 margin evaluation](images/obj2_Flight_Margin_evaluation.png)
![Obj 3 booking fraud evaluation](images/obj3_Booking_Fraud_evaluation.png)
![Obj 3 redemption fraud evaluation](images/obj3_Redemption_Fraud_evaluation.png)
![Obj 4 churn evaluation](images/obj4_Customer_Churn_evaluation.png)
![Obj 4 satisfaction evaluation](images/obj4_Customer_Satisfaction_evaluation.png)
![Obj 4 segmentation evaluation](images/obj4_Customer_Segmentation_evaluation.png)
![Obj 5 margin evaluation](images/obj5_Route_Margin_evaluation.png)
![Obj 5 incident evaluation](images/obj5_Route_Incident_evaluation.png)
![Obj 5 expansion stability](images/obj5_expansion_stability.png)

---

## 18. Business Analysis

Script: `python/15_business_analysis.py`. It turns test predictions into decisions: who to contact, how big the review queue should be, which routes to launch.

**Fraud: how big should the review team be?**

| Review the riskiest | Booking fraud caught | Redemption fraud caught |
|---|---|---|
| **5%** | **87%** | **97%** |

A small queue is enough, because fraud is concentrated in a few clear patterns (shared devices, account takeover signals, night activity).

**Churn: who to contact first** (4,651 test customers, 1,377 churners)

| Contact the riskiest | Customers | Churners reached | Precision |
|---|---|---|---|
| 5% | 233 | 142 | 60.9% |
| 10% | 465 | 257 | 55.3% |
| **20%** | **930** | **455** | **48.9%** |
| 30% | 1,395 | 650 | 46.6% |
| 40% | 1,860 | 806 | 43.3% |

Random contact would reach about 30% of churners at the 30% mark. The model reaches 47%.

**Satisfaction risk bands:** 90.7% of surveys in the High band are "unhappy" (score 4 or lower), against 11.5% in the Low band.

**Routes:** five destinations are ranked "launch first", with predicted margins of 16% to 18%.

![Business analysis overview](images/business_analysis_overview.png)

---

## 19. Machine Learning Objectives

Script: `python/16_ml_objectives.py`. One scorecard for the five objectives and 11 modelled tasks, with **fixed rules written before looking at results**.

| Confidence | Rule | Priority | Decision |
|---|---|---|---|
| **Strong** | Beats the best baseline by 20% or more | High | **Go** |
| **Moderate** | Beats the baseline by 0 to 20% | Medium | **Pilot, then scale** |
| **Weak** | Does not beat the baseline | Low | **Pilot first, hold investment** |

Objective 5 is capped at Moderate because it rests on about 92 routes.

| Objective | Confidence | Decision |
|---|---|---|
| 1. Sales and Channel Demand Forecaster | Moderate | Pilot, then scale |
| 2. Operational Safety and Profit Margin Predictor | Strong | Go |
| 3. Booking and Account Fraud Detector | Strong | Go |
| 4. Churn and Satisfaction Predictor | Moderate | Pilot, then scale |
| 5. Customer and Route Expansion Engine | Moderate | Pilot, then scale |

**9 of 11 models beat their baseline. 2 Go, 3 Pilot.**

![ML objectives](images/ml_objectives_chart.png)

---

## 19b. Save Model, Scaler and Features

Script: `python/17_save_model_scaler_features.py`. Everything is saved with **joblib** into `aurelia_deploy/`.

| Folder | Contents |
|---|---|
| `models/` | One file per task: the winning model, its name, features, target and task kind |
| `scalers/` | The fitted preprocessor per task, with input and output column lists |
| `features/` | The exact feature names and order each model expects (JSON) |
| `encoding/` | The encoding recipe shared with the app |
| `config.json`, `manifest.csv`, `requirements.txt` | Settings, file list and library versions |

---

## 20. Download Model, Scaler and Features

Script: `python/18_download_model_scaler_features.py`. It packs the deploy folder into one zip with the models, scalers, features, encoding recipe, manifest and `requirements.txt`. Library versions are pinned, because a model saved with one scikit-learn version can fail to load with another.

### Run the app locally

```
my_app/
  app.py
  aurelia_deploy/   <- models, scalers, features, encoding, config.json
```

```
pip install -r requirements.txt
streamlit run app.py
```

### Live app

**[Open the Streamlit app](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)**

| Page | What you can do |
|---|---|
| Home | See all five objectives, their confidence and decision |
| Sales and Channel Demand | Forecast tickets and revenue for a channel and month |
| Safety and Profit Margin | Score a flight for delay, incident and margin risk |
| Booking and Account Fraud | Score one booking or redemption, or upload a CSV |
| Churn and Satisfaction | Score a customer for churn and expected satisfaction |
| Route Expansion | See which destinations to launch first |
| Prediction log | Review and download every prediction made in the session |

Each form shows the most important inputs and fills the rest with typical training values. A warning appears when a model is not rated Strong.

---

## 21. Key Findings and Insights

Script: `python/19_key_findings_and_insights.py`. Every finding is tied to its evidence.

**Fraud**
- Reviewing the top **5%** of bookings catches **87%** of fraud, and the top 5% of redemptions catches **97%**.
- The high-risk band holds **88%** of fraud and is **17.6x** more likely to be fraud than average.
- The strongest signal is **accounts seen on the same device before**, which is how fraud rings show up. Failed 3-D Secure and account-takeover signals in the previous 48 hours follow.

**Demand**
- Tickets can be forecast to within about **12%** of actual demand. The App channel is the easiest (lowest error). Travel Agent is the hardest (47% error).
- Revenue is forecast to within about **63%**, so I use it for direction, not budgets.
- The strongest driver is last month's tickets (`tickets_lag1`).

**Safety and margin**
- Flagging the top 10% of flights catches **13%** of delays and **20%** of incidents, against 10% by random flagging.
- 24% of flights have their margin predicted within 5 points.

**Churn and satisfaction**
- Overall churn is **29.6%**. The high-risk band churns at **55.3%**.
- Three customer groups: a large low-activity group (17,058 customers), a frequent, higher-tier group with many delays (4,411) and a small business and corporate group with short tenure (1,782). **Segment 2 churns most (39.2%) and Segment 1 least (14.8%).**
- Average satisfaction is 5.3 out of 10. The model explains 63% of its variation.

**Routes**
- Five destinations are ranked "launch first": **Delhi, Madrid, Miami, Doha and Bangkok**.
- One candidate sits outside what the model learned from and is flagged for manual review.
- Margin ranges are wide, because only about 92 routes were available to learn from.

![Key findings](images/key_findings_chart.png)

---

## 22. Recommendations

Script: `python/20_recommendations.py`. Each recommendation has an owner, a timeframe and a priority, and low-confidence models get "pilot first" instead of a full rollout.

| # | Recommendation | Owner | When | Priority |
|---|---|---|---|---|
| 1 | Send the top 5% riskiest bookings and redemptions to manual review | Fraud operations | Now | High |
| 2 | Put extra buffers (spare aircraft or crew, tighter turnaround checks, earlier alerts) on High-risk flights only | Operations Control | 1 to 3 months | High for incidents |
| 3 | Review predicted loss-making flights before departure | Network Planning and Finance | 1 to 3 months | Medium |
| 4 | Publish the monthly channel forecast and hold a buffer on the weakest channel | Revenue Management | 0 to 30 days | Medium |
| 5 | Give each customer segment its own retention or upsell play, starting with the highest-churn segment | CRM and Marketing | 1 to 3 months | Pilot first |
| 6 | Own the strongest churn driver (tier and service recovery after disruption) and track it monthly | Customer Experience | 3 to 6 months | Pilot first |
| 7 | Validate the five "launch first" destinations on demand, cost and safety, and check out-of-range destinations by hand | Network Planning | 1 to 3 months | Medium |
| 8 | Replace the placeholder costs with real figures and re-run the impact step | Data science and Finance | Next | High |

![Recommendations](images/recommendations_chart.png)

---

## 23. Business Impact (Power BI)

Script: `python/21_business_impact.py`. The test data proves the models **rank** well. It cannot prove how customers or fraudsters **react**. So every money figure uses **placeholder costs and is labelled illustrative**, in three scenarios (Low, Base, High).

| Measure | Usual approach | Model-led |
|---|---|---|
| Fraud caught when reviewing the top 5% (bookings) | 5% | **87%** |
| Fraud caught when reviewing the top 5% (redemptions) | 5% | **97%** |
| Incidents caught when flagging the top 10% of flights | 10% | **20%** |
| Delays caught when flagging the top 10% of flights | 10% | **13%** |
| Revenue forecast error (WAPE) | 75% | **63%** |
| Ticket forecast error (WAPE) | 11% | 12% (no gain over the baseline) |

**Illustrative net benefit at the best review share (5%):** about **$669,000** for booking fraud and **$25,000** for redemption fraud in the base scenario. These depend on assumed costs (a missed booking fraud, a missed redemption, a review) and are **not savings forecasts**.

![Business impact chart](images/business_impact_chart.png)

### Power BI: Fraud Detection and Impact

![Power BI fraud detection](images/powerbi_4_fraud_detection.png)
![Power BI impact and conclusion](images/powerbi_8_impact_and_conclusion.png)

---

## 24. Conclusion (Power BI)

Five objectives, one pipeline, one app. The data was audited, cleaned and engineered in SQL Server, modelled in Python without test-data leakage, shown in Power BI and deployed in Streamlit.

- **Fraud and safety are the Go decisions.** Reviewing 5% of records catches 87% to 97% of fraud, and flagging 10% of flights catches twice as many incidents as random.
- **Demand, churn and routes are pilots.** They do not clear the Strong bar yet. Revenue forecasts beat the baseline, but ticket forecasts (about 12% error) only match it, churn is a ranking aid, and five destinations are shortlisted for analysts to validate.
- **Satisfaction is the strongest customer result.** R2 of 0.63 with almost no bias.
- **The numbers are honest.** Every money figure states its assumptions, and models that are weak are labelled weak.

**Limits**
- The data is synthetic, so results show the method works, not what a real airline will see.
- Results come from one held-out period. A full year or new routes can behave differently.
- Risk bands rank cases. They are not calibrated probabilities.
- Money figures use placeholder costs.
- Route expansion rests on about 92 routes, so it is a shortlist for analysts, not a final decision.
- Drivers show what the models use, not proven causes.

**Next steps:** replace placeholder costs with real ones, pilot each Go and Pilot decision against a holdout group, deploy with drift monitoring and scheduled retraining.

### The eight Power BI pages

**1. Executive Overview**
![Executive Overview](images/powerbi_1_executive_overview.png)

**2. Demand Forecast**
![Demand Forecast](images/powerbi_2_demand_forecast.png)

**3. Safety and Margin**
![Safety and Margin](images/powerbi_3_safety_and_margin.png)

**4. Fraud Detection**
![Fraud Detection](images/powerbi_4_fraud_detection.png)

**5. Churn and Satisfaction**
![Churn and Satisfaction](images/powerbi_5_churn_and_satisfaction.png)

**6. Route Expansion**
![Route Expansion](images/powerbi_6_route_expansion.png)

**7. Key Findings and Recommendations**
![Key Findings and Recommendations](images/powerbi_7_findings_and_recommendations.png)

**8. Business Impact and Conclusion**
![Business Impact and Conclusion](images/powerbi_8_impact_and_conclusion.png)

**Scorecard**

![Project scorecard](images/project_scorecard.png)

---

### Repository Structure

```
sql/        01 audit · 02 cleaning · 03 features (03b fraud tables) · 04 relationship table · 06 analytical base tables
python/     05 EDA · 06 load ABT · 07 encode · 08 X/y · 09 split · 10 scale
            11 train · 12 predict · 13 compare · 14 evaluate  (one set per objective, 1 to 5)
            15 business analysis · 16 ML objectives · 17 save · 18 package
            19 key findings · 20 recommendations · 21 business impact · 22 conclusion
powerbi/    Aurelia_Airways.pbip · Aurelia_Theme.json · Aurelia_PowerBI_Guide.md
streamlit/  app.py · requirements.txt
aurelia_deploy/  models · scalers · features · encoding · config.json
images/     charts used in this README
```

**Author:** Adewale Oshinukan
