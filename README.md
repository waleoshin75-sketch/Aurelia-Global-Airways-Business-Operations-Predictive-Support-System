# Aurelia Global Airways Business Operations Predictive Support System

### A Complete Predictive Support System that Forecasts Demand, Improves Safety & Margins, Prevents Fraud, Reduces Churn, and Powers Route Expansion.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)

**Live app:** https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/

**Tools:** SQL Server (SSMS, T-SQL) · Python (pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, pyodbc, SQLAlchemy, joblib) · Power BI · Streamlit

| Business objective | ML task | Confidence | Decision |
|---|---|---|---|
| Forecast sales and channel demand | Regression | Moderate | Pilot, then scale |
| Improve operational safety and profit margin | Classification + regression | Strong | Go |
| Detect booking and account fraud | Classification | Strong | Go |
| Reduce churn and raise satisfaction | Classification + regression + clustering | Moderate | Pilot, then scale |
| Expand to new routes and segment customers | Regression + clustering | Moderate | Pilot, then scale |

**Headline results (test data the models never saw)**
- Reviewing only the riskiest **5%** of bookings catches **87%** of fraud. For loyalty redemptions it is **97%**.
- Contacting the riskiest **20%** of customers reaches **33%** of the customers who will leave. The high-risk band churns at **55.3%** against 29.6% overall.
- Satisfaction is predicted with R² of **0.63** and almost no bias.
- Revenue forecast error is **63%** (WAPE) against **75%** for the baseline. Ticket forecast error is about **12%**, no better than the simple baseline.
- Five destinations are ranked "launch first": **Delhi, Madrid, Miami, Doha and Bangkok**.
- **9 of 11** models beat their baseline. **2 Go, 3 Pilot.**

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
18. [Business Analysis](#18-business-analysis) (includes [18.1 Machine Learning Objectives](#181-machine-learning-objectives))
19. [Save Model, Scaler and Features](#19-save-model-scaler-and-features)
20. [Download Model, Scaler and Features](#20-download-model-scaler-and-features)
21. [Key Findings and Insights](#21-key-findings-and-insights)
22. [Recommendations](#22-recommendations)
23. [Business Impact (Power BI)](#23-business-impact-power-bi)
24. [Conclusion (Power BI)](#24-conclusion-power-bi)

---

## 1. Project Overview

Aurelia Global Airways is a fictional international airline: 18 served airports across six regions, a 42-aircraft fleet, six sales channels and a loyalty programme. Its data lives in 15 messy tables. This project turns that data into a working decision tool.

**Five business questions, five models**

| # | Business objective | ML task | Target | One row is a | App page |
|---|---|---|---|---|---|
| 1 | Forecast sales and channel demand | Regression | `tickets`, `revenue_usd` | month x channel | Sales and Channel Demand |
| 2 | Improve operational safety and profit margin | Classification + regression | `is_delayed_15`, `incident_flag`, `net_profit_margin` | flight | Safety and Profit Margin |
| 3 | Detect booking and account fraud | Classification | `is_fraud` | booking or redemption | Booking and Account Fraud |
| 4 | Reduce churn and raise satisfaction | Classification + regression + clustering | `churned`, `overall_satisfaction`, segment | customer or survey | Churn and Satisfaction |
| 5 | Expand to new routes, segment customers | Regression + clustering | `avg_net_profit_margin`, `incident_rate` | route | Route Expansion |

**Who does what**
- **SQL Server:** audit, clean, engineer features, build relationships, build the analytical base tables.
- **Python:** EDA, encoding, splitting, scaling, training, prediction, evaluation, business analysis, saving models. It also writes the `bi_*` result tables back to SQL Server.
- **Power BI:** an eight-page dashboard built on the `bi_*` tables.
- **Streamlit:** the prediction app. Single prediction forms, batch CSV scoring and a prediction log.

**The workflow (24 steps)**

```
Raw tables -> Audit -> Clean -> Features -> Relationships -> EDA -> ABT
-> Encode -> X/y -> Split -> Scale -> Train -> Predict -> Compare -> Evaluate
-> Business analysis -> Save -> Download -> Findings -> Recommendations -> Impact -> Conclusion
```

**Rules I set for myself**
- No test data touches any training decision. Everything is fitted on train only.
- Columns that leak the answer are removed before modelling.
- Only classification, regression and clustering are used.
- A model is only recommended if it beats a simple baseline. Weak models are labelled weak.
- Every money figure uses placeholder costs and is labelled illustrative.

---

## 2. Dataset Overview

Fifteen tables, **929,306 raw rows**. The data is synthetic and deliberately dirty: **321 data quality issues** were planted across the tables (listed in `_dirty_issue_log.csv`), so cleaning is real work, not a formality. Period: **1 Jan 2022 to 31 Dec 2024**, plus a flight schedule to 31 Mar 2025.

| Table | Type | Raw rows | What a row is |
|---|---|---|---|
| `bookings` | fact | 320,448 | a passenger ticket |
| `payments` | fact | 340,712 | a payment attempt |
| `digital_account_events` | fact | 104,735 | a login or account event |
| `feedback` | fact | 52,144 | a survey response |
| `customers` | dimension | 31,827 | a customer |
| `route_search_demand` | fact | 22,308 | weekly searches for a route |
| `fx_rates` | reference | 21,257 | a daily exchange rate |
| `support_tickets` | fact | 16,308 | a complaint or request |
| `loyalty_redemptions` | fact | 15,024 | a points redemption |
| `flights` | fact | 1,759 | a flight |
| `channel_performance` | fact | 1,437 | a month x channel marketing row |
| `maintenance_logs` | fact | 1,180 | a maintenance job |
| `routes` | dimension | 95 | a directional route |
| `aircraft` | dimension | 42 | an aircraft |
| `airports` | dimension | 30 | an airport (18 served, 12 candidates) |

**After cleaning and feature engineering** (one modelling table per task, in schema `abt`)

| Analytical base table | Objective | Target |
|---|---|---|
| `abt.Channel_Demand` | 1 | `tickets`, `revenue_usd` |
| `abt.Flight_Safety` | 2 | `is_delayed_15`, `incident_flag`, `net_profit_margin` |
| `abt.Booking_Fraud` | 3 | `is_fraud` (3.26% of labelled bookings) |
| `abt.Redemption_Fraud` | 3 | `is_fraud` (3.96% of labelled redemptions) |
| `abt.Customer_Churn` | 4 | `churned` (29.6%) |
| `abt.Customer_Satisfaction` | 4 | `overall_satisfaction` (average 5.3 of 10) |
| `abt.Route_Training` | 5 | `avg_net_profit_margin`, `incident_rate` |
| `abt.Route_Candidates` | 5 | none (unserved airports to score) |

Observation cutoff for churn features: **30 June 2024**. Row counts of every ABT are stored in `abt.ABT_Summary`.

---

## 3. Data Dictionary

Key columns by table. Columns marked **target** are what the models predict. Columns marked **leakage** hold information from after the outcome, so they are never used as features.

| Table | Key columns | Notes |
|---|---|---|
| `customers` | `customer_id`, `gender`, `date_of_birth`, `home_country`, `signup_date`, `signup_channel`, `loyalty_tier`, `loyalty_points`, `preferred_cabin`, `email_verified`, `phone_verified` | Customer profile |
| `airports` | `iata`, `region`, `population_m`, `gdp_per_capita_k`, `tourism_index`, `business_index`, `safety_rating`, `weather_risk`, `runway_length_m`, `served`, `is_hub` | `served = 0` marks the 12 expansion candidates |
| `routes` | `route_id`, `origin`, `destination`, `distance_km`, `route_type`, `base_fare_usd`, `competitor_count` | Route master |
| `aircraft` | `aircraft_id`, `model`, `seats`, `min_turnaround_minutes`, `maintenance_interval_days`, `age_years` | Safety limits live here |
| `flights` | `flight_id`, `route_id`, `aircraft_id`, `scheduled_departure`, `status`, `weather_severity`, `scheduled_turnaround_min`, `crew_duty_hours`, `crew_duty_limit_hours`, `last_maintenance_date`, `fuel_price_index` | Pre-flight conditions |
| | `incident_flag`, `arr_delay_min`, `net_profit_margin` (derived) | **targets** (safety, delay, margin) |
| | `delay_cause`, `dep_delay_min`, revenue and cost columns | **leakage** for the flight targets, excluded |
| `bookings` | `booking_id`, `customer_id`, `flight_id`, `booking_ts`, `sales_channel`, `fare_class`, `fare_amount_local`, `currency`, `payment_method`, `device_id`, `ip_country`, `billing_country`, `payment_attempts`, `booking_status` | Ticket level |
| | `confirmed_fraud` | **target** (fraud). Empty for the last 45 days |
| | `rule_engine_action`, `rule_engine_score` | **baseline only**, never a feature |
| `payments` | `payment_id`, `booking_id`, `attempt_no`, `method`, `status`, `processor_code`, `card_bin_country`, `three_ds_passed` | Payment attempts. `Chargeback` status is **leakage** |
| `loyalty_redemptions` | `redemption_id`, `customer_id`, `redemption_ts`, `redemption_type`, `points_redeemed`, `points_balance_before`, `value_usd`, `device_id`, `ip_country` | Points redemptions |
| | `confirmed_fraud` | **target** (fraud) |
| `digital_account_events` | `event_id`, `customer_id`, `event_ts`, `event_type`, `device_id`, `ip_country`, `success` | Account takeover signals |
| `feedback` | `feedback_id`, `booking_id`, `survey_date`, `nps_score`, inflight ratings (seat, food, entertainment, crew, cleanliness, punctuality), `safety_concern_reported` | Survey |
| | `overall_satisfaction` | **target** (satisfaction, 1 to 10) |
| `support_tickets` | `ticket_id`, `customer_id`, `created_at`, `category`, `priority`, `status`, `resolution_hours`, `csat` | Complaints |
| `channel_performance` | `month`, `channel`, `market_region`, `sessions`, `marketing_spend_usd`, `commission_rate_pct`, `promo_active` | Tickets and revenue are derived from `bookings` |
| `route_search_demand` | `week_start`, `origin`, `destination`, `web_searches`, `app_searches`, `ota_searches`, `avg_quoted_fare_usd` | Demand for served and candidate routes |
| `maintenance_logs` | `aircraft_id`, `due_date`, `maintenance_date`, `maintenance_type`, `findings_severity` | Overdue days = date done minus due date |
| `fx_rates` | `rate_date`, `currency`, `usd_rate` | Converts local fares to USD on the booking date |

The full column-by-column dictionary is in [`Aurelia_Business_Objectives_and_Data_Dictionary.md`](Aurelia_Business_Objectives_and_Data_Dictionary.md). The dictionary of the analytical base tables is stored in SQL Server as `abt.Column_Dictionary`, with every column tagged `id`, `target`, `feature`, `date`, `baseline_only`, `leakage_risk`, `weight` or `split_hint`.

---

## 4. Data Quality Audit

Script: `sql/01_data_quality_audit_star_schema.sql`. It is **read-only** on the data. It finds the `Dim_*` and `Fact_*` tables, columns, types and keys from the system catalog and writes every finding into audit tables:

| Output table | What it holds |
|---|---|
| `dq_audit_results` | One row per check: issue rows, total rows, issue %, severity |
| `dq_column_profile` | Rows, nulls, distinct values, min and max for every column |
| `dq_numeric_profile` | Min, median, P99, max and mean for every numeric column |
| `dq_category_values` | Value counts for low-cardinality columns |
| `dq_row_counts` | Rows per table |

**What it checks, on every table**
- Exact duplicate rows and duplicate business keys
- Missing or blank values, and placeholder text (`N/A`, `-`, `?`)
- Dates in mixed formats and impossible dates
- Numbers stored as text, with units or currency symbols
- Negative or zero values where they should not exist
- Extreme outliers (above 3 x the 99th percentile)
- Orphan keys (a child row pointing to a parent that does not exist)
- Spelling, case and spacing variants in category columns
- Business-rule breaks (taxes above fare, delays, capacity, profit, ratings, coordinates, e-mail format)

**What was planted in the raw files: 321 issues** (from `_dirty_issue_log.csv`)

| Issue family | Count |
|---|---|
| Missing values in mixed forms (blank, `N/A`, `NULL`, `-`, `unknown`, `?`) | 62 |
| Extreme outliers (x10, x100, x1000) | 45 |
| Category spelling, case and country variants | 40 |
| Negative or zero amounts | 38 |
| Dates in mixed formats, placeholders, impossible birth dates | 38 |
| Numbers stored as text (symbols, commas, units) | 33 |
| Exact and near-duplicate rows | 26 |
| Inconsistent ID formats | 15 |
| Booleans in 7 different encodings | 10 |
| Orphan keys | 9 |
| Flipped labels | 3 |
| Malformed e-mail and phone | 2 |

### 4.1 Audit code (excerpt)

Orphan keys, one check per foreign key:

```sql
SELECT 'Referential integrity', '{t}', '{c}', 'Orphan key: value not found in {p}.{pc}',
       COUNT_BIG(CASE WHEN c.{cq} IS NOT NULL AND p.k IS NULL THEN 1 END), COUNT_BIG(*)
FROM {s} c LEFT JOIN (SELECT DISTINCT {pcq} AS k FROM {ps}) p ON p.k = c.{cq};
```

Negative values where negatives are not expected, and business rules:

```sql
SELECT 'Numeric quality', '{t}', '{c}', 'Negative value where negatives are not expected',
       COUNT_BIG(CASE WHEN {q} < 0 THEN 1 END), COUNT_BIG(*) FROM {s};

('Fact_Booking', 'Fare zero or negative',     'fare_usd <= 0'),
('Fact_Payment', 'Payment amount zero or negative', 'amount_usd <= 0 OR amount_local <= 0'),
('Fact_Maintenance', 'Duration zero or negative',    'duration_hours <= 0')
```

---

## 5. Data Cleaning and Error Checking

Script: `sql/02_data_cleaning.sql`. It reads `dq_audit_results` and **only fixes the problems the audit found**. Nothing disappears silently:
- The first run copies every table to schema `bkp`, so the original is always there.
- `dq_audit_before` keeps the audit from before cleaning.
- `dq_cleaning_log` records the rows changed by every step.

**Decisions, in the order applied**

| Step | Problem | Fix |
|---|---|---|
| 1 | Leading and trailing spaces | Trimmed |
| 2 | Blank text and placeholders (`N/A`, `NULL`, `?`) | Set to NULL |
| 3 | Spelling and case variants | Mapped to the most frequent spelling |
| 4 | Whole-row duplicates and duplicate business keys | Kept the first row, deleted the rest |
| 5 | Impossible dates | Set to NULL |
| 6 | Negatives where they cannot exist | Absolute value |
| 7 | Extreme outliers (above 3 x P99) | Replaced with the column median |
| 8 | Business-rule breaks | Recomputed, capped or set to NULL |
| 9 | Orphan foreign keys | Pointed to an unknown member (-1) or NULL |

**Missing values are left as NULL on purpose.** Imputing before the train/test split would leak information, so imputation happens later in Python, on train only.

### 5.1 Cleaning code (excerpt)

Spelling variants mapped to the most frequent spelling:

```sql
;WITH g AS (SELECT norm = UPPER(LTRIM(RTRIM({col}))), v = {col}, n = COUNT(*) FROM {table} GROUP BY UPPER(LTRIM(RTRIM({col}))), {col}),
      r AS (SELECT norm, v, rk = ROW_NUMBER() OVER (PARTITION BY norm ORDER BY n DESC, v) FROM g)
UPDATE t SET t.{col} = r.v
FROM {table} t JOIN r ON r.norm = UPPER(LTRIM(RTRIM(t.{col}))) AND r.rk = 1;
```

Duplicate business keys, keep one row:

```sql
;WITH x AS (
    SELECT rn = ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY {pk})
    FROM {table} WHERE {key_not_null})
DELETE FROM x WHERE rn > 1;
```

Extreme outliers replaced with the median, driven by the audit's own percentile profile:

```sql
UPDATE t SET t.{col} = ROUND(p.median_v, {r})
FROM {table} t
CROSS JOIN (SELECT median_v, p99_v FROM dbo.dq_numeric_profile
            WHERE table_name = '{t}' AND column_name = '{c}') p
WHERE p.p99_v > 0 AND t.{col} > 3 * p.p99_v;
```

Business rule example:

```sql
UPDATE Fact_Booking SET tax_usd = ROUND(0.13 * fare_usd, 2) WHERE tax_usd > fare_usd;
```

---

## 6. Feature Engineering

Script: `sql/03_feature_engineering.sql` (plus `03b_fraud_feature_tables.sql`, which rebuilds only the two fraud tables). It builds nine feature tables in schema `feat`, one for each grain the models need. Everything is rebuilt on every run.

| Table | One row per | Feeds |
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

**What the features describe**
- **Safety buffers:** `maintenance_overdue_ratio` (days since last check divided by the allowed interval), `turnaround_buffer` (scheduled minus minimum turnaround), `crew_duty_ratio`, weather severity, airport safety rating.
- **Fraud at booking time:** account age, lead time, night booking, IP versus billing country, payment attempts, 3-D Secure failures, accounts seen on the same device, failed logins, password reset, e-mail change and MFA disabled in the previous 24 to 48 hours.
- **Churn:** bookings in the last 3, 6 and 12 months, recency, tenure, spend, channel and cabin mix, delayed or cancelled flights, safety incidents, inflight ratings, tickets and CSAT.
- **Demand:** lags and rolling means, month and season, promo flag, sessions, marketing spend, commission rate.
- **Routes:** safety rating, weather risk, population, GDP, tourism and business indices, distance, search demand.

**Leakage rules**
- Churn features use only data on or before **2024-06-30**. The label uses bookings after that date.
- Fraud features use only what is known at booking or redemption time. The legacy rule engine columns are kept as `baseline_*` and never used as inputs.
- Flight history features use only flights that had already landed.
- Demand lags use only earlier months.
- Outcome columns (delay minutes, revenue, costs) are never features for the model that predicts them.

**Checks run:** one row per ID, row counts match the cleaned tables, and the churn rate is printed to confirm the label.

### 6.1 Feature engineering code (excerpt)

Churn features and label (data up to the cutoff, label from what happens after):

```sql
DECLARE @cutoff DATE = '2024-06-30', @end DATE = '2024-12-31';

n_bookings_12m = SUM(CASE WHEN b.booking_date > DATEADD(MONTH, -12, @cutoff) THEN 1 ELSE 0 END),
recency_days   = DATEDIFF(DAY, p.last_booking_date, @cutoff),
tenure_days    = DATEDIFF(DAY, c.signup_date, @cutoff),
bookings_per_year = p.n_bookings_total / NULLIF(DATEDIFF(DAY, p.first_booking_date, @cutoff) / 365.0, 0),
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

Script: `sql/04_relationship_table.sql`. It finds every link between the dimension and fact tables and builds a star schema.

- Finds links from declared foreign keys, matching key names, airport codes and currency codes. Nothing is hard-coded to column names.
- Builds `dbo.Relationship_Table`: one row per link, with cardinality, child rows, **orphan rows** and a Power BI active flag.
- Builds `dbo.Star_Schema_Tables` (role, grain, rows, primary key) and `dbo.vw_PowerBI_Relationships` for the Power BI model view.
- Can create real `FOREIGN KEY` constraints, so SSMS diagrams and Power BI pick up the star schema.
- Safe to re-run.

**Star schema**

![Star schema](images/star_schema.png)

### 7.1 Relationship code (excerpt)

Orphan count for every relationship, calculated in a loop:

```sql
SET @sql = N'UPDATE dbo.Relationship_Table SET '
  + N'orphan_rows = (SELECT COUNT_BIG(*) FROM ' + @c + N' c WHERE c.' + @ccol + N' IS NOT NULL '
  + N'AND NOT EXISTS (SELECT 1 FROM ' + @p + N' p WHERE p.' + @pcol + N' = c.' + @ccol + N')) '
  + N'WHERE relationship_id = ' + CAST(@id AS NVARCHAR(10));
EXEC sp_executesql @sql;
```

---

## 8. Exploratory Data Analysis

Script: `python/05_exploratory_data_analysis.py`. It reads the `feat.*` tables, changes nothing in the data, and saves every chart. Eight datasets are profiled, one per modelling table. Each gets missing values, target balance, distributions, categories against target, correlation with target, a heatmap and top features by class.

**What the data showed before any model**

| Signal | Finding |
|---|---|
| Fraud rate | Bookings **3.26%**, redemptions **3.96%**. Rare, so accuracy would be misleading |
| Churn rate | **29.6%**. Balanced enough to use PR AUC and lift directly |
| Satisfaction | Average **5.3** of 10, spread about 1.5 points |
| Strongest fraud signal | Accounts seen on the same device before (fraud rings) |

**What I did about it**
- Fraud models are judged on **PR AUC and recall at a fixed review share**, not accuracy.
- Missing values are imputed on train only, and missing flags are kept as features.
- Skewed money and count columns get robust scaling (step 13).

### 8.1 EDA code (excerpt)

Every column is given a role before any chart is drawn:

```python
def classify_columns(df, targets):
    roles = {}
    n = len(df)
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        lc = c.lower()
        if c in targets:
            roles[c] = "target"
        elif pd.api.types.is_datetime64_any_dtype(s):
            roles[c] = "date"
        elif lc == "id" or lc.endswith("_id") or lc.endswith("_key") or lc.endswith("_code") and nun > 0.5 * n:
            roles[c] = "id"
        elif pd.api.types.is_numeric_dtype(s):
            roles[c] = "flag" if nun <= 2 else ("category_num" if nun <= 10 else "numeric")
        else:
            roles[c] = "id" if (nun > 0.5 * n and nun > 50) else ("category" if nun <= 30 else "text_high_card")
    return roles
```

### 8.2 EDA charts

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

**Flight safety and margin: incident flag**

![Target distribution](images/eda_Flight_Safety_incident_flag_02_target_distribution.png)
![Correlation with target](images/eda_Flight_Safety_incident_flag_05_correlation_with_target.png)
![Top features by class](images/eda_Flight_Safety_incident_flag_07_top_features_by_class.png)

**Flight safety and margin: net profit margin**

![Target distribution](images/eda_Flight_Safety_net_profit_margin_02_target_distribution.png)
![Correlation with target](images/eda_Flight_Safety_net_profit_margin_05_correlation_with_target.png)

**Channel demand: tickets**

![Target distribution](images/eda_Channel_Demand_tickets_02_target_distribution.png)
![Correlation with target](images/eda_Channel_Demand_tickets_05_correlation_with_target.png)
![Monthly trend](images/eda_Channel_Demand_tickets_08_monthly_trend.png)

**Route profile: margin**

![Target distribution](images/eda_Route_Profile_avg_net_profit_margin_02_target_distribution.png)
![Correlation with target](images/eda_Route_Profile_avg_net_profit_margin_05_correlation_with_target.png)

---

## 9. Analytical Base Table (SQL build and Python load)

**SQL build:** `sql/06_analytical_base_table.sql` creates eight modelling tables in schema `abt` from the feature tables (see section 2 for the list). It also creates three documentation tables:
- `abt.ABT_Summary`: rows, duplicate keys, train and test sizes
- `abt.Column_Dictionary`: every column with its role, type, null % and distinct count
- `abt.Target_Summary`: target balance (rate for flags, mean, min and max for numbers)

**What the ABT does that the feature tables do not**
- Keeps only usable rows (labelled bookings, completed flights, served routes).
- Removes outcome columns that would leak the answer (delay minutes, revenue, cost, load factor, status).
- Adds a time split hint: oldest 80% train, newest 20% test. For demand, the fixed cut is October 2024.
- Nothing is imputed, encoded or scaled here.

**Python load:** `python/06b_load_abt_python.py` reads every ABT from SQL Server, fixes data types (SQL decimals to floats, dates to dates), checks the rows and targets, and keeps copies so later steps do not need the database. `06c_diagnose_abt.py` explains any empty table.

### 9.1 ABT and load code (excerpt)

Time split hint built in SQL:

```sql
time_split_hint = CASE WHEN {time_col} IS NULL OR CAST({time_col} AS DATE) <= @cut THEN 'train' ELSE 'test' END
```

Type fixing in Python:

```python
def fix_types(df):
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].dropna()
            if s.empty:
                continue
            v = s.iloc[0]
            if isinstance(v, decimal.Decimal):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            elif isinstance(v, (datetime.date, datetime.datetime)):
                df[c] = pd.to_datetime(df[c], errors="coerce")
        elif df[c].dtype == bool:
            df[c] = df[c].astype(int)
    return df
```

---

## 10. Encode Categorical Columns

Script: `python/07_encode_categorical_columns.py`.

| Column kind | Encoding | Naming |
|---|---|---|
| Ordered (loyalty tier, fare class, preferred cabin, priority) | Ordinal | `col_ord` |
| Two levels | Binary | `col_bin` |
| Unordered, few levels (channel, payment method, country) | One-hot. The most common level is the baseline and is dropped. Rare levels are grouped as `Other` | `col__level` |
| Many levels | Frequency encoding | `col_freq` |

- Missing text becomes its own level, `Missing`.
- Unseen values at prediction time fall back to the baseline.
- No target is used, so there is no leakage.
- The recipe is saved (`encoding/_spec.pkl`). The Streamlit app reuses the exact same recipe, so a new customer is encoded like the training data.

### 10.1 Encoding code (excerpt)

```python
def fit_column(s, col):
    n = s.notna().sum()
    sn = _norm(s).dropna()
    levels = sorted(sn.unique().tolist())
    if len(levels) <= 1:
        return dict(method="drop", reason="constant or empty")
    if col in ORDINALS:
        order = {v: i for i, v in enumerate(ORDINALS[col])}
        low = sn.str.lower().map(lambda v: next((k for k in order if v == k or v.startswith(k)), None))
        if low.notna().mean() >= 0.9:
            return dict(method="ordinal", mapping=order)
    if len(levels) == 2:
        ranked = sorted(levels, key=lambda v: (str(v).lower() not in ("no", "false", "n", "0", "none"), str(v)))
        return dict(method="binary", mapping={ranked[0]: 0, ranked[1]: 1})
    if len(levels) <= MAX_ONEHOT:
        share = _norm(s).fillna("Missing").value_counts(normalize=True)
        keep = share[share * 100 >= RARE_PCT].index.tolist()          # first = baseline
        return dict(method="onehot", levels=keep, has_other=len(keep) < len(share))
    return dict(method="frequency", mapping=(sn.value_counts() / max(n, 1)).to_dict())
```

---

## 11. Separate X and Y

Script: `python/08_separate_x_and_y.py`. Each task gets its own features (X) and target (y). IDs, dates, baseline columns and anything tagged `leakage_risk` are kept out of X.

| Task | y | Excluded from X |
|---|---|---|
| Demand_Tickets, Demand_Revenue | `tickets`, `revenue_usd` | The other target, IDs |
| Flight_Delay, Flight_Incident, Flight_Margin | `is_delayed_15`, `incident_flag`, `net_profit_margin` | Actual delay, revenue and cost columns |
| Booking_Fraud, Redemption_Fraud | `is_fraud` | `confirmed_fraud`, chargeback status, rule engine columns |
| Customer_Churn | `churned` | IDs, dates |
| Customer_Satisfaction | `overall_satisfaction` | IDs, dates |
| Customer_Segmentation | none | Both targets |
| Route_Margin, Route_Incident | `avg_net_profit_margin`, `incident_rate` | IDs, outcome columns |

The script also drops constant columns and prints a **leakage warning** if any single feature correlates with the target above a set limit.

### 11.1 Separate X and Y code (excerpt)

```python
def build_task(name, abt, target, kind):
    df, roles = enc_data[abt], enc_roles[abt]
    feats = [c for c in roles["features"] if c in df.columns]
    # hard guarantee: nothing that must stay out of the model gets in
    banned = set(roles["ids"] + roles["dates"] + roles["targets"] + roles["baseline_only"]
                 + roles["leakage_risk"] + roles["split_hint"] + roles["weight"])
    feats = [c for c in feats if c not in banned]

    keep = df[target].notna() if target else pd.Series(True, index=df.index)
    d = df.loc[keep]
    X = d[feats].replace([np.inf, -np.inf], np.nan).astype(float)
    const = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=const)
    y = d[target].astype(int) if kind == "classification" else d[target].astype(float)
    c = X.apply(lambda col: col.corr(y) if col.notna().sum() > 30 else np.nan).abs()
    leaks = c[c > LEAK_CORR].index.tolist()        # LEAKAGE WARNING if any
```

---

## 12. Train Test Split

Script: `python/09_train_test_split.py`. The split matches how each model is used.

| Task | Split | Why |
|---|---|---|
| Demand, flights, booking fraud, redemption fraud | **Time-based**: oldest rows train, newest 20% test (demand test = Oct to Dec 2024) | A model must predict the future from the past, so a random split would leak |
| Churn | Random 80/20, **stratified on churn** | Both sets keep the same churn rate. **4,651** test customers |
| Satisfaction, segmentation, routes | Random 80/20 | **10,114** test surveys |
| Unserved route candidates | Never split | They are the list the final route model scores |

Fraud labels are empty for the last 45 days (chargeback window), so only labelled rows are used.

### 12.1 Split code (excerpt)

```python
def split_task(name, t):
    X, y = t["X"], t["y"]
    kind, w, meta, hint = t["kind"], t["weight"], t["meta"], t["split_hint"]
    if hint is not None and name not in FORCE_RANDOM:
        mode = "time (oldest -> train, newest -> test)"
        is_train = (hint.loc[X.index] == "train").values
    if hint is None or name in FORCE_RANDOM:
        idx = np.arange(len(X))
        strat = y if (kind == "classification" and y.nunique() > 1 and y.value_counts().min() >= 2) else None
        tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=strat)
        is_train = np.zeros(len(X), dtype=bool); is_train[tr] = True
        mode = "random 80/20" + (", stratified" if strat is not None else "")
    tr_i, te_i = X.index[is_train], X.index[~is_train]
    return dict(X_train=X.loc[tr_i], X_test=X.loc[te_i], y_train=y.loc[tr_i], y_test=y.loc[te_i], mode=mode), mode
```

---

## 13. Feature Scaling of Numerical Columns

Script: `python/10_feature_scaling.py`. **Everything is fitted on train only**, then applied to test. Each task gets one scikit-learn `ColumnTransformer` with four branches:

| Branch | Columns | Treatment |
|---|---|---|
| `std` | Well-behaved numeric columns | Median imputation, then `StandardScaler` |
| `robust` | Skewed columns (money, counts) | Median imputation, then `RobustScaler` |
| `flag` | 0/1 columns | Most-frequent imputation, left unscaled |
| `miss` | Columns with enough missing values | Missing-value indicator column added |

The fitted preprocessor is saved per task and reused by the app.

### 13.1 Scaling code (excerpt)

```python
def build_prep(Xtr):
    flag, std, robust = group_columns(Xtr)          # flag: 0/1, robust: |skew| above the limit, std: the rest
    miss = [c for c in Xtr.columns if 100 * Xtr[c].isna().mean() >= MISSING_FLAG]
    parts = []
    if std:
        parts.append(("std", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), std))
    if robust:
        parts.append(("robust", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), robust))
    if flag:
        parts.append(("flag", SimpleImputer(strategy="most_frequent"), flag))
    if miss:
        parts.append(("miss", MissingIndicator(features="all"), miss))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    ct.fit(Xtr)                                     # train only
    return ct, dict(flag=flag, std=std, robust=robust, miss=miss)
```

---

## 14. Train Model

Scripts: `python/11_train_model_obj1..5_*.py`. Every task trains several candidates and is compared with a **simple baseline**.

| Task type | Candidates | Baseline to beat |
|---|---|---|
| Classification | Logistic Regression, Random Forest, Gradient Boosting, XGBoost | A rule the business would use today (route history, days since last booking, the legacy fraud rules) |
| Regression | Ridge, Random Forest, Gradient Boosting, XGBoost | Train mean, or last-period forecast |
| Segmentation | K-Means and Gaussian Mixture, 3 to 7 groups | Silhouette, Davies-Bouldin and stability checks |

- The winner is chosen by **cross-validation on training data only**, then scored once on the test set.
- Time-ordered tasks use time-ordered folds, customer tasks use customer-grouped folds, and fraud uses class weights.
- Rare fraud is tuned on **recall at a 5% review share**, which is what the business can actually afford to review.

### 14.1 Training code (excerpt)

Candidate models for the fraud task, with class weights for imbalance:

```python
def candidates(pos_weight):
    c = {"Logistic Regression": (LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1]}),
         "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"),
                           {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]}),
         "Gradient Boosting": (hgb(), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})}
    from xgboost import XGBClassifier
    c["XGBoost"] = (XGBClassifier(random_state=SEED, n_jobs=-1, verbosity=0, eval_metric="logloss", scale_pos_weight=pos_weight),
                    {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
    return c
```

The metric the model is tuned on:

```python
def recall_at_share(y, p, share=REVIEW_SHARE):
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(round(share * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum()) if y.sum() else np.nan
```

---

## 15. Predict x_test

Scripts: `python/12_predict_x_test_obj1..5_*.py`. Each loads the saved models and predicts the test set only.

- Fraud and churn: a probability for every record, plus a **risk band** (High, Medium, Low).
- Satisfaction and margin: a predicted score.
- Segmentation: a segment for each customer.
- Route candidates: scored with the route model into an expansion ranking.
- No scores are calculated here. Predictions are written to `bi_obj*_predictions` tables for Power BI.

### 15.1 Prediction code (excerpt)

```python
def risk_bands(score):
    """High = top 5% scores, Medium = next 15%, Low = rest. Ranking only, no labels."""
    r = pd.Series(score).rank(pct=True, ascending=False, method="first").values
    return np.where(r <= HIGH_SHARE, "High", np.where(r <= HIGH_SHARE + MEDIUM_SHARE, "Medium", "Low"))
```

### 15.2 Prediction charts

![Objective 1](images/obj1_test_predictions.png)
![Objective 2](images/obj2_test_predictions.png)
![Objective 3](images/obj3_test_predictions.png)
![Objective 4](images/obj4_test_predictions.png)
![Objective 5](images/obj5_test_predictions.png)
![Objective 5 expansion ranking](images/obj5_expansion_ranking.png)

---

## 16. Compare X and Y

Scripts: `python/13_compare_features_and_target_obj1..5_*.py`.

- **Target:** actual against predicted, and outcome rates by risk band.
- **Features:** which features drive each model, using **permutation importance on the test set** next to the model's own importance and correlations. A driver is only trusted when the methods agree.
- **Flag effects:** outcome with a safety buffer or fraud signal ON versus OFF.

### 16.1 Compare code (excerpt)

```python
pi = permutation_importance(m["best_model"], Xp, yp, scoring="average_precision",
                            n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
d = pd.DataFrame({"task": task, "feature": feats, "perm_importance": pi.importances_mean,
                  "perm_importance_sd": pi.importances_std,
                  "native_importance": native_importance(m["best_model"], feats).values,
                  "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
pos = d["perm_importance"].clip(lower=0)
d["importance_share_pct"] = (100 * pos / pos.sum()).round(2)
d = d.sort_values("perm_importance", ascending=False).reset_index(drop=True)
```

### 16.2 Compare charts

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

Scripts: `python/14_evaluate_model_obj1..5_*.py`. Every model is scored on the test data and compared with its baseline. Results below are on the test set.

| Task | Metrics | Result |
|---|---|---|
| Demand_Tickets | WAPE, bias | WAPE **11.6%**, bias 2.3%. No better than the baseline (about 11%), so it adds little over the simple forecast |
| Demand_Revenue | WAPE | WAPE **62.6%** against 75% for the baseline. Better, but revenue is hard to forecast by channel |
| Flight_Delay | ROC AUC, PR AUC | Logistic Regression: ROC AUC 0.56, PR AUC 0.60 against 0.46 and 0.52 for the route-history baseline |
| Flight_Incident | ROC AUC, PR AUC | Random Forest: PR AUC 0.11 against 0.07 for the baseline. Rare events, modest signal |
| Booking_Fraud | PR AUC, recall at 5% review | Top 5% reviewed catches **87%** of fraud, with 57% precision |
| Redemption_Fraud | PR AUC, recall at 5% review | Top 5% reviewed catches **97%** of fraud, with 76.9% precision |
| Customer_Churn | ROC AUC, PR AUC, lift | XGBoost: ROC AUC 0.686, PR AUC 0.457 (1.54x the churn rate) against 0.424 for the days-since-last-booking baseline |
| Customer_Satisfaction | RMSE, MAE, R² | XGBoost: RMSE **0.906** against 1.489 for the baseline, R² **0.63**, bias 0.004 |
| Customer_Segmentation | Silhouette, Davies-Bouldin, churn spread | Gaussian Mixture, 3 groups: silhouette 0.332, churn from 15.6% to 42.2% |

**Churn checks (honest version):** PR AUC beats the baseline by 8% and the high-risk band churns at 1.9x the average. But ROC AUC (0.686) and recall in the top 20% (33%) miss my own bars of 0.70 and 40%. Churn is a **ranking aid, not an automatic decision**.

### 17.1 Evaluation code (excerpt)

```python
def scores(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    base = y.mean()
    ap = average_precision_score(y, p)
    k = max(1, int(round(REVIEW_SHARE * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return dict(base_rate=float(base), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(ap), lift=float(ap / base),
                recall_at_5pct=recall_at(y, p, REVIEW_SHARE), precision_at_5pct=float(y[top].mean()),
                brier=float(brier_score_loss(y, np.clip(p, 0, 1))), n=int(len(y)), fraud_cases=int(y.sum()))
```

### 17.2 Evaluation charts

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

Script: `python/15_business_analysis.py`. It reads the `bi_obj*` tables, turns predictions into decisions, and writes the `bi_ba_*` tables for Power BI.

**Fraud: how big should the review team be?**

| Review the riskiest | Booking fraud caught | Redemption fraud caught |
|---|---|---|
| **5%** | **87%** | **97%** |

A small queue is enough, because fraud follows clear patterns (shared devices, account-takeover signals, night activity).

**Churn: who to contact first** (4,651 test customers, 1,377 churners)

| Contact the riskiest | Customers | Churners reached | Precision |
|---|---|---|---|
| 5% | 233 | 142 | 60.9% |
| 10% | 465 | 257 | 55.3% |
| **20%** | **930** | **455** | **48.9%** |
| 30% | 1,395 | 650 | 46.6% |
| 40% | 1,860 | 806 | 43.3% |

Random contact would reach about 30% of churners at the 30% mark. The model reaches 47%.

**Satisfaction risk bands:** 90.7% of surveys in the High band are "unhappy" (score of 4 or lower), against 11.5% in the Low band.

**Customer segments (23,251 customers):**

| Segment | Customers | Defining traits | Churn rate |
|---|---|---|---|
| 0 | 17,058 | Few bookings, few delays | about 32% |
| 1 | 4,411 | Many bookings, many delays, high tier | 14.8% |
| 2 | 1,782 | Business and first class, corporate, short tenure | 39.2% |

**Routes:** five destinations are ranked "launch first", with predicted margins of 16% to 18%.

### 18.1 Machine Learning Objectives

Script: `python/16_ml_objectives.py`. One scorecard for the five objectives and their modelled tasks, with **fixed rules written before looking at results**.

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

### 18.2 Business analysis and ML objectives code (excerpt)

```python
def winner(m, task):
    s = m[m["task"] == task] if len(m) else m
    w = s[s["kind"] == "winner"]
    if not len(w):
        w = s[s["kind"] != "baseline"]
    return w.iloc[0] if len(w) else None


def best_baseline(m, task, col, higher_better):
    s = m[(m["task"] == task) & (m["kind"] == "baseline")]
    s = s[s[col].notna()] if len(s) and col in s else s
    return float(s[col].max() if higher_better else s[col].min()) if len(s) else None
```

Improvement over the best baseline, and the status that drives the decision:

```python
bs = float(base[metric].max() if hib else base[metric].min())
imp = 100 * ((sc - bs) / abs(bs) if hib else (bs - sc) / abs(bs))
r.update(winning_model=str(w["model"]), model_score=sc, best_baseline_score=bs, improvement_pct=imp,
         status="Beats baseline" if imp is not None and imp > 0 else "Does not beat baseline")
```

### 18.3 Business analysis charts

![Business analysis overview](images/business_analysis_overview.png)
![Machine learning objectives](images/ml_objectives_chart.png)

---

## 19. Save Model, Scaler and Features

Script: `python/17_save_model_scaler_features.py`. Everything is written with **joblib** into one folder, `aurelia_deploy/`.

| Folder or file | Contents |
|---|---|
| `models/<task>_model.joblib` | A dictionary: the winning model, its name, features, target and task kind |
| `scalers/<task>_scaler.joblib` | The fitted preprocessor, with input and output column lists |
| `features/<task>_features.json` | The exact feature names and order the model expects |
| `encoding/` | The encoding recipe shared with the app |
| `config.json`, `manifest.csv`, `requirements.txt` | Settings, file list and library versions |

The script finishes with a load-and-predict check on the saved files.

### 19.1 Save code (excerpt)

```python
bundle = joblib.load(os.path.join(MODEL_DIR, f))
feats = list(bundle["features"])
joblib.dump(bundle, os.path.join(DEPLOY, "models", f"{task}_model.joblib"))
spec = dict(task=task, model_name=bundle.get("name"), kind=bundle.get("kind"), target=bundle.get("target"),
            model_features=feats, scaler_from=prep_name,
            features_in=prep["features_in"], features_out=prep["features_out"])
joblib.dump(prep, os.path.join(DEPLOY, "scalers", f"{task}_scaler.joblib"))
json.dump(spec, open(os.path.join(DEPLOY, "features", f"{task}_features.json"), "w"), indent=2)
```

---

## 20. Download Model, Scaler and Features

Script: `python/18_download_model_scaler_features.py`. It packs `aurelia_deploy/` into one zip and reopens it to prove it is not damaged. Library versions are pinned in `requirements.txt`, because a model saved with one scikit-learn version can fail to load with another.

### 20.1 Download code (excerpt)

```python
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(DEPLOY):
        for f in files:
            p = os.path.join(root, f)
            z.write(p, os.path.join("aurelia_deploy", os.path.relpath(p, DEPLOY)))
with zipfile.ZipFile(ZIP) as z:
    bad = z.testzip()                      # raises if any file is damaged
```

### Run the app locally

```
my_app/
  app.py
  aurelia_deploy/     <- models, scalers, features, encoding, config.json
```

```
pip install -r requirements.txt
streamlit run app.py
```

### Live app

**[Open the Streamlit app](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)**

| Page | What you can do |
|---|---|
| Home | See all five objectives with confidence and decision |
| Sales and Channel Demand | Forecast tickets and revenue |
| Safety and Profit Margin | Score a flight for delay, incident and margin risk |
| Booking and Account Fraud | Score one booking or redemption, or upload a CSV |
| Churn and Satisfaction | Score a customer for churn and expected satisfaction |
| Route Expansion | See which destinations to launch first |
| Prediction log | Review and download every prediction made in the session |

Each form shows the most important inputs and fills the rest with typical training values. A warning appears when a model is not rated Strong.

---

## 21. Key Findings and Insights

Script: `python/19_key_findings_and_insights.py`. Each finding is tied to its evidence, an insight, a confidence level and a caveat, and written to `bi_key_findings` for Power BI.

**Fraud**
- Reviewing the top **5%** of bookings catches **87%** of fraud, and the top 5% of redemptions catches **97%**.
- The high-risk band holds **88%** of fraud and is **17.6x** more likely to be fraud than average.
- The strongest signal is **accounts seen on the same device before**, which is how fraud rings show up. Failed 3-D Secure and account-takeover signals in the previous 48 hours follow.

**Demand**
- Tickets can be forecast to within about **12%** of actual demand. The App channel is the easiest. Travel Agent is the hardest (47% error).
- Revenue can be forecast to within about **63%**, so it is used for direction, not budgets.
- The strongest driver is last month's tickets (`tickets_lag1`).

**Safety and margin**
- Flagging the top 10% of flights catches **13%** of delays and **20%** of incidents, against 10% by random flagging.
- 24% of flights have their margin predicted within 5 points.

**Churn and satisfaction**
- Overall churn is **29.6%**. The high-risk band churns at **55.3%**.
- **Segment 2** (business and first class, corporate, short tenure) churns most at **39.2%**. **Segment 1** (frequent, higher tier) churns least at **14.8%**.
- Average satisfaction is 5.3 of 10, and the model explains 63% of its variation.

**Routes**
- Five destinations are ranked "launch first": **Delhi, Madrid, Miami, Doha and Bangkok**.
- One candidate sits outside what the model learned from and is flagged for manual review.
- Margin ranges are wide, because only about 92 routes were available to learn from.

### 21.1 Key findings code (excerpt)

Confidence comes from the step 18.1 improvement over the baseline, not from opinion:

```python
def confidence(ml, tasks, obj):
    """Strong / Moderate / Weak from the improvement over baseline for the tasks behind a finding"""
    imps = []
    for t in tasks:
        r = ml[ml["task"] == t]
        if len(r) and num(r.iloc[0].get("improvement_pct")) is not None:
            imps.append(num(r.iloc[0]["improvement_pct"]))
    if not imps:
        return "Weak"
    best = max(imps)
    level = "Strong" if best >= STRONG_PCT else ("Moderate" if best > 0 else "Weak")
    return "Moderate" if (obj in CAP_MODERATE and level == "Strong") else level
```

Every finding is stored with its evidence and caveat:

```python
def add(obj, theme, finding, evidence, insight, tasks, caveat):
    rows.append(dict(objective_no=obj, objective=OBJ[obj], finding_no=sum(r["objective_no"] == obj for r in rows) + 1,
                     theme=theme, finding=finding, evidence=evidence, insight=insight,
                     confidence=confidence(ML, tasks, obj), caveat=caveat))
```

### 21.2 Key findings chart

![Key findings](images/key_findings_chart.png)

---

## 22. Recommendations

Script: `python/20_recommendations.py`. One recommendation per finding, each with an action, owner, timeframe, priority, KPI and main risk. Priority comes from confidence, and a low-confidence model gets "pilot first" instead of a full rollout.

| # | Recommendation | Owner | When | Priority |
|---|---|---|---|---|
| 1 | Send the riskiest 5% of bookings and redemptions to manual review | Fraud operations | Now | High |
| 2 | Put extra buffers (spare aircraft or crew, tighter turnaround checks, earlier alerts) on High-risk flights only | Operations Control | 1 to 3 months | High for incidents, Medium for delays and margin |
| 3 | Review predicted loss-making flights before departure | Network Planning and Finance | 1 to 3 months | Medium |
| 4 | Publish the monthly channel forecast and hold a buffer on the weakest channel | Revenue Management | 0 to 30 days | Medium for revenue, pilot first for tickets |
| 5 | Track last month's tickets weekly and build it into pricing, scheduling and marketing calendars | Revenue Management and Marketing | 1 to 3 months | Medium |
| 6 | Give each customer segment its own retention or upsell play, starting with the highest-churn segment | CRM and Marketing | 1 to 3 months | Pilot first |
| 7 | Own the strongest churn driver (tier and service recovery after disruption) and track it monthly | Customer Experience | 3 to 6 months | Pilot first |
| 8 | Validate the five "launch first" destinations on demand, cost and safety, and check out-of-range destinations by hand | Network Planning | 1 to 3 months | Medium |

### 22.1 Recommendations code (excerpt)

```python
def build(F):
    rows = []
    for f in F.itertuples():
        play = next((p for p in PLAYBOOK if f.theme.startswith(p[0])), None)     # first match wins
        if play is None:
            continue
        title, action, owner, when, kpi, outcome, risk = play[1].format(x=x), play[2].format(x=x), play[3], play[4], play[5], play[6], play[7]
        pr = PRIORITY.get(f.confidence, "Low")
        if pr == "Low":
            action = "Pilot first: " + action[0].lower() + action[1:]
        rows.append(dict(objective_no=int(f.objective_no), based_on_finding=f"{int(f.objective_no)}.{int(f.finding_no)}",
                         recommendation=title, action=action, owner=owner, timeframe=when, priority=pr,
                         confidence=f.confidence, kpi_to_track=kpi, expected_outcome=outcome, main_risk=risk))
    out = pd.DataFrame(rows)
    out["priority"] = pd.Categorical(out["priority"], ["High", "Medium", "Low"], ordered=True)
    return out.sort_values(["objective_no", "priority"], kind="stable").reset_index(drop=True)
```

### 22.2 Recommendations chart

![Recommendations](images/recommendations_chart.png)

---

## 23. Business Impact (Power BI)

Script: `python/21_business_impact.py`. The test data proves the models **rank** well. It cannot prove how customers or fraudsters **react**. So every money figure uses **placeholder costs, labelled illustrative**, in three scenarios (Low, Base, High).

| Measure | Usual approach | Model-led |
|---|---|---|
| Fraud caught when reviewing the top 5% (bookings) | 5% | **87%** |
| Fraud caught when reviewing the top 5% (redemptions) | 5% | **97%** |
| Incidents caught when flagging the top 10% of flights | 10% | **20%** |
| Delays caught when flagging the top 10% of flights | 10% | **13%** |
| Revenue forecast error (WAPE) | 75% | **63%** |
| Ticket forecast error (WAPE) | about 11% | 12% (no gain over the baseline) |

**Illustrative net benefit at the best review share (5%):** about **$669,000** for booking fraud and **$25,000** for redemption fraud in the Base scenario. These depend on assumed costs and are **not savings forecasts**.

**Placeholder assumptions (edit these):** $450 lost per missed booking fraud, $250 per missed redemption fraud, $6 per review, $600 value per retained customer, 20% save rate and $8 per retention offer.

### 23.1 Business impact code (excerpt)

```python
# ---- ILLUSTRATIVE money assumptions. REPLACE with real figures.
LOSS_PER_MISSED_FRAUD = {"Booking_Fraud": 450.0, "Redemption_Fraud": 250.0}
COST_PER_REVIEW = 6.0
VALUE_PER_RETAINED_CUSTOMER, SAVE_RATE, COST_PER_OFFER = 600.0, 0.20, 8.0
SCENARIOS = [("Low", 0.5, 0.10), ("Base", 1.0, 0.20), ("High", 1.5, 0.30)]   # label, multiplier, save rate
FLAG_SHARE_OBJ2 = 10                                                          # % of flights flagged in objective 2
MEASURED, ILLUS = "Measured on held-out test data", "Illustrative: placeholder costs"
```

Model-led versus usual approach for flights (events caught in the flagged group against random flagging):

```python
op = T["bi_obj2_operating_points"]
for task in sorted(op["task"].unique()):
    r = nearest(op, "flag_share_pct", FLAG_SHARE_OBJ2, task)
    share = float(r["flag_share_pct"]) / 100
    extra = (float(r["recall"]) - share) * float(r["events_total"]) * ANNUAL_FACTOR
    add(2, "Operational safety and reliability", task,
        f"Events caught when flagging top {r['flag_share_pct']:.0f}% of flights",
        share, num(r["recall"]), "share of events",
        f"About {extra:,.0f} more events fall in the flagged group than random flagging would give")
```

### 23.2 Business impact charts

![Business impact chart](images/business_impact_chart.png)

**Power BI: Fraud Detection**

![Power BI fraud detection](images/powerbi_4_fraud_detection.png)

**Power BI: Business Impact and Conclusion**

![Power BI business impact and conclusion](images/powerbi_8_impact_and_conclusion.png)

---

## 24. Conclusion (Power BI)

Script: `python/22_conclusion.py`. Five models, one pipeline, one app, one dashboard. The data was audited, cleaned and engineered in SQL Server, modelled in Python with no test-data leakage, reported in Power BI and deployed in Streamlit.

- **Fraud and safety are the Go decisions.** Reviewing 5% of records catches 87% to 97% of fraud, and flagging 10% of flights catches twice as many incidents as random.
- **Demand, churn and routes are pilots.** They do not clear the Strong bar yet. Revenue forecasts beat the baseline, but ticket forecasts (about 12% error) only match it. Churn is a ranking aid. Five destinations are shortlisted for analysts to validate.
- **Satisfaction is the strongest customer result:** R² of 0.63 with almost no bias.
- **The numbers are honest.** Every money figure states its assumptions, and weak models are labelled weak.

**Limits**
- The data is synthetic, so results show the method works, not what a real airline will see.
- Results come from one held-out period. A full year or new routes can behave differently.
- Risk bands rank cases. They are not calibrated probabilities.
- Money figures use placeholder costs.
- Route expansion rests on about 92 routes, so it is a shortlist for analysts, not a final decision.
- Drivers show what the models use, not proven causes.

**Next steps:** replace the placeholder costs with real figures and re-run steps 14, 21 and 22; pilot each Go and Pilot decision against a holdout group; deploy with drift monitoring and scheduled retraining.

### 24.1 Conclusion code (excerpt)

Project scorecard: models beating their baseline and the decision per objective:

```python
for n in range(1, 6):
    m = ML[ML["objective_no"] == n]
    scored = m[m["status"].isin(["Beats baseline", "Does not beat baseline"])]
    beat = int((scored["status"] == "Beats baseline").sum())
    f = F[F["objective_no"] == n]
    mix = ", ".join(f"{int((f['confidence'] == c).sum())} {c}" for c in ("Strong", "Moderate", "Weak") if (f["confidence"] == c).any())
    d = D[D["objective_no"] == n]
    score.append(dict(objective_no=n, objective=OBJ[n], models_beating_baseline=beat, models_compared=int(len(scored)),
                      finding_confidence=mix, decision=d.iloc[0]["decision"], headline_impact=d.iloc[0]["headline_impact"]))
```

Overall verdict written into the conclusion table:

```python
tot_c, beat_c = int(S["models_compared"].sum()), int(S["models_beating_baseline"].sum())
go = int(S["decision"].eq("Go").sum()); pilot = int(S["decision"].str.startswith("Pilot").sum())
add("Overall", f"Five objectives were modelled with classification, regression and clustering. "
               f"{beat_c} of {tot_c} compared models beat their best baseline.")
add("Overall", f"Decisions: {go} Go, {pilot} Pilot.")
```

### 24.2 The eight Power BI pages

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

**Project scorecard**

![Project scorecard](images/project_scorecard.png)

---

### Repository structure

```
sql/        01 audit · 02 cleaning · 03 features (03b fraud tables) · 04 relationships · 06 analytical base tables
python/     05 EDA · 06b load ABT · 07 encode · 08 X/y · 09 split · 10 scale
            11 train · 12 predict · 13 compare · 14 evaluate  (one set per objective, 1 to 5)
            15 business analysis · 16 ML objectives · 17 save · 18 package
            19 findings · 20 recommendations · 21 impact · 22 conclusion
powerbi/    Aurelia_Airways.pbip · Aurelia_Theme.json · Aurelia_PowerBI_Guide.md
streamlit/  app.py · requirements.txt
aurelia_deploy/  models · scalers · features · encoding · config.json
images/     charts used in this README
```

**Author:** Adewale Oshinukan
