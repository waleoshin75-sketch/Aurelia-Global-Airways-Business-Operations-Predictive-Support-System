# Aurelia Global Airways Business Operations Predictive Support System

**Aurelia Global Airways | Commercial Airline Business Operation**

**A Complete Predictive Support System that Forecasts Demand, Improves Safety & Margins, Prevents Fraud, Reduces Churn, and Powers Route Expansion**

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/) [![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/) ![Models](https://img.shields.io/badge/Models-5-2EA043?style=for-the-badge)

**SQL | Python | Power BI | Streamlit** | Five predictive models for a fictional global airline

**Author:** Adewale Oshinukan | Data Scientist | [GitHub](https://github.com/waleoshin75-sketch) | [Live App](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)

[Live Streamlit App](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)

---

## At a glance

I took 15 messy tables from a fictional international airline (customers, bookings, payments, flights, aircraft, airports, routes, feedback, support, loyalty redemptions, account events and more), audited and cleaned them in **SQL Server**, modelled them in **Python**, wrote the predictions back into SQL Server results tables, and built an eight-page **Power BI** dashboard on top of those tables. The saved models also run in a Streamlit app: enter a flight, booking, customer or route and get a score and a suggested action.

| Tool | What it did in this project |
|---|---|
| **SQL** (SQL Server, T-SQL) | Audit, cleaning, feature engineering, star schema and relationships, analytical base tables |
| **Python** (pandas, NumPy, scikit-learn, XGBoost, matplotlib, pyodbc, joblib) | EDA, encoding, splitting, scaling, training, prediction, evaluation, business analysis, saving models, `bi_*` results tables |
| **Power BI** | Eight dashboard pages read from the `bi_*` results tables in SQL Server |
| Streamlit | Live prediction app on top of the saved models |

**Predictions go back from Python into SQL Server results tables, and Power BI reads those.**

```
SQL Server (raw -> clean -> features -> ABT)  ->  Python (models)  ->  SQL Server (bi_* results tables)  ->  Power BI
```

| Business objective | ML task | Result on unseen test data | Confidence | Decision |
|---|---|---|---|---|
| Forecast sales and channel demand | Regression | Revenue forecast error **63%** (WAPE) against **75%** for the baseline. Tickets about **12%**, no better than the baseline | Moderate | Pilot, then scale |
| Improve operational safety and profit margin | Classification + regression | Flagging the top 10% of flights catches **20%** of incidents and **13%** of delays, against 10% by chance | Strong | Go |
| Detect booking and account fraud | Classification | Reviewing the riskiest **5%** catches **87%** of booking fraud and **97%** of redemption fraud | Strong | Go |
| Reduce churn and raise satisfaction | Classification + regression + clustering | Contacting the riskiest 20% reaches **33%** of churners. Satisfaction R² **0.63** | Moderate | Pilot, then scale |
| Expand to new routes and segment customers | Regression + clustering | Five destinations ranked "launch first": Delhi, Madrid, Miami, Doha, Bangkok | Moderate | Pilot, then scale |

**Scorecard:** 9 of 11 models beat their baseline: 2 Go and 3 Pilot (section 19).

**What it is worth:** the impact is modelled in three scenarios (Low, Base, High) with every assumption stated (section 24). One illustrative example: reviewing the riskiest 5% of bookings nets about **$669,000** in the Base scenario at placeholder costs.

The data is synthetic and was built with **321 planted quality problems**. Risk bands rank cases and are not calibrated probabilities. Money figures use placeholder costs. I report these limits as they are.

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
9. [Analytical Base Table (SQL build + Python load)](#9-analytical-base-table-sql-build--python-load)
10. [Encode Categorical Columns](#10-encode-categorical-columns)
11. [Separate X and Y](#11-separate-x-and-y)
12. [Train Test Split](#12-train-test-split)
13. [Feature Scaling of Numerical Columns](#13-feature-scaling-of-numerical-columns)
14. [Train Model](#14-train-model)
15. [Predict X_test](#15-predict-x_test)
16. [Compare X and Y](#16-compare-x-and-y)
17. [Evaluate Model](#17-evaluate-model)
18. [Business Analysis](#18-business-analysis)
19. [Machine Learning Objectives](#19-machine-learning-objectives)
20. [Save Model, Scaler and Features](#20-save-model-scaler-and-features)
21. [Download Model, Scaler and Features](#21-download-model-scaler-and-features)
22. [Key Findings and Insights](#22-key-findings-and-insights)
23. [Recommendations](#23-recommendations)
24. [Business Impact (Power BI)](#24-business-impact-power-bi)
25. [Conclusion (Power BI)](#25-conclusion-power-bi)

---
## 1. Project Overview

Aurelia Global Airways is a fictional international airline with 18 served airports across six regions, a 42-aircraft fleet, six sales channels and a loyalty programme. Its data sits in 15 untidy tables, and five business goals depend on it:

| # | Business objective | ML task | Target | One row is a | Owner |
|---|---|---|---|---|---|
| 1 | Forecast sales and channel demand | Regression | `tickets`, `revenue_usd` | month x channel | Revenue Management |
| 2 | Improve operational safety and profit margin | Classification + regression | `is_delayed_15`, `incident_flag`, `net_profit_margin` | flight | Operations Control |
| 3 | Detect booking and account fraud | Classification | `is_fraud` (3.26% of bookings, 3.96% of redemptions) | booking or redemption | Fraud operations |
| 4 | Reduce churn and raise satisfaction | Classification + regression + clustering | `churned` (29.6%), `overall_satisfaction`, segment | customer or survey | CRM and Customer Experience |
| 5 | Expand to new routes, segment customers | Regression + clustering | `avg_net_profit_margin`, `incident_rate` | route | Network Planning |

**How I built it, in order:** audit, cleaning, feature engineering and relationships in T-SQL; EDA in Python; one analytical base table per task built in SQL and loaded into Python; encoding, X/y split, a leakage-safe train/test split, scaling; several candidate models per task; prediction, comparison, evaluation; business analysis; saving model, scaler and features with joblib; a Streamlit app; findings, recommendations, impact and conclusion written back to SQL Server for Power BI.

**Rules I held to throughout**
- **No peeking.** Everything is fitted on training rows only. The test set is touched once, at prediction.
- **No leakage.** Columns that contain or reveal the answer are left out on purpose (sections 6 and 9).
- **Honest verdicts.** A model is only recommended if it beats a simple baseline. The confidence rules were fixed before looking at results (section 19).
- Only classification, regression and clustering are used.

### Repository structure

```
├── README.md
├── sql/                 01 audit · 02 cleaning · 03 features (03b fraud tables) · 04 relationships · 06 analytical base tables
├── python/              05 EDA · 06b load ABT · 07 encode · 08 X/y · 09 split · 10 scale
│                        11 train · 12 predict · 13 compare · 14 evaluate (one set per objective, 1 to 5)
│                        15 business analysis · 16 ML objectives · 17 save · 18 package
│                        19 findings · 20 recommendations · 21 impact · 22 conclusion
├── streamlit/           app.py · requirements.txt
├── aurelia_deploy/      models · scalers · features · encoding · config.json
├── powerbi/             Aurelia_Airways.pbip · Aurelia_Theme.json
└── images/              every chart shown in this README
```

---

## 2. Dataset Overview

Fifteen tables, **929,306 raw rows**. After cleaning, every fact row finds its parent. Clean row counts are stored in `dq_row_counts` in SQL Server.

| Table | Role | Rows (raw) | What it holds |
|---|---|---|---|
| `bookings` | Fact | 320,448 | One row per passenger ticket: channel, fare, fraud signals |
| `payments` | Fact | 340,712 | Payment attempts and 3-D Secure results |
| `digital_account_events` | Fact | 104,735 | Logins, password resets, new devices |
| `feedback` | Fact | 52,144 | Surveys and inflight ratings |
| `customers` | Dimension | 31,827 | Customer profile and loyalty |
| `route_search_demand` | Fact | 22,308 | Weekly searches for served and candidate routes |
| `fx_rates` | Reference | 21,257 | Daily exchange rates |
| `support_tickets` | Fact | 16,308 | Complaints and resolution |
| `loyalty_redemptions` | Fact | 15,024 | Points redemptions |
| `flights` | Fact | 1,759 | Delays, incidents, costs and revenue parts |
| `channel_performance` | Fact | 1,437 | Monthly marketing spend and sessions by channel |
| `maintenance_logs` | Fact | 1,180 | Scheduled and unscheduled maintenance |
| `routes` | Dimension | 95 | Route master |
| `aircraft` | Dimension | 42 | Fleet and safety limits |
| `airports` | Dimension | 30 | 18 served airports and 12 expansion candidates |

**After feature engineering, eight analytical base tables** (schema `abt`)

| Analytical base table | Objective | Target balance |
|---|---|---|
| `abt.Channel_Demand` | 1 | `tickets`, `revenue_usd` per month and channel |
| `abt.Flight_Safety` | 2 | `is_delayed_15`, `incident_flag`, `net_profit_margin` |
| `abt.Booking_Fraud` | 3 | 3.26% fraud |
| `abt.Redemption_Fraud` | 3 | 3.96% fraud |
| `abt.Customer_Churn` | 4 | 29.6% churned (23,251 customers) |
| `abt.Customer_Satisfaction` | 4 | average satisfaction 5.3 of 10 |
| `abt.Route_Training` | 5 | about 92 served routes |
| `abt.Route_Candidates` | 5 | unserved airports to score |

Observation cutoff for churn features: **30 June 2024**. Period covered: **1 Jan 2022 to 31 Dec 2024**.

### Code: row counts in SQL Server (T-SQL)

```sql
SELECT s.name AS [schema], t.name AS [table], SUM(p.rows) AS row_count
FROM sys.tables t
JOIN sys.schemas s ON s.schema_id = t.schema_id
JOIN sys.partitions p ON p.object_id = t.object_id AND p.index_id IN (0, 1)
WHERE s.name IN ('dbo', 'feat', 'abt') AND t.name NOT LIKE 'dq[_]%' AND t.name NOT LIKE 'bi[_]%'
GROUP BY s.name, t.name
ORDER BY s.name, SUM(p.rows) DESC;
```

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
| `feedback` | `feedback_id`, `booking_id`, `survey_date`, `nps_score`, inflight ratings, `safety_concern_reported` | Survey |
| | `overall_satisfaction` | **target** (satisfaction, 1 to 10) |
| `support_tickets` | `ticket_id`, `customer_id`, `created_at`, `category`, `priority`, `status`, `resolution_hours`, `csat` | Complaints |
| `channel_performance` | `month`, `channel`, `market_region`, `sessions`, `marketing_spend_usd`, `commission_rate_pct`, `promo_active` | Tickets and revenue are derived from `bookings` |
| `route_search_demand` | `week_start`, `origin`, `destination`, `web_searches`, `app_searches`, `ota_searches`, `avg_quoted_fare_usd` | Demand for served and candidate routes |
| `maintenance_logs` | `aircraft_id`, `due_date`, `maintenance_date`, `maintenance_type`, `findings_severity` | Overdue days = date done minus due date |
| `fx_rates` | `rate_date`, `currency`, `usd_rate` | Converts local fares to USD on the booking date |

The full column-by-column dictionary of the analytical base tables is stored in SQL Server as `abt.Column_Dictionary` (every column tagged `id`, `target`, `feature`, `date`, `baseline_only`, `leakage_risk`, `weight` or `split_hint`), and the task-to-table mapping as `abt.ABT_Summary`.

---

## 4. Data Quality Audit

Script: `sql/01_data_quality_audit_star_schema.sql`. It is read-only on the data. It finds every `Dim_*` and `Fact_*` table, column, type and key from the system catalog and writes every finding into audit tables: `dq_audit_results`, `dq_column_profile`, `dq_numeric_profile`, `dq_category_values` and `dq_row_counts`.

**What it checks, on all tables**
- Exact duplicate rows and duplicate business keys
- Missing or blank values, and placeholder text (`N/A`, `-`, `?`)
- Dates in mixed formats and impossible dates
- Numbers stored as text, with units or currency symbols
- Negative or zero values where they should not exist
- Extreme outliers (above 3 x the 99th percentile)
- Orphan keys (a child row pointing to a parent that does not exist)
- Spelling, case and spacing variants in category columns
- Business-rule breaks (taxes above fare, delays, capacity, profit, ratings, coordinates, e-mail format)

**What was planted in the raw files: 321 issues**

| Issue type | Count |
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

### Code: data quality audit (T-SQL)

```sql
USE Aurelia_Airways;
SET NOCOUNT ON;
SET ANSI_WARNINGS OFF;   -- silences 'Null value is eliminated by an aggregate' messages

DROP FUNCTION IF EXISTS dbo.dq_num, dbo.dq_dt, dbo.dq_id;
DROP TABLE IF EXISTS dbo.dq_audit_results, dbo.dq_category_values, dbo.dq_numeric_profile,
          dbo.dq_row_counts, dbo.dq_column_profile;
DROP TABLE IF EXISTS #tbl, #cols, #pkx, #fk, #comp, #rules, #stmts, #errs, #skipped;
CREATE TABLE dbo.dq_audit_results(
  check_id    INT IDENTITY(1,1) PRIMARY KEY,
  check_group VARCHAR(30),  table_name VARCHAR(128), column_name VARCHAR(200),
  check_name  VARCHAR(300), issue_rows BIGINT,       total_rows BIGINT,
  issue_pct   AS CAST(CASE WHEN total_rows > 0 THEN 100.0 * issue_rows / total_rows END AS DECIMAL(7,2)),
  severity    VARCHAR(10) NULL);
CREATE TABLE dbo.dq_column_profile(
  table_name VARCHAR(128), column_name VARCHAR(200), data_type VARCHAR(30), kind VARCHAR(10),
  n_rows BIGINT, n_null BIGINT, n_distinct BIGINT, min_value NVARCHAR(100), max_value NVARCHAR(100));
CREATE TABLE dbo.dq_numeric_profile(
  table_name VARCHAR(128), column_name VARCHAR(200), n_numeric BIGINT,
  min_v FLOAT, median_v FLOAT, p99_v FLOAT, max_v FLOAT, mean_v FLOAT);
CREATE TABLE dbo.dq_category_values(table_name VARCHAR(128), column_name VARCHAR(200), value NVARCHAR(400), n BIGINT);
CREATE TABLE #stmts  (id INT IDENTITY(1,1), txt NVARCHAR(MAX));
CREATE TABLE #errs   (id INT, err NVARCHAR(4000), txt NVARCHAR(MAX));
CREATE TABLE #skipped(id INT, why NVARCHAR(4000), txt NVARCHAR(MAX));

 0. DISCOVER tables, columns, types, primary keys
SELECT sch = s.name, tbl = t.name, obj = t.object_id,
   src = CAST(QUOTENAME(s.name) + '.' + QUOTENAME(t.name) AS NVARCHAR(300)),
   kind = CASE WHEN t.name LIKE 'Dim[_]%' THEN 'Dim' ELSE 'Fact' END
INTO #tbl
FROM sys.tables t JOIN sys.schemas s ON s.schema_id = t.schema_id
WHERE t.name LIKE 'Dim[_]%' OR t.name LIKE 'Fact[_]%';
IF NOT EXISTS (SELECT 1 FROM #tbl)
  THROW 50001, 'No Dim_* / Fact_* tables found in Aurelia_Airways. Check the database name.', 1;
SELECT t.tbl, t.src, col = c.name, q = CAST(QUOTENAME(c.name) AS NVARCHAR(300)), c.column_id,
   dt = ty.name, c.max_length, c.is_nullable,
   is_pk = CAST(CASE WHEN EXISTS (SELECT 1 FROM sys.indexes i
                   JOIN sys.index_columns ic ON ic.object_id = i.object_id AND ic.index_id = i.index_id
                   WHERE i.object_id = c.object_id AND i.is_primary_key = 1 AND ic.column_id = c.column_id)
            THEN 1 ELSE 0 END AS INT),
   kind = CAST(NULL AS VARCHAR(10))
INTO #cols
FROM #tbl t
JOIN sys.columns c ON c.object_id = t.obj
JOIN sys.types ty  ON ty.user_type_id = c.user_type_id
WHERE ty.name IN ('tinyint','smallint','int','bigint','decimal','numeric','float','real','money','smallmoney','bit',
         'char','varchar','nchar','nvarchar','date','datetime','datetime2','smalldatetime');
UPDATE c SET is_pk = 1
FROM #cols c
WHERE NOT EXISTS (SELECT 1 FROM #cols x WHERE x.tbl = c.tbl AND x.is_pk = 1)
 AND c.column_id = (SELECT MIN(y.column_id) FROM #cols y WHERE y.tbl = c.tbl);
UPDATE #cols SET kind = CASE WHEN col LIKE '%[_]key' OR is_pk = 1                              THEN 'key'
              WHEN dt IN ('date','datetime','datetime2','smalldatetime')        THEN 'date'
              WHEN dt = 'bit'                                                   THEN 'bool'
              WHEN dt IN ('char','varchar','nchar','nvarchar')                  THEN 'char'
              ELSE 'num' END;

1. SCHEMA checks (catalog only)
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Schema', t.tbl, '(table)', 'Table has no primary key', 1, 1
FROM #tbl t WHERE NOT EXISTS (SELECT 1 FROM sys.indexes i WHERE i.object_id = t.obj AND i.is_primary_key = 1);
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Schema', t.tbl, '(table)', 'Table has no clustered index', 1, 1
FROM #tbl t WHERE NOT EXISTS (SELECT 1 FROM sys.indexes i WHERE i.object_id = t.obj AND i.type = 1);
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Schema', tbl, '(key columns)', 'Key column allows NULL', SUM(CAST(is_nullable AS INT)), COUNT(*)
FROM #cols WHERE kind = 'key' GROUP BY tbl;
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Schema', tbl, col, 'Text column typed VARCHAR(MAX) / NVARCHAR(MAX)', 1, 1
FROM #cols WHERE dt IN ('varchar','nvarchar') AND max_length = -1;
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Schema', t.tbl, '(table)', 'Info: Fact table has no declared foreign-key constraints', 1, 1
FROM #tbl t WHERE t.kind = 'Fact' AND NOT EXISTS (SELECT 1 FROM sys.foreign_keys f WHERE f.parent_object_id = t.obj);

 2. BUILD every data check as a statement  (~ = single quote)
DECLARE @ins NVARCHAR(MAX) = N'INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows) ';
DECLARE @rows NVARCHAR(MAX) = N'(SELECT MAX(n_rows) FROM dbo.dq_column_profile WHERE table_name=~{t}~)';
DECLARE @tpl NVARCHAR(MAX);
/* 2.1 column profile (must run first) */
SET @tpl = N'INSERT dbo.dq_column_profile SELECT ~{t}~,~{c}~,~{dt}~,~{k}~, COUNT_BIG(*), COUNT_BIG(*) - COUNT_BIG({q}), COUNT_BIG(DISTINCT {q}), CAST(MIN({qq}) AS NVARCHAR(100)), CAST(MAX({qq}) AS NVARCHAR(100)) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{qq}', CASE WHEN dt='bit' THEN 'CAST('+q+' AS TINYINT)' ELSE q END),
   '{dt}',dt),'{k}',kind),'{t}',tbl),'{c}',col),'{q}',q),'{s}',src)
FROM #cols;
/* 2.2 blank / placeholder text, stray spaces, Unknown member (text columns) */
SET @tpl = @ins + N'SELECT ~Completeness~,~{t}~,~{c}~,~Blank / placeholder text (should be NULL)~, COUNT_BIG(CASE WHEN LTRIM(RTRIM({q})) = ~~ OR UPPER(LTRIM(RTRIM({q}))) IN (~NULL~,~N/A~,~NA~,~NAN~,~-~,~?~,~#N/A~,~MISSING~) THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='char';
SET @tpl = @ins + N'SELECT ~Formatting~,~{t}~,~{c}~,~Leading / trailing spaces~, COUNT_BIG(CASE WHEN DATALENGTH({q}) <> DATALENGTH(LTRIM(RTRIM({q}))) THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='char' AND dt IN ('varchar','nvarchar');
SET @tpl = @ins + N'SELECT ~Completeness~,~{t}~,~{c}~,~Info: Unknown / UNK member value~, COUNT_BIG(CASE WHEN UPPER(LTRIM(RTRIM({q}))) IN (~UNKNOWN~,~UNK~) THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='char';
/* 2.3 duplicates: primary key, natural *_id keys, whole-row duplicates, composite keys */
SET @tpl = @ins + N'SELECT ~Duplicates~,~{t}~,~{c}~,~{n}~, ISNULL((SELECT SUM(cnt-1) FROM (SELECT cnt=COUNT_BIG(*) FROM {s} WHERE {q} IS NOT NULL GROUP BY {q} HAVING COUNT_BIG(*)>1) d),0), ' + @rows;
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{n}', CASE WHEN is_pk=1 THEN 'Duplicate primary key value' ELSE 'Duplicate business key (extra copies)' END),
   '{t}',tbl),'{c}',col),'{q}',q),'{s}',src)
FROM #cols
WHERE (is_pk = 1 AND NOT EXISTS (SELECT 1 FROM #cols x WHERE x.tbl = #cols.tbl AND x.is_pk = 1 AND x.column_id <> #cols.column_id))
 OR (is_pk = 0 AND col NOT IN ('device_id') AND NOT EXISTS (SELECT 1 FROM #cols p WHERE p.is_pk = 1 AND p.tbl <> #cols.tbl AND p.col = #cols.col) AND (col LIKE '%[_]id' OR (tbl LIKE 'Dim[_]%' AND col IN ('iata','currency_code','channel_name','tail_number','email'))));
SET @tpl = @ins + N'SELECT ~Duplicates~,~{t}~,~(all non-key columns)~,~Whole-row duplicates ignoring the surrogate key (extra copies)~, ISNULL((SELECT SUM(cnt-1) FROM (SELECT cnt=COUNT_BIG(*) FROM {s} GROUP BY CONCAT({cl}) HAVING COUNT_BIG(*)>1) d),0), ' + @rows;
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(@tpl,'{cl}',x.cl),'{t}',t.tbl),'{s}',t.src)
FROM #tbl t
CROSS APPLY (SELECT cl = STUFF((SELECT ',~|~,' + c.q FROM #cols c WHERE c.tbl = t.tbl AND c.is_pk = 0 ORDER BY c.column_id FOR XML PATH('')),1,5,'') + ',~|~') x
WHERE x.cl <> ',~|~';
CREATE TABLE #comp(tbl SYSNAME, cols NVARCHAR(300));
INSERT #comp VALUES ('Fact_FxRate','rate_date,currency_key'), ('Fact_RouteSearch','week_start,origin,destination'),
          ('Fact_ChannelMonthly','month,channel_key,market_region'), ('Dim_Route','origin,destination');
SET @tpl = @ins + N'SELECT ~Duplicates~,~{t}~,~{k}~,~Duplicate composite natural key (extra copies)~, ISNULL((SELECT SUM(cnt-1) FROM (SELECT cnt=COUNT_BIG(*) FROM {s} GROUP BY {k} HAVING COUNT_BIG(*)>1) d),0), ' + @rows;
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(@tpl,'{k}',c.cols),'{t}',t.tbl),'{s}',t.src) FROM #comp c JOIN #tbl t ON t.tbl = c.tbl;
/* 2.4 keys: unknown member (-1), invalid key values, orphans */
SET @tpl = @ins + N'SELECT ~Referential integrity~,~{t}~,~{c}~,~Info: unknown-member key (-1) - dimension lookup found no match~, COUNT_BIG(CASE WHEN {q} = -1 THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols
WHERE kind='key' AND is_pk=0 AND dt IN ('tinyint','smallint','int','bigint');
SET @tpl = @ins + N'SELECT ~Validity~,~{t}~,~{c}~,~Key value of 0 or below -1~, COUNT_BIG(CASE WHEN {q} = 0 OR {q} < -1 THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols
WHERE kind='key' AND dt IN ('tinyint','smallint','int','bigint');
SELECT DISTINCT child = c.tbl, child_src = c.src, col = c.col, cq = c.q,
   parent = p.tbl, parent_src = p.src, pcol = p.col, pq = p.q
INTO #fk
FROM #cols c
JOIN #cols p ON p.is_pk = 1 AND p.tbl <> c.tbl
      AND (c.col = p.col OR (c.col LIKE '%[_]key' AND c.col LIKE '%' + p.col))
WHERE c.is_pk = 0
 AND (SELECT COUNT(*) FROM #cols z WHERE z.tbl = p.tbl AND z.is_pk = 1) = 1;
INSERT #fk
SELECT DISTINCT c.tbl, c.src, c.col, c.q, p.tbl, p.src, p.col, p.q
FROM #cols c JOIN #cols p ON p.tbl = 'Dim_Airport' AND p.col = 'iata'
WHERE c.tbl <> 'Dim_Airport' AND c.col IN ('origin','destination','origin_iata','destination_iata')
 AND NOT EXISTS (SELECT 1 FROM #fk f WHERE f.child = c.tbl AND f.col = c.col AND f.parent = p.tbl);
SET @tpl = @ins + N'SELECT ~Referential integrity~,~{t}~,~{c}~,~Orphan key: value not found in {p}.{pc}~, COUNT_BIG(CASE WHEN c.{cq} IS NOT NULL AND p.k IS NULL THEN 1 END), COUNT_BIG(*) FROM {s} c LEFT JOIN (SELECT DISTINCT k = {pq} FROM {ps}) p ON p.k = c.{cq}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{cq}',cq),'{pq}',pq),'{pc}',pcol),'{ps}',parent_src),'{p}',parent),'{c}',col),'{t}',child),'{s}',child_src)
FROM #fk;
/* 2.5 dates: out-of-range values */
SET @tpl = @ins + N'SELECT ~Date quality~,~{t}~,~{c}~,~Date outside {lo} .. 2026-12-31~, COUNT_BIG(CASE WHEN {q} < ~{lo}~ OR {q} >= ~2027-01-01~ THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{lo}', CASE WHEN col LIKE '%birth%' THEN '1920-01-01' WHEN col LIKE '%launch%' THEN '1990-01-01' ELSE '2015-01-01' END),
   '{t}',tbl),'{c}',col),'{q}',q),'{s}',src)
FROM #cols WHERE kind='date' AND tbl <> 'Dim_Date';
/* 2.6 numerics: negatives, profile, outliers */
SET @tpl = @ins + N'SELECT ~Numeric quality~,~{t}~,~{c}~,~Negative value where negatives are not expected~, COUNT_BIG(CASE WHEN {q} < 0 THEN 1 END), COUNT_BIG(*) FROM {s}';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols
WHERE kind='num' AND col NOT IN ('dep_delay_min','arr_delay_min','lat','lon','lead_days','days_since_maintenance','overrun_days','turnaround_buffer_min')
 AND col NOT LIKE '%margin%' AND col NOT LIKE '%profit%';
SET @tpl = N'INSERT dbo.dq_numeric_profile SELECT ~{t}~,~{c}~, COUNT_BIG(*), MIN(v), MAX(p50), MAX(p99), MAX(v), AVG(v) FROM (SELECT v, p50 = PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v) OVER (), p99 = PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY v) OVER () FROM (SELECT v = CAST({q} AS FLOAT) FROM {s}) x WHERE v IS NOT NULL) y';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='num';
SET @tpl = @ins + N'SELECT ~Outliers~,~{t}~,~{c}~,~Value above 3 x the 99th percentile (suspected outlier)~, COUNT_BIG(CASE WHEN p.p99_v > 0 AND CAST(c.{q} AS FLOAT) > 3 * p.p99_v THEN 1 END), COUNT_BIG(*) FROM {s} c CROSS JOIN (SELECT p99_v FROM dbo.dq_numeric_profile WHERE table_name=~{t}~ AND column_name=~{c}~) p';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='num';
/* 2.7 low-cardinality value profile, spelling variants, rare values */
SET @tpl = N'IF (SELECT n_distinct FROM dbo.dq_column_profile WHERE table_name=~{t}~ AND column_name=~{c}~) <= {lim} INSERT dbo.dq_category_values SELECT ~{t}~,~{c}~, v, COUNT_BIG(*) FROM (SELECT v = ISNULL(CAST({q} AS NVARCHAR(400)), ~<NULL>~) COLLATE Latin1_General_100_BIN2 FROM {s}) z GROUP BY v';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{lim}', CASE kind WHEN 'char' THEN '60' WHEN 'num' THEN '15' ELSE '2' END),'{t}',tbl),'{c}',col),'{q}',q),'{s}',src)
FROM #cols WHERE kind IN ('char','num','bool');
SET @tpl = @ins + N'SELECT ~Consistency~,~{t}~,~{c}~,~Spelling / case variants of the same value (minority spellings)~, ISNULL(SUM(CASE WHEN rk > 1 THEN n END),0), ' + @rows + N' FROM (SELECT n, rk = ROW_NUMBER() OVER (PARTITION BY norm ORDER BY n DESC) FROM (SELECT norm = UPPER(LTRIM(RTRIM({q}))), n = COUNT_BIG(*) FROM {s} WHERE {q} IS NOT NULL GROUP BY UPPER(LTRIM(RTRIM({q}))), {q} COLLATE Latin1_General_100_BIN2) g) r';
SET @tpl = N'IF (SELECT n_distinct FROM dbo.dq_column_profile WHERE table_name=~{t}~ AND column_name=~{c}~) <= 500 ' + @tpl;
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col),'{q}',q),'{s}',src) FROM #cols WHERE kind='char';
SET @tpl = @ins + N'SELECT ~Consistency~,~{t}~,~{c}~,~Rare values (<0.2% of rows) - review for typos~, ISNULL(SUM(CASE WHEN v.n < 0.002 * r.nr AND v.value <> ~<NULL>~ THEN v.n END),0), MAX(r.nr) FROM dbo.dq_category_values v CROSS JOIN (SELECT nr = MAX(n_rows) FROM dbo.dq_column_profile WHERE table_name=~{t}~) r WHERE v.table_name=~{t}~ AND v.column_name=~{c}~';
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(@tpl,'{t}',tbl),'{c}',col) FROM #cols WHERE kind='char';
/* 2.8 cross-table reconciliation and calendar gaps */
INSERT #stmts(txt)
SELECT REPLACE(@ins + N'SELECT ~Business rule~,~Fact_Flight~,~revenue_usd~,~Flight revenue differs from the sum of its booking revenue (> $1)~, COUNT_BIG(CASE WHEN ABS(ISNULL(f.revenue_usd,0) - ISNULL(b.rev,0)) > 1 THEN 1 END), COUNT_BIG(*) FROM ' + f.src + N' f LEFT JOIN (SELECT flight_key, rev = SUM(revenue_usd) FROM ' + b.src + N' GROUP BY flight_key) b ON b.flight_key = f.flight_key', '~', '''')
FROM #tbl f JOIN #tbl b ON b.tbl = 'Fact_Booking' WHERE f.tbl = 'Fact_Flight';
INSERT #stmts(txt)
SELECT REPLACE(@ins + N'SELECT ~Date quality~,~Dim_Date~,~' + c.col + N'~,~Missing calendar days (gaps in the date dimension)~, DATEDIFF(DAY, MIN(' + c.q + N'), MAX(' + c.q + N')) + 1 - COUNT(DISTINCT ' + c.q + N'), DATEDIFF(DAY, MIN(' + c.q + N'), MAX(' + c.q + N')) + 1 FROM ' + c.src, '~', '''')
FROM #cols c WHERE c.tbl = 'Dim_Date' AND c.kind = 'date' AND c.column_id = (SELECT MIN(column_id) FROM #cols z WHERE z.tbl='Dim_Date' AND z.kind='date');
/* 2.9 business rules (a rule that names a missing column is skipped and listed) */
CREATE TABLE #rules(tbl SYSNAME, name NVARCHAR(250), pred NVARCHAR(MAX));
INSERT #rules VALUES
('Fact_Flight','Scheduled arrival not after scheduled departure','scheduled_arrival <= scheduled_departure'),
('Fact_Flight','Actual arrival before actual departure','actual_arrival < actual_departure'),
('Fact_Flight','Passengers boarded exceed seats offered','passengers_boarded > seats_offered'),
('Fact_Flight','Passengers flown exceed seats offered','passengers_flown > seats_offered'),
('Fact_Flight','Tickets sold exceed seats offered','tickets_sold > seats_offered'),
('Fact_Flight','Weather severity outside 0-10','weather_severity NOT BETWEEN 0 AND 10'),
('Fact_Flight','Info: crew duty above duty limit (real safety signal - keep)','crew_duty_hours > crew_duty_limit_hours'),
('Fact_Flight','Departure delay inconsistent with actual vs scheduled times','ABS(DATEDIFF(MINUTE, scheduled_departure, actual_departure) - dep_delay_min) > 1'),
('Fact_Flight','Arrival delay inconsistent with actual vs scheduled times','ABS(DATEDIFF(MINUTE, scheduled_arrival, actual_arrival) - arr_delay_min) > 1'),
('Fact_Flight','Completed flight without actual arrival','status = ~Completed~ AND actual_arrival IS NULL'),
('Fact_Flight','Completed flight without passengers_boarded','status = ~Completed~ AND passengers_boarded IS NULL'),
('Fact_Flight','Cancelled flight carries an actual departure','status = ~Cancelled~ AND actual_departure IS NOT NULL'),
('Fact_Flight','Incident flagged but incident_type missing / None','ISNULL(CAST(incident_flag AS NVARCHAR(10)),~~) IN (~1~,~Y~,~True~) AND (incident_type IS NULL OR incident_type IN (~~,~None~))'),
('Fact_Flight','Incident type present but incident_flag is 0','ISNULL(CAST(incident_flag AS NVARCHAR(10)),~~) IN (~0~,~N~,~False~) AND incident_type IS NOT NULL AND incident_type NOT IN (~~,~None~)'),
('Fact_Flight','Negative revenue or total cost','revenue_usd < 0 OR total_cost_usd < 0'),
('Fact_Flight','Net profit <> revenue minus total cost (> $1)','ABS(net_profit_usd - (revenue_usd - total_cost_usd)) > 1'),
('Fact_Flight','Net profit margin above 100%','net_profit_margin > 1'),
('Fact_Flight','Extreme loss: margin below -500%','net_profit_margin < -5'),
('Fact_Flight','Completed flight with zero revenue','status = ~Completed~ AND revenue_usd = 0'),
('Fact_Flight','Completed / diverted flight with revenue but no margin','status IN (~Completed~,~Diverted~) AND revenue_usd > 0 AND net_profit_margin IS NULL'),
('Fact_Flight','last_maintenance_date after scheduled departure','last_maintenance_date > CAST(scheduled_departure AS DATE)'),
('Fact_Flight','Negative days since maintenance','days_since_maintenance < 0'),
('Fact_Flight','Scheduled departure after 2025-04-30 (outside data window)','scheduled_departure > ~2025-04-30~'),
('Fact_Flight','dep_date_key does not match scheduled_departure','scheduled_departure IS NOT NULL AND dep_date_key <> YEAR(scheduled_departure)*10000 + MONTH(scheduled_departure)*100 + DAY(scheduled_departure)'),
('Fact_Booking','Fare zero or negative','fare_usd <= 0'),
('Fact_Booking','Taxes exceed fare','tax_usd > fare_usd'),
('Fact_Booking','Booking made after flight departure (lead_days < 0)','lead_days < 0'),
('Fact_Booking','payment_attempts outside 1-10','payment_attempts NOT BETWEEN 1 AND 10'),
('Fact_Booking','Negative revenue','revenue_usd < 0'),
('Fact_Booking','Revenue booking with zero revenue','is_revenue_booking = 1 AND revenue_usd <= 0'),
('Fact_Booking','Fraud booking counted as revenue','is_fraud = 1 AND is_revenue_booking = 1'),
('Fact_Booking','FX rate zero or negative','fx_rate <= 0'),
('Fact_Booking','Booking timestamp after 2025-01-01','booking_ts > ~2025-01-01~'),
('Fact_Booking','Info: fraud label NULL (expected for the last 45 days, label lag)','is_fraud IS NULL'),
('Fact_Booking','Info: fare imputed during cleaning','fare_corrected = 1'),
('Fact_Booking','booking_date_key does not match booking_ts','booking_ts IS NOT NULL AND booking_date_key <> YEAR(booking_ts)*10000 + MONTH(booking_ts)*100 + DAY(booking_ts)'),
('Fact_Payment','Payment amount zero or negative','amount_usd <= 0 OR amount_local <= 0'),
('Fact_Payment','attempt_no below 1','attempt_no < 1'),
('Fact_Payment','Payment timestamp after 2025-01-01','payment_ts > ~2025-01-01~'),
('Fact_Payment','payment_date_key does not match payment_ts','payment_ts IS NOT NULL AND payment_date_key <> YEAR(payment_ts)*10000 + MONTH(payment_ts)*100 + DAY(payment_ts)'),
('Fact_Feedback','overall_satisfaction outside 1-10','overall_satisfaction NOT BETWEEN 1 AND 10'),
('Fact_Feedback','Sub-rating outside 1-5 (any of 6 rating columns)','seat_comfort NOT BETWEEN 1 AND 5 OR food_quality NOT BETWEEN 1 AND 5 OR entertainment NOT BETWEEN 1 AND 5 OR crew_service NOT BETWEEN 1 AND 5 OR cleanliness NOT BETWEEN 1 AND 5 OR punctuality_rating NOT BETWEEN 1 AND 5'),
('Fact_Feedback','NPS score outside 0-10','nps_score NOT BETWEEN 0 AND 10'),
('Fact_Ticket','CSAT outside 1-5','csat NOT BETWEEN 1 AND 5'),
('Fact_Ticket','Negative resolution hours','resolution_hours < 0'),
('Fact_Maintenance','Duration zero or negative','duration_hours <= 0'),
('Fact_Maintenance','Maintenance cost negative','cost_usd < 0'),
('Fact_Maintenance','Maintenance overrun beyond +/- 365 days','ABS(overrun_days) > 365'),
('Fact_Redemption','Points redeemed exceed balance before redemption','points_redeemed > points_balance_before'),
('Fact_Redemption','Points redeemed zero or negative','points_redeemed <= 0'),
('Fact_Redemption','Redemption value zero or negative','value_usd <= 0'),
('Fact_Redemption','Redemption timestamp after 2025-01-01','redemption_ts > ~2025-01-01~'),
('Fact_AccountEvent','Event timestamp after 2025-01-01','event_ts > ~2025-01-01~'),
('Fact_RouteSearch','Zero total searches','total_searches = 0'),
('Fact_RouteSearch','unique_visitors exceed total searches','unique_visitors > total_searches'),
('Fact_RouteSearch','Average quoted fare zero or negative','avg_quoted_fare_usd <= 0'),
('Fact_RouteSearch','Origin equals destination','origin = destination'),
('Fact_ChannelMonthly','Commission rate outside 0-100%','commission_rate_pct NOT BETWEEN 0 AND 100'),
('Fact_FxRate','usd_rate zero or negative','usd_rate <= 0'),
('Dim_Customer','Impossible age (under 16 or over 100 at 2024-12-31)','DATEDIFF(YEAR, date_of_birth, ~2024-12-31~) NOT BETWEEN 16 AND 100'),
('Dim_Customer','Malformed e-mail address','email IS NOT NULL AND (email NOT LIKE ~%_@_%.__%~ OR email LIKE ~% %~)'),
('Dim_Customer','signup_date after snapshot date 2024-12-31','signup_date > ~2024-12-31~'),
('Dim_Airport','Latitude / longitude out of range','lat NOT BETWEEN -90 AND 90 OR lon NOT BETWEEN -180 AND 180'),
('Dim_Airport','IATA code not 3 upper-case letters','iata COLLATE Latin1_General_100_BIN2 NOT LIKE ~[A-Z][A-Z][A-Z]~'),
('Dim_Route','Origin equals destination','route_key <> -1 AND origin = destination'),
('Dim_Route','Distance zero or negative','distance_km <= 0'),
('Dim_Aircraft','Seats outside 1-600','seats NOT BETWEEN 1 AND 600'),
('Dim_Aircraft','Aircraft age outside 0-40 years','age_years NOT BETWEEN 0 AND 40');
INSERT #stmts(txt)
SELECT REPLACE(REPLACE(REPLACE(REPLACE(@ins + N'SELECT ~Business rule~,~{t}~,~(rule)~,~{n}~, COUNT_BIG(CASE WHEN {p} THEN 1 END), COUNT_BIG(*) FROM {s}',
   '{n}', r.name), '{t}', t.tbl), '{p}', r.pred), '{s}', t.src)
FROM #rules r JOIN #tbl t ON t.tbl = r.tbl;
/* =====================================================================
 3. EXECUTE all statements in order (failures are logged, never fatal)
 ===================================================================== */
DECLARE @id INT = 0, @txt NVARCHAR(MAX);
WHILE 1 = 1
BEGIN
  SELECT TOP (1) @id = id, @txt = REPLACE(txt, '~', '''') FROM #stmts WHERE id > @id ORDER BY id;
  IF @@ROWCOUNT = 0 BREAK;
  BEGIN TRY
    EXEC (@txt);
  END TRY
  BEGIN CATCH
    IF ERROR_NUMBER() IN (207, 208)
      INSERT #skipped VALUES (@id, ERROR_MESSAGE(), LEFT(@txt, 300));
    ELSE
      INSERT #errs VALUES (@id, ERROR_MESSAGE(), LEFT(@txt, 600));
  END CATCH
END

INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Completeness', table_name, column_name, 'NULL / missing value', n_null, n_rows FROM dbo.dq_column_profile;
INSERT dbo.dq_audit_results(check_group,table_name,column_name,check_name,issue_rows,total_rows)
SELECT 'Consistency', table_name, column_name, 'Info: constant column (single distinct value) - no predictive value', n_rows, n_rows
FROM dbo.dq_column_profile WHERE n_distinct = 1 AND n_null = 0 AND n_rows > 1 AND kind <> 'key';
SELECT table_name, row_count = MAX(n_rows) INTO dbo.dq_row_counts FROM dbo.dq_column_profile GROUP BY table_name;

UPDATE dbo.dq_audit_results
SET severity = CASE
  WHEN issue_rows = 0                                          THEN 'Pass'
  WHEN check_name LIKE 'Info: unknown-member%'                 THEN CASE WHEN issue_pct >= 10 THEN 'Medium' ELSE 'Info' END
  WHEN check_name LIKE 'Info:%'                                THEN 'Info'
  WHEN check_group = 'Schema'                                  THEN CASE WHEN check_name LIKE 'Table has no primary key%' THEN 'High' ELSE 'Low' END
  WHEN check_group IN ('Duplicates','Referential integrity')   THEN 'High'
  WHEN check_group = 'Completeness'                            THEN CASE WHEN issue_pct >= 25 THEN 'High' WHEN issue_pct >= 5 THEN 'Medium' ELSE 'Low' END
  WHEN issue_pct >= 5                                          THEN 'High'
  WHEN issue_pct >= 1                                          THEN 'Medium'
  ELSE 'Low' END;
/* =====================================================================
 4. RESULTS
 ===================================================================== */
SELECT TOP (60) severity, check_group, table_name, column_name, check_name, issue_rows, total_rows, issue_pct
FROM dbo.dq_audit_results
WHERE severity IN ('High','Medium','Low','Info')
ORDER BY CASE severity WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 WHEN 'Info' THEN 3 ELSE 4 END, issue_pct DESC;
SELECT t.kind, t.sch AS [schema], t.tbl AS table_name, r.row_count,
   checks_run  = COUNT(a.check_id),
   with_issues = SUM(CASE WHEN a.issue_rows > 0 AND a.severity <> 'Info' THEN 1 ELSE 0 END),
   high        = SUM(CASE WHEN a.severity = 'High'   THEN 1 ELSE 0 END),
   medium      = SUM(CASE WHEN a.severity = 'Medium' THEN 1 ELSE 0 END),
   low         = SUM(CASE WHEN a.severity = 'Low'    THEN 1 ELSE 0 END)
FROM #tbl t
LEFT JOIN dbo.dq_row_counts r     ON r.table_name = t.tbl
LEFT JOIN dbo.dq_audit_results a  ON a.table_name = t.tbl
GROUP BY t.kind, t.sch, t.tbl, r.row_count
ORDER BY t.kind DESC, t.tbl;
SELECT check_group, checks = COUNT(*), passed = SUM(CASE WHEN severity = 'Pass' THEN 1 ELSE 0 END),
   with_issues = SUM(CASE WHEN issue_rows > 0 AND severity <> 'Info' THEN 1 ELSE 0 END),
   high = SUM(CASE WHEN severity = 'High' THEN 1 ELSE 0 END),
   medium = SUM(CASE WHEN severity = 'Medium' THEN 1 ELSE 0 END),
   total_issue_rows = SUM(CASE WHEN severity <> 'Info' THEN issue_rows ELSE 0 END)
FROM dbo.dq_audit_results GROUP BY check_group ORDER BY high DESC, total_issue_rows DESC;
IF EXISTS (SELECT 1 FROM #errs)    SELECT id, err, statement_start = txt FROM #errs ORDER BY id;
IF EXISTS (SELECT 1 FROM #skipped) SELECT id, why, statement_start = txt FROM #skipped ORDER BY id;

 DRILL-DOWN (run on demand)
```
---

## 5. Data Cleaning and Error Checking

Script: `sql/02_data_cleaning.sql`. It reads `dq_audit_results` and **only fixes the problems the audit found**. Nothing disappears silently:
- The first run copies every table to schema `bkp`, so the original is always there.
- `dq_audit_before` keeps the audit from before cleaning.
- `dq_cleaning_log` records the rows changed by every step.

**Decisions**

| Problem | Fix |
|---|---|
| Leading and trailing spaces | Trimmed |
| Blank text and placeholders (`N/A`, `NULL`, `?`) | Set to NULL |
| Spelling and case variants | Mapped to the most frequent spelling |
| Whole-row duplicates and duplicate business keys | Kept the first row, deleted the rest |
| Impossible dates | Set to NULL, not guessed |
| Negatives where they cannot exist | Absolute value |
| Extreme outliers (above 3 x P99) | Replaced with the column median |
| Business-rule breaks | Recomputed, capped or set to NULL |
| Orphan foreign keys | Pointed to an unknown member (-1) or NULL |
| Missing values | Left as NULL on purpose and imputed later in Python on train only |

**Result:** the script finishes with a before-and-after audit and validation checks. `dq_cleaning_log` shows the rows changed by every step.

### Code: data cleaning and error checking (T-SQL)

```sql
USE Aurelia_Airways;
SET NOCOUNT ON;
SET ANSI_WARNINGS OFF;
IF OBJECT_ID('dbo.dq_audit_results') IS NULL
  THROW 50001, 'dbo.dq_audit_results not found. Run Step 1 (data quality audit) first.', 1;
DROP TABLE IF EXISTS #c_tbl, #c_cols, #c_fk, #c_fixes, #c_stmts;
DROP TABLE IF EXISTS dbo.dq_cleaning_log;
CREATE TABLE dbo.dq_cleaning_log(
  log_id INT IDENTITY(1,1) PRIMARY KEY, step INT, step_name VARCHAR(40),
  table_name VARCHAR(128), column_name VARCHAR(200), action NVARCHAR(300),
  rows_changed BIGINT, status VARCHAR(80), run_at DATETIME2 DEFAULT SYSDATETIME());
CREATE TABLE #c_stmts(id INT IDENTITY(1,1), step INT, tbl VARCHAR(128), col VARCHAR(200), action NVARCHAR(300), txt NVARCHAR(MAX));
IF OBJECT_ID('dbo.dq_audit_before') IS NULL SELECT * INTO dbo.dq_audit_before FROM dbo.dq_audit_results;   -- snapshot before cleaning
IF SCHEMA_ID('bkp') IS NULL EXEC('CREATE SCHEMA bkp');
=====================================================================
 BUILD STATEMENTS   (~ = single quote;  every statement ends with SET @n = @@ROWCOUNT)
===================================================================== */
DECLARE @tpl NVARCHAR(MAX), @ml NVARCHAR(MAX) = N'~NULL~,~N/A~,~NA~,~NAN~,~-~,~?~,~#N/A~,~MISSING~';
/* 0  backup (first run only) */
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 0, tbl, NULL, N'Backup copy to bkp schema (first run only)',
   N'IF OBJECT_ID(~bkp.' + tbl + N'~) IS NULL SELECT * INTO bkp.' + QUOTENAME(tbl) + N' FROM ' + src + N'; SET @n = @@ROWCOUNT;'
FROM #c_tbl;
/* 1  trim spaces */
SET @tpl = N'UPDATE {s} SET {q} = LTRIM(RTRIM({q})) WHERE DATALENGTH({q}) <> DATALENGTH(LTRIM(RTRIM({q}))); SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 1, c.tbl, c.col, N'Trim leading / trailing spaces', REPLACE(REPLACE(@tpl,'{s}',c.src),'{q}',c.q)
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name = 'Leading / trailing spaces';
/* 2  blank / placeholder text -> NULL */
SET @tpl = N'UPDATE {s} SET {q} = NULL WHERE LTRIM(RTRIM({q})) = ~~ OR UPPER(LTRIM(RTRIM({q}))) IN (' + @ml + N'); SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 2, c.tbl, c.col, N'Blank / placeholder text -> NULL', REPLACE(REPLACE(@tpl,'{s}',c.src),'{q}',c.q)
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name LIKE 'Blank / placeholder%';
/* 3  spelling / case variants -> most frequent spelling */
SET @tpl = N';WITH g AS (SELECT norm = UPPER(LTRIM(RTRIM({q}))), v = {q} COLLATE Latin1_General_100_BIN2, n = COUNT_BIG(*) FROM {s} WHERE {q} IS NOT NULL GROUP BY UPPER(LTRIM(RTRIM({q}))), {q} COLLATE Latin1_General_100_BIN2), '
    + N'r AS (SELECT norm, v, rk = ROW_NUMBER() OVER (PARTITION BY norm ORDER BY n DESC, v) FROM g) '
    + N'UPDATE t SET t.{q} = r.v FROM {s} t JOIN r ON r.rk = 1 AND r.norm = UPPER(LTRIM(RTRIM(t.{q}))) WHERE t.{q} COLLATE Latin1_General_100_BIN2 <> r.v; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 3, c.tbl, c.col, N'Standardise spelling / case to the most frequent form', REPLACE(REPLACE(@tpl,'{s}',c.src),'{q}',c.q)
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name LIKE 'Spelling / case variants%';
/* 4  duplicates */
SET @tpl = N';WITH x AS (SELECT rn = ROW_NUMBER() OVER (PARTITION BY CONCAT({cl}) ORDER BY {pk}) FROM {s}) DELETE FROM x WHERE rn > 1; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 4, t.tbl, NULL, N'Delete whole-row duplicates (keep first)',
   REPLACE(REPLACE(REPLACE(@tpl,'{cl}',x.cl),'{pk}',x.pk),'{s}',t.src)
FROM #c_todo a JOIN #c_tbl t ON t.tbl = a.table_name
CROSS APPLY (SELECT cl = STUFF((SELECT ',~|~,' + c.q FROM #c_cols c WHERE c.tbl = t.tbl AND c.is_pk = 0 ORDER BY c.column_id FOR XML PATH('')),1,5,'') + ',~|~',
          pk = (SELECT TOP 1 c.q FROM #c_cols c WHERE c.tbl = t.tbl AND c.is_pk = 1 ORDER BY c.column_id)) x
WHERE a.check_name LIKE 'Whole-row duplicates%' AND x.pk IS NOT NULL;
SET @tpl = N';WITH x AS (SELECT rn = ROW_NUMBER() OVER (PARTITION BY {k} ORDER BY {pk}) FROM {s} WHERE {nn}) DELETE FROM x WHERE rn > 1; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 4, t.tbl, a.column_name, N'Delete duplicate key rows (keep first)',
   REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{k}',a.column_name),'{nn}',REPLACE(a.column_name,',',' IS NOT NULL AND ') + ' IS NOT NULL'),'{pk}',x.pk),'{s}',t.src)
FROM #c_todo a JOIN #c_tbl t ON t.tbl = a.table_name
CROSS APPLY (SELECT pk = (SELECT TOP 1 c.q FROM #c_cols c WHERE c.tbl = t.tbl AND c.is_pk = 1 ORDER BY c.column_id)) x
WHERE (a.check_name LIKE 'Duplicate business key%' OR a.check_name LIKE 'Duplicate composite natural key%')
 AND a.issue_pct < 10 AND x.pk IS NOT NULL
 AND NOT EXISTS (SELECT 1 FROM #c_cols z WHERE z.tbl = t.tbl AND z.is_pk = 1 AND a.column_name = z.col);
/* 5  impossible dates -> NULL */
SET @tpl = N'UPDATE {s} SET {q} = NULL WHERE {q} < ~{lo}~ OR {q} >= ~2027-01-01~; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 5, c.tbl, c.col, N'Out-of-range date -> NULL', REPLACE(REPLACE(REPLACE(@tpl,'{s}',c.src),'{q}',c.q),'{lo}',SUBSTRING(a.check_name,14,10))
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name LIKE 'Date outside %';
/* 6  negatives -> absolute value */
SET @tpl = N'UPDATE {s} SET {q} = ABS({q}) WHERE {q} < 0; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 6, c.tbl, c.col, N'Negative value -> absolute value', REPLACE(REPLACE(@tpl,'{s}',c.src),'{q}',c.q)
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name LIKE 'Negative value where%';
/* 7  outliers (> 3 x P99) -> median */
SET @tpl = N'UPDATE t SET t.{q} = ROUND(p.median_v, {r}) FROM {s} t CROSS JOIN (SELECT median_v, p99_v FROM dbo.dq_numeric_profile WHERE table_name = ~{t}~ AND column_name = ~{c}~) p WHERE p.p99_v > 0 AND t.{q} > 3 * p.p99_v; SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 7, c.tbl, c.col, N'Outlier (> 3 x P99) -> column median',
   REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{r}',CASE WHEN c.dt IN ('tinyint','smallint','int','bigint') THEN '0' ELSE '4' END),'{s}',c.src),'{q}',c.q),'{t}',c.tbl),'{c}',c.col)
FROM #c_todo a JOIN #c_cols c ON c.tbl = a.table_name AND c.col = a.column_name WHERE a.check_name LIKE 'Value above 3 x%';
/* 8  business-rule fixes.  always = 1 -> also applied when the audit found nothing (keeps derived columns consistent
   after steps 6 and 7).  Names match the Step 1 audit exactly. */
CREATE TABLE #c_fixes(tbl SYSNAME, name NVARCHAR(250), sql_text NVARCHAR(MAX), always BIT);
INSERT #c_fixes VALUES
('Fact_Flight','Scheduled arrival not after scheduled departure','UPDATE {s} SET scheduled_arrival = scheduled_departure, scheduled_departure = scheduled_arrival WHERE scheduled_arrival < scheduled_departure',0),
('Fact_Flight','Actual arrival before actual departure','UPDATE {s} SET actual_arrival = actual_departure, actual_departure = actual_arrival WHERE actual_arrival < actual_departure',0),
('Fact_Flight','Passengers boarded exceed seats offered','UPDATE {s} SET passengers_boarded = seats_offered WHERE passengers_boarded > seats_offered',0),
('Fact_Flight','Passengers flown exceed seats offered','UPDATE {s} SET passengers_flown = seats_offered WHERE passengers_flown > seats_offered',0),
('Fact_Flight','Weather severity outside 0-10','UPDATE {s} SET weather_severity = NULL WHERE weather_severity NOT BETWEEN 0 AND 10',0),
('Fact_Flight','Departure delay inconsistent with actual vs scheduled times','UPDATE {s} SET dep_delay_min = DATEDIFF(MINUTE, scheduled_departure, actual_departure) WHERE ABS(DATEDIFF(MINUTE, scheduled_departure, actual_departure) - dep_delay_min) > 1',0),
('Fact_Flight','Arrival delay inconsistent with actual vs scheduled times','UPDATE {s} SET arr_delay_min = DATEDIFF(MINUTE, scheduled_arrival, actual_arrival) WHERE ABS(DATEDIFF(MINUTE, scheduled_arrival, actual_arrival) - arr_delay_min) > 1',0),
('Fact_Flight','Cancelled flight carries an actual departure','UPDATE {s} SET actual_departure = NULL, actual_arrival = NULL WHERE status = ~Cancelled~ AND actual_departure IS NOT NULL',0),
('Fact_Flight','last_maintenance_date after scheduled departure','UPDATE {s} SET last_maintenance_date = NULL WHERE last_maintenance_date > CAST(scheduled_departure AS DATE)',0),
('Fact_Flight','Negative days since maintenance','UPDATE {s} SET days_since_maintenance = CASE WHEN last_maintenance_date IS NULL THEN NULL ELSE DATEDIFF(DAY, last_maintenance_date, scheduled_departure) END WHERE days_since_maintenance < 0',0),
('Fact_Flight','dep_date_key does not match scheduled_departure','UPDATE {s} SET dep_date_key = YEAR(scheduled_departure)*10000 + MONTH(scheduled_departure)*100 + DAY(scheduled_departure) WHERE scheduled_departure IS NOT NULL AND dep_date_key <> YEAR(scheduled_departure)*10000 + MONTH(scheduled_departure)*100 + DAY(scheduled_departure)',0),
('Fact_Flight','Net profit <> revenue minus total cost (> $1)','UPDATE {s} SET net_profit_usd = revenue_usd - total_cost_usd WHERE ABS(net_profit_usd - (revenue_usd - total_cost_usd)) > 1',1),
('Fact_Flight','Net profit margin above 100%','UPDATE {s} SET net_profit_margin = CASE WHEN revenue_usd > 0 AND net_profit_usd / revenue_usd <= 1 THEN net_profit_usd / revenue_usd END WHERE net_profit_margin > 1',0),
('Fact_Booking','Taxes exceed fare','UPDATE {s} SET tax_usd = ROUND(0.13 * fare_usd, 2) WHERE tax_usd > fare_usd',0),
('Fact_Booking','payment_attempts outside 1-10','UPDATE {s} SET payment_attempts = CASE WHEN payment_attempts < 1 THEN 1 ELSE 10 END WHERE payment_attempts NOT BETWEEN 1 AND 10',0),
('Fact_Booking','FX rate zero or negative','UPDATE {s} SET fx_rate = NULL WHERE fx_rate <= 0',0),
('Fact_Booking','Fraud booking counted as revenue','UPDATE {s} SET is_revenue_booking = 0, revenue_usd = 0 WHERE is_fraud = 1 AND is_revenue_booking = 1',0),
('Fact_Booking','booking_date_key does not match booking_ts','UPDATE {s} SET booking_date_key = YEAR(booking_ts)*10000 + MONTH(booking_ts)*100 + DAY(booking_ts) WHERE booking_ts IS NOT NULL AND booking_date_key <> YEAR(booking_ts)*10000 + MONTH(booking_ts)*100 + DAY(booking_ts)',0),
('Fact_Payment','attempt_no below 1','UPDATE {s} SET attempt_no = 1 WHERE attempt_no < 1',0),
('Fact_Payment','payment_date_key does not match payment_ts','UPDATE {s} SET payment_date_key = YEAR(payment_ts)*10000 + MONTH(payment_ts)*100 + DAY(payment_ts) WHERE payment_ts IS NOT NULL AND payment_date_key <> YEAR(payment_ts)*10000 + MONTH(payment_ts)*100 + DAY(payment_ts)',0),
('Fact_Feedback','overall_satisfaction outside 1-10','UPDATE {s} SET overall_satisfaction = NULL WHERE overall_satisfaction NOT BETWEEN 1 AND 10',0),
('Fact_Feedback','Sub-rating outside 1-5 (any of 6 rating columns)','UPDATE {s} SET seat_comfort = CASE WHEN seat_comfort BETWEEN 1 AND 5 THEN seat_comfort END, food_quality = CASE WHEN food_quality BETWEEN 1 AND 5 THEN food_quality END, entertainment = CASE WHEN entertainment BETWEEN 1 AND 5 THEN entertainment END, crew_service = CASE WHEN crew_service BETWEEN 1 AND 5 THEN crew_service END, cleanliness = CASE WHEN cleanliness BETWEEN 1 AND 5 THEN cleanliness END, punctuality_rating = CASE WHEN punctuality_rating BETWEEN 1 AND 5 THEN punctuality_rating END WHERE seat_comfort NOT BETWEEN 1 AND 5 OR food_quality NOT BETWEEN 1 AND 5 OR entertainment NOT BETWEEN 1 AND 5 OR crew_service NOT BETWEEN 1 AND 5 OR cleanliness NOT BETWEEN 1 AND 5 OR punctuality_rating NOT BETWEEN 1 AND 5',0),
('Fact_Feedback','NPS score outside 0-10','UPDATE {s} SET nps_score = NULL WHERE nps_score NOT BETWEEN 0 AND 10',0),
('Fact_Ticket','CSAT outside 1-5','UPDATE {s} SET csat = NULL WHERE csat NOT BETWEEN 1 AND 5',0),
('Fact_Maintenance','Duration zero or negative','UPDATE {s} SET duration_hours = NULL WHERE duration_hours <= 0',0),
('Fact_RouteSearch','unique_visitors exceed total searches','UPDATE {s} SET unique_visitors = total_searches WHERE unique_visitors > total_searches',0),
('Fact_ChannelMonthly','Commission rate outside 0-100%','UPDATE {s} SET commission_rate_pct = NULL WHERE commission_rate_pct NOT BETWEEN 0 AND 100',0),
('Fact_FxRate','usd_rate zero or negative','UPDATE {s} SET usd_rate = NULL WHERE usd_rate <= 0',0),
('Dim_Customer','Impossible age (under 16 or over 100 at 2024-12-31)','UPDATE {s} SET date_of_birth = NULL WHERE DATEDIFF(YEAR, date_of_birth, ~2024-12-31~) NOT BETWEEN 16 AND 100',0),
('Dim_Customer','Malformed e-mail address','UPDATE {s} SET email = NULL WHERE email IS NOT NULL AND (email NOT LIKE ~%_@_%.__%~ OR email LIKE ~% %~)',0),
('Dim_Customer','signup_date after snapshot date 2024-12-31','UPDATE {s} SET signup_date = NULL WHERE signup_date > ~2024-12-31~',0),
('Dim_Airport','Latitude / longitude out of range','UPDATE {s} SET lat = CASE WHEN lat BETWEEN -90 AND 90 THEN lat END, lon = CASE WHEN lon BETWEEN -180 AND 180 THEN lon END WHERE lat NOT BETWEEN -90 AND 90 OR lon NOT BETWEEN -180 AND 180',0),
('Dim_Airport','IATA code not 3 upper-case letters','UPDATE {s} SET iata = UPPER(LTRIM(RTRIM(iata))) WHERE iata COLLATE Latin1_General_100_BIN2 NOT LIKE ~[A-Z][A-Z][A-Z]~ AND UPPER(LTRIM(RTRIM(iata))) COLLATE Latin1_General_100_BIN2 LIKE ~[A-Z][A-Z][A-Z]~',0),
('Dim_Route','Distance zero or negative','UPDATE {s} SET distance_km = NULL WHERE distance_km <= 0',0),
('Dim_Aircraft','Seats outside 1-600','UPDATE {s} SET seats = NULL WHERE seats NOT BETWEEN 1 AND 600',0),
('Dim_Aircraft','Aircraft age outside 0-40 years','UPDATE {s} SET age_years = NULL WHERE age_years NOT BETWEEN 0 AND 40',0);
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 8, t.tbl, NULL, f.name, REPLACE(f.sql_text, '{s}', t.src) + N'; SET @n = @@ROWCOUNT;'
FROM #c_fixes f JOIN #c_tbl t ON t.tbl = f.tbl
WHERE f.always = 1 OR EXISTS (SELECT 1 FROM #c_todo a WHERE a.table_name = f.tbl AND a.check_name = f.name);
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 8, t.tbl, N'net_profit_margin', N'Recompute margin = net profit / revenue (completed / diverted flights)',
   N'UPDATE ' + t.src + N' SET net_profit_margin = CASE WHEN net_profit_usd / revenue_usd BETWEEN -50 AND 1 THEN net_profit_usd / revenue_usd END WHERE status IN (~Completed~,~Diverted~) AND revenue_usd > 0 AND (net_profit_margin IS NULL OR ABS(net_profit_margin - net_profit_usd / NULLIF(revenue_usd, 0)) > 0.001); SET @n = @@ROWCOUNT;'
FROM #c_tbl t WHERE t.tbl = 'Fact_Flight';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 8, f.tbl, N'revenue_usd', N'Flight revenue = sum of its booking revenue',
   N'UPDATE f SET f.revenue_usd = ISNULL(b.rev, 0) FROM ' + f.src + N' f LEFT JOIN (SELECT flight_key, rev = SUM(revenue_usd) FROM ' + b.src + N' GROUP BY flight_key) b ON b.flight_key = f.flight_key WHERE ABS(ISNULL(f.revenue_usd,0) - ISNULL(b.rev,0)) > 1; SET @n = @@ROWCOUNT;'
FROM #c_tbl f JOIN #c_tbl b ON b.tbl = 'Fact_Booking'
WHERE f.tbl = 'Fact_Flight' AND EXISTS (SELECT 1 FROM #c_todo a WHERE a.table_name = 'Fact_Flight' AND a.check_name LIKE 'Flight revenue differs%');
/* 9  orphan foreign keys -> unknown member (-1) when the parent has one, otherwise NULL */
SET @tpl = N'UPDATE c SET c.{cq} = {repl} FROM {s} c WHERE c.{cq} IS NOT NULL AND NOT EXISTS (SELECT 1 FROM {ps} p WHERE p.{pq} = c.{cq}); SET @n = @@ROWCOUNT;';
INSERT #c_stmts(step,tbl,col,action,txt)
SELECT 9, f.child, f.col, N'Orphan key -> unknown member (-1) or NULL',
   REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(@tpl,'{repl}',
      CASE WHEN f.cdt IN ('tinyint','smallint','int','bigint') AND f.pdt IN ('tinyint','smallint','int','bigint')
        THEN 'CASE WHEN EXISTS (SELECT 1 FROM ' + f.parent_src + ' WHERE ' + f.pq + ' = -1) THEN -1 END' ELSE 'NULL' END),
      '{cq}',f.cq),'{pq}',f.pq),'{ps}',f.parent_src),'{s}',f.child_src)
FROM #c_fk f JOIN #c_todo a ON a.table_name = f.child AND a.column_name = f.col AND a.check_name LIKE 'Orphan key%' + f.parent + '.' + f.pcol;
/* =====================================================================
 EXECUTE in order, log every action
 ===================================================================== */
DECLARE @id INT = 0, @step INT, @t VARCHAR(128), @c VARCHAR(200), @act NVARCHAR(300), @txt NVARCHAR(MAX), @n BIGINT;
DECLARE @names TABLE(step INT, nm VARCHAR(40));
INSERT @names VALUES (0,'Backup'),(1,'Trim spaces'),(2,'Blank to NULL'),(3,'Standardise spelling'),(4,'Remove duplicates'),
          (5,'Impossible dates'),(6,'Negatives'),(7,'Outliers'),(8,'Business rules'),(9,'Orphan keys');
WHILE 1 = 1
BEGIN
  SELECT TOP (1) @id = id, @step = step, @t = tbl, @c = col, @act = action, @txt = REPLACE(txt, '~', '''')
  FROM #c_stmts WHERE id > @id ORDER BY id;
  IF @@ROWCOUNT = 0 BREAK;
  SET @n = 0;
  BEGIN TRY
    EXEC sp_executesql @txt, N'@n BIGINT OUTPUT', @n OUTPUT;
    INSERT dbo.dq_cleaning_log(step, step_name, table_name, column_name, action, rows_changed, status)
    SELECT @step, nm, @t, @c, @act, @n, 'Done' FROM @names WHERE step = @step;
  END TRY
  BEGIN CATCH
    INSERT dbo.dq_cleaning_log(step, step_name, table_name, column_name, action, rows_changed, status)
    SELECT @step, nm, @t, @c, @act, 0,
       CASE WHEN ERROR_NUMBER() IN (207, 208) THEN 'Skipped (column / table not found)'
          WHEN ERROR_NUMBER() IN (515, 547)  THEN 'Skipped (NOT NULL / constraint)'
          ELSE LEFT('FAILED: ' + ERROR_MESSAGE(), 80) END
    FROM @names WHERE step = @step;
  END CATCH
END
/* =====================================================================
 RESULTS
 ===================================================================== */
SELECT step, step_name, table_name, column_name, action, rows_changed
FROM dbo.dq_cleaning_log WHERE rows_changed > 0 AND step > 0 ORDER BY step, table_name, column_name;
SELECT step, step_name, actions_run = COUNT(*), actions_with_changes = SUM(CASE WHEN rows_changed > 0 THEN 1 ELSE 0 END), rows_changed = SUM(rows_changed)
FROM dbo.dq_cleaning_log WHERE step > 0 GROUP BY step, step_name ORDER BY step;
SELECT t.tbl AS table_name, rows_before = bp.n, rows_after = ap.n, rows_removed = bp.n - ap.n
FROM #c_tbl t
CROSS APPLY (SELECT n = SUM(p.rows) FROM sys.partitions p WHERE p.object_id = t.obj AND p.index_id IN (0,1)) ap
CROSS APPLY (SELECT n = SUM(p.rows) FROM sys.partitions p JOIN sys.tables bt ON bt.object_id = p.object_id
      WHERE bt.name = t.tbl AND SCHEMA_NAME(bt.schema_id) = 'bkp' AND p.index_id IN (0,1)) bp
ORDER BY t.tbl;
IF EXISTS (SELECT 1 FROM dbo.dq_cleaning_log WHERE status <> 'Done')
  SELECT step_name, table_name, column_name, action, status FROM dbo.dq_cleaning_log WHERE status <> 'Done' ORDER BY step, table_name;
/*
 NEXT: re-run 01_data_quality_audit_star_schema.sql, then compare:
```

---

## 6. Feature Engineering

Script: `sql/03_feature_engineering.sql`. It builds nine feature tables in schema `feat`, one for each grain the models need. If the two fraud tables are missing on your server, `sql/03b_fraud_feature_tables.sql` rebuilds only those.

| Table | One row per | Feeds |
|---|---|---|
| `feat.Booking_Base` | booking | Shared base: fares in USD, standard channel |
| `feat.Flight_Features` | flight | Objective 2 |
| `feat.Customer_Features` | customer, as of 2024-06-30 | Objective 4: churn and segments |
| `feat.Booking_Fraud_Features` | booking | Objective 3 |
| `feat.Redemption_Fraud_Features` | redemption | Objective 3 |
| `feat.Channel_Month` | month x channel | Objective 1 |
| `feat.Route_Profile` | served route | Objective 5 |
| `feat.Route_Candidates` | candidate x 4 nearest hubs | Objective 5 |
| `feat.Feedback_Features` | survey | Objective 4 satisfaction |

**Features**
- **Safety buffers:** `maintenance_overdue_ratio`, `turnaround_buffer`, `crew_duty_ratio`, weather severity, airport safety rating.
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

**Checks run:** one row per ID, row counts match the clean tables, and the churn rate is printed to confirm the label.

### Code: feature engineering (T-SQL)

```sql
USE Aurelia_Airways;
GO
SET NOCOUNT ON;
IF SCHEMA_ID('feat') IS NULL EXEC('CREATE SCHEMA feat');
GO
/* =====================================================================
 BATCH 0 : normalised views over the cleaned tables
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS #views, #spec, #t, #cand, #res, #map, #vsql;
CREATE TABLE #views(vw SYSNAME, sig NVARCHAR(400));
INSERT #views VALUES
('v_customer','first_name,loyalty_tier,signup_date'), ('v_airport','iata,safety_rating,weather_risk'),
('v_route','distance_km,route_type,origin,destination'), ('v_aircraft','min_turnaround_minutes,maintenance_interval_days,age_years'),
('v_flight','scheduled_departure,crew_duty_hours,seats_offered'), ('v_booking','sales_channel,fare_class,booking_ts,booking_status'),
('v_payment','processor_code,attempt_no,three_ds_passed'), ('v_feedback','nps_score,seat_comfort,overall_satisfaction'),
('v_ticket','resolution_hours,csat,priority'), ('v_maint','maintenance_type,findings_severity,duration_hours'),
('v_redemption','points_redeemed,points_balance_before'), ('v_event','event_type,success'),
('v_search','web_searches,app_searches,ota_searches'), ('v_chperf','marketing_spend_usd,commission_rate_pct,sessions'),
('v_fx','usd_rate,rate_date');
CREATE TABLE #spec(id INT IDENTITY(1,1), vw SYSNAME, col SYSNAME, kind VARCHAR(5), alias NVARCHAR(200) NULL);
INSERT #spec(vw,col,kind,alias)
SELECT v.vw, LTRIM(RTRIM(s.value)), v.kind, v.alias FROM (VALUES
('v_customer','customer_id,corporate_account_id','id',NULL),
('v_customer','first_name,gender,home_country,home_city,signup_channel,loyalty_tier,preferred_cabin','txt',NULL),
('v_customer','date_of_birth,signup_date','dt',NULL), ('v_customer','loyalty_points','num',NULL),
('v_customer','marketing_opt_in,email_verified,phone_verified','bool',NULL),
('v_airport','iata,city,country,region','txt',NULL),
('v_airport','lat,lon,population_m,gdp_per_capita_k,tourism_index,business_index,safety_rating,weather_risk,runway_length_m','num',NULL),
('v_airport','served,is_hub','bool',NULL),
('v_route','route_id','id',NULL), ('v_route','origin,destination,route_type','txt',NULL),
('v_route','distance_km,base_fare_usd,competitor_count','num',NULL),
('v_aircraft','aircraft_id','id',NULL), ('v_aircraft','model,status','txt',NULL),
('v_aircraft','seats,min_turnaround_minutes,maintenance_interval_days,age_years','num',NULL),
('v_flight','flight_id,route_id,aircraft_id','id',NULL),
('v_flight','scheduled_departure,scheduled_arrival,actual_departure,actual_arrival,last_maintenance_date','dt',NULL),
('v_flight','status,delay_cause,incident_type,incident_severity','txt',NULL),
('v_flight','seats_offered,passengers_boarded,dep_delay_min,arr_delay_min,weather_severity,scheduled_turnaround_min,crew_duty_hours,crew_duty_limit_hours,fuel_price_index,ticket_revenue_usd,ancillary_revenue_usd,fuel_cost_usd,crew_cost_usd,maintenance_cost_usd,airport_fees_usd,distribution_cost_usd,delay_cost_usd,overhead_cost_usd','num',NULL),
('v_flight','incident_flag','bool',NULL),
('v_booking','booking_id,customer_id,flight_id','id',NULL), ('v_booking','booking_ts','dt',NULL),
('v_booking','sales_channel,fare_class,currency,promo_code,payment_method,booking_status,device_id,ip_country,billing_country,rule_engine_action','txt',NULL),
('v_booking','fare_amount_local,taxes_local,ancillary_local,payment_attempts,rule_engine_score','num',NULL),
('v_booking','fare_usd_direct','num','fare_usd,fare_usd_raw'), ('v_booking','ancillary_usd_direct','num','ancillary_usd,ancillary_usd_raw'),
('v_booking','confirmed_fraud','bool','is_fraud'),
('v_payment','payment_id,booking_id','id',NULL), ('v_payment','payment_ts','dt',NULL),
('v_payment','method,currency,status,processor_code,card_bin_country','txt',NULL),
('v_payment','attempt_no,amount_local','num',NULL), ('v_payment','three_ds_passed','bool',NULL),
('v_feedback','feedback_id,booking_id,customer_id,flight_id','id',NULL), ('v_feedback','survey_date','dt',NULL),
('v_feedback','survey_channel','txt',NULL),
('v_feedback','overall_satisfaction,nps_score,seat_comfort,food_quality,entertainment,crew_service,cleanliness,punctuality_rating','num',NULL),
('v_feedback','safety_concern_reported','bool',NULL),
('v_ticket','ticket_id,customer_id,booking_id,flight_id','id',NULL), ('v_ticket','created_at','dt',NULL),
('v_ticket','category,priority,status,contact_channel','txt',NULL), ('v_ticket','resolution_hours,csat','num',NULL),
('v_maint','log_id,aircraft_id','id',NULL), ('v_maint','due_date,maintenance_date','dt',NULL),
('v_maint','maintenance_type,findings_severity','txt',NULL), ('v_maint','duration_hours,cost_usd','num',NULL),
('v_redemption','redemption_id,customer_id','id',NULL), ('v_redemption','redemption_ts','dt',NULL),
('v_redemption','redemption_type,destination_iata,channel,device_id,ip_country,rule_engine_action','txt',NULL),
('v_redemption','points_redeemed,points_balance_before,value_usd','num',NULL), ('v_redemption','confirmed_fraud','bool','is_fraud'),
('v_event','event_id,customer_id','id',NULL), ('v_event','event_ts','dt',NULL),
('v_event','event_type,device_id,ip_country','txt',NULL), ('v_event','success','bool',NULL),
('v_search','week_start','dt',NULL), ('v_search','origin,destination','txt',NULL),
('v_search','web_searches,app_searches,ota_searches,avg_quoted_fare_usd,unique_visitors','num',NULL),
('v_chperf','month','dt',NULL), ('v_chperf','channel,market_region','txt',NULL),
('v_chperf','sessions,marketing_spend_usd,commission_rate_pct,distribution_cost_usd','num',NULL), ('v_chperf','promo_active','bool',NULL),
('v_fx','rate_date','dt',NULL), ('v_fx','currency','txt',NULL), ('v_fx','usd_rate','num',NULL)
) v(vw, cols, kind, alias) CROSS APPLY STRING_SPLIT(v.cols, ',') s;
SELECT sch = s.name, nm = t.name, obj = t.object_id INTO #t
FROM sys.tables t JOIN sys.schemas s ON s.schema_id = t.schema_id
WHERE t.name LIKE 'Dim[_]%' OR t.name LIKE 'Fact[_]%';
SELECT v.vw, t.sch, t.nm, t.obj,
   hits = (SELECT COUNT(*) FROM sys.columns c WHERE c.object_id = t.obj AND c.name IN (SELECT LTRIM(RTRIM(value)) FROM STRING_SPLIT(v.sig, ',')))
INTO #cand FROM #views v CROSS JOIN #t t;
SELECT vw, sch, nm, obj, hits INTO #res
FROM (SELECT *, rk = ROW_NUMBER() OVER (PARTITION BY vw ORDER BY hits DESC, nm) FROM #cand) x WHERE rk = 1 AND hits >= 2;
SELECT s.id, s.vw, s.col, s.kind, r.sch, r.nm, a.actual, expr = CAST(NULL AS NVARCHAR(MAX))
INTO #map
FROM #spec s JOIN #res r ON r.vw = s.vw
OUTER APPLY (SELECT TOP 1 actual = c.name FROM sys.columns c
      WHERE c.object_id = r.obj AND (c.name = s.col OR c.name IN (SELECT LTRIM(RTRIM(value)) FROM STRING_SPLIT(ISNULL(s.alias, ''), ',')))
      ORDER BY CASE WHEN c.name = s.col THEN 0 ELSE 1 END) a;
UPDATE #map SET expr =
 CASE WHEN actual IS NULL THEN
    CASE kind WHEN 'id' THEN 'CAST(NULL AS NVARCHAR(50))' WHEN 'txt' THEN 'CAST(NULL AS NVARCHAR(200))'
         WHEN 'num' THEN 'CAST(NULL AS FLOAT)' WHEN 'dt' THEN 'CAST(NULL AS DATETIME2)' ELSE 'CAST(NULL AS TINYINT)' END
   WHEN kind = 'id'  THEN 'NULLIF(LTRIM(RTRIM(CAST(' + QUOTENAME(actual) + ' AS NVARCHAR(50)))), '''')'
   WHEN kind = 'txt' THEN 'NULLIF(LTRIM(RTRIM(CAST(' + QUOTENAME(actual) + ' AS NVARCHAR(200)))), '''')'
   WHEN kind = 'num' THEN 'TRY_CONVERT(FLOAT, ' + QUOTENAME(actual) + ')'
   WHEN kind = 'dt'  THEN 'TRY_CONVERT(DATETIME2, ' + QUOTENAME(actual) + ')'
   ELSE 'CASE WHEN UPPER(LTRIM(RTRIM(CAST(' + QUOTENAME(actual) + ' AS NVARCHAR(20))))) IN (''1'',''Y'',''YES'',''TRUE'',''T'',''FRAUD'') THEN 1 '
     + 'WHEN UPPER(LTRIM(RTRIM(CAST(' + QUOTENAME(actual) + ' AS NVARCHAR(20))))) IN (''0'',''N'',''NO'',''FALSE'',''F'',''LEGIT'') THEN 0 END' END;
SELECT r.vw,
   sql_text = 'CREATE OR ALTER VIEW feat.' + r.vw + ' AS SELECT '
    + STUFF((SELECT ', ' + m.expr + ' AS ' + QUOTENAME(m.col) FROM #map m WHERE m.vw = r.vw ORDER BY m.id FOR XML PATH(''), TYPE).value('.', 'NVARCHAR(MAX)'), 1, 2, '')
    + ' FROM ' + QUOTENAME(r.sch) + '.' + QUOTENAME(r.nm)
INTO #vsql FROM #res r;
DECLARE @vw SYSNAME, @sql NVARCHAR(MAX);
DECLARE vc CURSOR LOCAL FAST_FORWARD FOR SELECT vw, sql_text FROM #vsql;
OPEN vc; FETCH NEXT FROM vc INTO @vw, @sql;
WHILE @@FETCH_STATUS = 0
BEGIN
  BEGIN TRY EXEC (@sql); END TRY
  BEGIN CATCH PRINT 'View ' + @vw + ' failed: ' + ERROR_MESSAGE(); END CATCH
  FETCH NEXT FROM vc INTO @vw, @sql;
END
CLOSE vc; DEALLOCATE vc;
SELECT v.vw AS normalised_view,
   source_table = ISNULL(r.sch + '.' + r.nm, '*** NO MATCHING TABLE FOUND ***'),
   columns_not_found = CASE WHEN r.vw IS NULL THEN '(all)' ELSE ISNULL(STUFF((SELECT ', ' + m.col FROM #map m WHERE m.vw = r.vw AND m.actual IS NULL ORDER BY m.id FOR XML PATH('')), 1, 2, ''), '(none)') END
FROM #views v LEFT JOIN #res r ON r.vw = v.vw ORDER BY v.vw;
GO
/* =====================================================================
 BATCH 1 : feat.Fx_Range and feat.Booking_Base  (USD fares, standard channel)
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Fx_Range, feat.Booking_Base;
;WITH d AS (SELECT currency = UPPER(currency), rate_date = CAST(rate_date AS DATE), usd_rate = AVG(usd_rate)
      FROM feat.v_fx WHERE usd_rate > 0 AND currency IS NOT NULL AND rate_date IS NOT NULL
      GROUP BY UPPER(currency), CAST(rate_date AS DATE)),
  r AS (SELECT currency, rate_date, usd_rate,
         rn = ROW_NUMBER() OVER (PARTITION BY currency ORDER BY rate_date),
         next_date = LEAD(rate_date) OVER (PARTITION BY currency ORDER BY rate_date) FROM d)
SELECT currency, start_date = CASE WHEN rn = 1 THEN CAST('1900-01-01' AS DATE) ELSE rate_date END,
   end_date = ISNULL(next_date, CAST('9999-12-31' AS DATE)), usd_rate
INTO feat.Fx_Range FROM r;
CREATE CLUSTERED INDEX ix_fx ON feat.Fx_Range(currency, start_date);
SELECT b.booking_id, b.customer_id, b.flight_id, b.booking_ts, booking_date = CAST(b.booking_ts AS DATE),
   channel = CASE WHEN UPPER(b.sales_channel) LIKE '%CORP%'  THEN 'Corporate'
           WHEN UPPER(b.sales_channel) LIKE '%WEB%'   THEN 'Web'
           WHEN UPPER(b.sales_channel) LIKE '%APP%'   THEN 'App'
           WHEN UPPER(b.sales_channel) LIKE '%ONLINE%' OR UPPER(b.sales_channel) LIKE '%OTA%' THEN 'OTA'
           WHEN UPPER(b.sales_channel) LIKE '%AGENT%' THEN 'Travel Agent'
           WHEN UPPER(b.sales_channel) LIKE '%CALL%'  THEN 'Call Centre'
           ELSE 'Other' END,
   fare_class = CASE WHEN UPPER(b.fare_class) LIKE 'PREM%' THEN 'Premium Economy'
            WHEN UPPER(b.fare_class) LIKE 'ECO%'  THEN 'Economy'
            WHEN UPPER(b.fare_class) LIKE 'BUS%'  THEN 'Business'
            WHEN UPPER(b.fare_class) LIKE 'FIRST%' THEN 'First'
            ELSE 'Unknown' END,
   b.booking_status, currency = UPPER(b.currency),
   fx_rate = CASE WHEN UPPER(b.currency) = 'USD' THEN 1.0 ELSE fx.usd_rate END,
   fare_usd = COALESCE(b.fare_amount_local / NULLIF(CASE WHEN UPPER(b.currency) = 'USD' THEN 1.0 ELSE fx.usd_rate END, 0), b.fare_usd_direct),
   tax_usd  = b.taxes_local / NULLIF(CASE WHEN UPPER(b.currency) = 'USD' THEN 1.0 ELSE fx.usd_rate END, 0),
   ancillary_usd = COALESCE(b.ancillary_local / NULLIF(CASE WHEN UPPER(b.currency) = 'USD' THEN 1.0 ELSE fx.usd_rate END, 0), b.ancillary_usd_direct),
   b.payment_method, b.promo_code, b.payment_attempts, b.device_id, b.ip_country, b.billing_country,
   baseline_rule_action = b.rule_engine_action, baseline_rule_score = b.rule_engine_score,
   is_fraud = b.confirmed_fraud,
   is_valid_booking = CASE WHEN b.booking_status IN ('Flown','Confirmed','No-Show') AND ISNULL(b.confirmed_fraud, 0) = 0 THEN 1 ELSE 0 END,
   is_activity      = CASE WHEN ISNULL(b.booking_status, '') <> 'Blocked by Rules' AND ISNULL(b.confirmed_fraud, 0) = 0 THEN 1 ELSE 0 END
INTO feat.Booking_Base
FROM feat.v_booking b
LEFT JOIN feat.Fx_Range fx ON fx.currency = UPPER(b.currency)
             AND CAST(b.booking_ts AS DATE) >= fx.start_date AND CAST(b.booking_ts AS DATE) < fx.end_date
WHERE b.booking_id IS NOT NULL;
CREATE CLUSTERED INDEX ix_bb_cust ON feat.Booking_Base(customer_id, booking_ts);
CREATE INDEX ix_bb_flight ON feat.Booking_Base(flight_id);
CREATE INDEX ix_bb_device ON feat.Booking_Base(device_id, booking_ts);
GO
/* =====================================================================
 BATCH 2 : feat.Flight_Features   (Objective 2: buffers -> delay, incident, margin)
 Targets: is_delayed_15, incident_flag, net_profit_margin.   Use rows with use_for_model = 1.
 Outcome columns (delays, incident, revenue, costs) must NOT be used as inputs.
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Flight_Features;
SELECT f.flight_id, f.route_id, f.aircraft_id, f.status, f.scheduled_departure,
   dep_year = YEAR(f.scheduled_departure), dep_month = MONTH(f.scheduled_departure),
   dep_quarter = DATEPART(QUARTER, f.scheduled_departure), dep_hour = DATEPART(HOUR, f.scheduled_departure),
   dep_dow = k.dow, is_weekend = CASE WHEN k.dow >= 6 THEN 1 ELSE 0 END,
   is_peak_month = CASE WHEN MONTH(f.scheduled_departure) IN (6,7,8,12) THEN 1 ELSE 0 END,
   days_since_maintenance = k.dsm,
   maintenance_overdue_ratio = k2.mor,
   is_maintenance_overdue = CASE WHEN k2.mor > 1 THEN 1 ELSE 0 END,
   turnaround_buffer_min = k.tbuf,
   is_tight_turnaround = CASE WHEN k.tbuf < 15 THEN 1 ELSE 0 END,
   crew_duty_ratio = k.cdr,
   is_crew_near_limit = CASE WHEN k.cdr >= 0.9 THEN 1 ELSE 0 END,
   is_crew_over_limit = CASE WHEN k.cdr > 1 THEN 1 ELSE 0 END,
   f.weather_severity, is_bad_weather = CASE WHEN f.weather_severity >= 7 THEN 1 ELSE 0 END, f.fuel_price_index,
   a.model AS aircraft_model, a.seats AS aircraft_seats, a.age_years AS aircraft_age_years, a.maintenance_interval_days,
   r.distance_km, r.route_type, r.base_fare_usd, r.competitor_count,
   o.safety_rating AS origin_safety_rating, o.weather_risk AS origin_weather_risk, o.is_hub AS origin_is_hub,
   d.safety_rating AS dest_safety_rating, d.weather_risk AS dest_weather_risk, d.runway_length_m AS dest_runway_length_m, d.is_hub AS dest_is_hub,
   avg_weather_risk = (o.weather_risk + d.weather_risk) / 2.0,
   min_safety_rating = CASE WHEN o.safety_rating < d.safety_rating THEN o.safety_rating ELSE d.safety_rating END,
   ac_flights_prev30 = ISNULL(h1.n, 0), ac_incidents_prev30 = ISNULL(h1.inc, 0),
   ac_delay_rate_prev90 = h2.delay_rate, ac_flights_prev7 = ISNULL(h3.n, 0),
   route_flights_prior = ISNULL(h4.n, 0), route_incident_rate_prior = h4.inc_rate, route_delay_rate_prior = h4.delay_rate,
   ac_unscheduled_maint_prev90 = ISNULL(h5.n, 0),
   f.seats_offered, f.passengers_boarded,
   load_factor = f.passengers_boarded / NULLIF(f.seats_offered, 0),
   revenue_usd = CASE WHEN k.done = 1 THEN k.rev END,
   total_cost_usd = CASE WHEN k.done = 1 THEN k.cost END,
   net_profit_usd = CASE WHEN k.done = 1 AND k.cost IS NOT NULL THEN k.rev - k.cost END,
   net_profit_margin = CASE WHEN k.done = 1 AND k.rev > 0 AND k.cost IS NOT NULL THEN (k.rev - k.cost) / k.rev END,
   is_loss_making = CASE WHEN k.done = 1 AND k.cost IS NOT NULL THEN CASE WHEN k.rev - k.cost < 0 THEN 1 ELSE 0 END END,
   delay_cost_share = CASE WHEN k.done = 1 AND k.cost > 0 THEN ISNULL(f.delay_cost_usd, 0) / k.cost END,
   cost_per_passenger_usd = CASE WHEN k.done = 1 AND f.passengers_boarded > 0 THEN k.cost / f.passengers_boarded END,
   f.dep_delay_min, f.arr_delay_min, f.delay_cause,
   is_delayed_15 = CASE WHEN k.done = 1 AND f.arr_delay_min IS NOT NULL THEN CASE WHEN f.arr_delay_min >= 15 THEN 1 ELSE 0 END END,
   is_delayed_60 = CASE WHEN k.done = 1 AND f.arr_delay_min IS NOT NULL THEN CASE WHEN f.arr_delay_min >= 60 THEN 1 ELSE 0 END END,
   f.incident_flag, f.incident_type, f.incident_severity,
   is_disrupted = CASE WHEN f.status IN ('Cancelled','Diverted') OR f.arr_delay_min >= 180 THEN 1 ELSE 0 END,
   use_for_model = CASE WHEN k.done = 1 AND k.rev > 0 AND k.cost IS NOT NULL THEN 1 ELSE 0 END
INTO feat.Flight_Features
FROM feat.v_flight f
LEFT JOIN feat.v_aircraft a ON a.aircraft_id = f.aircraft_id
LEFT JOIN feat.v_route r    ON r.route_id = f.route_id
LEFT JOIN feat.v_airport o  ON o.iata = r.origin
LEFT JOIN feat.v_airport d  ON d.iata = r.destination
CROSS APPLY (SELECT dsm  = DATEDIFF(DAY, f.last_maintenance_date, CAST(f.scheduled_departure AS DATE)),
          tbuf = f.scheduled_turnaround_min - a.min_turnaround_minutes,
          cdr  = f.crew_duty_hours / NULLIF(f.crew_duty_limit_hours, 0),
          dow  = DATEDIFF(DAY, '19000101', CAST(f.scheduled_departure AS DATE)) % 7 + 1,
          done = CASE WHEN f.status IN ('Completed','Diverted') THEN 1 ELSE 0 END,
          rev  = ISNULL(f.ticket_revenue_usd, 0) + ISNULL(f.ancillary_revenue_usd, 0),
          cost = CASE WHEN f.fuel_cost_usd IS NULL AND f.crew_cost_usd IS NULL THEN NULL
                ELSE ISNULL(f.fuel_cost_usd,0) + ISNULL(f.crew_cost_usd,0) + ISNULL(f.maintenance_cost_usd,0)
                 + ISNULL(f.airport_fees_usd,0) + ISNULL(f.distribution_cost_usd,0) + ISNULL(f.delay_cost_usd,0)
                 + ISNULL(f.overhead_cost_usd,0) END) k
CROSS APPLY (SELECT mor = k.dsm * 1.0 / NULLIF(a.maintenance_interval_days, 0)) k2
OUTER APPLY (SELECT n = COUNT(*), inc = SUM(CASE WHEN p.incident_flag = 1 THEN 1 ELSE 0 END)
      FROM feat.v_flight p WHERE p.aircraft_id = f.aircraft_id AND p.status IN ('Completed','Diverted')
       AND p.scheduled_arrival <= f.scheduled_departure AND p.scheduled_departure >= DATEADD(DAY, -30, f.scheduled_departure)) h1
OUTER APPLY (SELECT delay_rate = AVG(CASE WHEN p.arr_delay_min >= 15 THEN 1.0 ELSE 0.0 END)
      FROM feat.v_flight p WHERE p.aircraft_id = f.aircraft_id AND p.status IN ('Completed','Diverted')
       AND p.scheduled_arrival <= f.scheduled_departure AND p.scheduled_departure >= DATEADD(DAY, -90, f.scheduled_departure)) h2
OUTER APPLY (SELECT n = COUNT(*) FROM feat.v_flight p WHERE p.aircraft_id = f.aircraft_id AND p.scheduled_arrival <= f.scheduled_departure
       AND p.scheduled_departure >= DATEADD(DAY, -7, f.scheduled_departure)) h3
OUTER APPLY (SELECT n = COUNT(*), inc_rate = AVG(CASE WHEN p.incident_flag = 1 THEN 1.0 ELSE 0.0 END),
          delay_rate = AVG(CASE WHEN p.arr_delay_min >= 15 THEN 1.0 ELSE 0.0 END)
      FROM feat.v_flight p WHERE p.route_id = f.route_id AND p.status IN ('Completed','Diverted')
       AND p.scheduled_arrival <= f.scheduled_departure) h4
OUTER APPLY (SELECT n = COUNT(*) FROM feat.v_maint m WHERE m.aircraft_id = f.aircraft_id AND m.maintenance_type NOT LIKE 'Scheduled%'
       AND m.maintenance_date < CAST(f.scheduled_departure AS DATE) AND m.maintenance_date >= DATEADD(DAY, -90, CAST(f.scheduled_departure AS DATE))) h5
WHERE f.flight_id IS NOT NULL;
CREATE UNIQUE CLUSTERED INDEX ix_ff ON feat.Flight_Features(flight_id);
GO
/* =====================================================================
 BATCH 3 : feat.Customer_Features   (Objective 4 churn + 5b customer segmentation)
 As of 2024-06-30.  Population: customers with >= 1 real booking on or before the cutoff.
 Label: churned = 1 if NO real booking after the cutoff (up to 2024-12-31).
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Customer_Features;
DECLARE @cutoff DATE = '2024-06-30', @end DATE = '2024-12-31';
;WITH pre AS (
  SELECT b.customer_id,
     n_bookings_total = COUNT(*),
     n_bookings_3m  = SUM(CASE WHEN b.booking_date >  DATEADD(MONTH,  -3, @cutoff) THEN 1 ELSE 0 END),
     n_bookings_6m  = SUM(CASE WHEN b.booking_date >  DATEADD(MONTH,  -6, @cutoff) THEN 1 ELSE 0 END),
     n_bookings_12m = SUM(CASE WHEN b.booking_date >  DATEADD(MONTH, -12, @cutoff) THEN 1 ELSE 0 END),
     first_booking_date = MIN(b.booking_date), last_booking_date = MAX(b.booking_date),
     n_cancelled_by_customer = SUM(CASE WHEN b.booking_status = 'Cancelled by Customer' THEN 1 ELSE 0 END),
     avg_fare_usd = AVG(CASE WHEN b.is_valid_booking = 1 THEN b.fare_usd END),
     max_fare_usd = MAX(CASE WHEN b.is_valid_booking = 1 THEN b.fare_usd END),
     total_spend_usd = SUM(CASE WHEN b.is_valid_booking = 1 THEN b.fare_usd + ISNULL(b.ancillary_usd, 0) END),
     spend_12m_usd = SUM(CASE WHEN b.is_valid_booking = 1 AND b.booking_date > DATEADD(MONTH, -12, @cutoff) THEN b.fare_usd + ISNULL(b.ancillary_usd, 0) END),
     ancillary_share = SUM(CASE WHEN b.is_valid_booking = 1 THEN ISNULL(b.ancillary_usd, 0) END) / NULLIF(SUM(CASE WHEN b.is_valid_booking = 1 THEN b.fare_usd + ISNULL(b.ancillary_usd, 0) END), 0),
     pct_web       = AVG(CASE WHEN b.channel = 'Web' THEN 1.0 ELSE 0.0 END),
     pct_app       = AVG(CASE WHEN b.channel = 'App' THEN 1.0 ELSE 0.0 END),
     pct_ota       = AVG(CASE WHEN b.channel = 'OTA' THEN 1.0 ELSE 0.0 END),
     pct_corporate = AVG(CASE WHEN b.channel = 'Corporate' THEN 1.0 ELSE 0.0 END),
     pct_agent_call = AVG(CASE WHEN b.channel IN ('Travel Agent','Call Centre') THEN 1.0 ELSE 0.0 END),
     pct_economy   = AVG(CASE WHEN b.fare_class = 'Economy' THEN 1.0 ELSE 0.0 END),
     pct_premium_economy = AVG(CASE WHEN b.fare_class = 'Premium Economy' THEN 1.0 ELSE 0.0 END),
     pct_business_first  = AVG(CASE WHEN b.fare_class IN ('Business','First') THEN 1.0 ELSE 0.0 END),
     avg_lead_days = AVG(CAST(DATEDIFF(DAY, b.booking_date, CAST(f.scheduled_departure AS DATE)) AS FLOAT)),
     n_distinct_routes = COUNT(DISTINCT f.route_id)
  FROM feat.Booking_Base b LEFT JOIN feat.v_flight f ON f.flight_id = b.flight_id
  WHERE b.is_activity = 1 AND b.customer_id IS NOT NULL AND b.booking_date <= @cutoff
  GROUP BY b.customer_id),
post AS (
  SELECT customer_id, n_post = COUNT(*) FROM feat.Booking_Base
  WHERE is_activity = 1 AND booking_date > @cutoff AND booking_date <= @end GROUP BY customer_id),
dis AS (
  SELECT b.customer_id,
     n_flights_booked = COUNT(*),
     n_flights_flown  = SUM(CASE WHEN f.status IN ('Completed','Diverted') THEN 1 ELSE 0 END),
     n_flights_cancelled = SUM(CASE WHEN f.status = 'Cancelled' THEN 1 ELSE 0 END),
     n_flights_diverted  = SUM(CASE WHEN f.status = 'Diverted' THEN 1 ELSE 0 END),
     n_delayed_15 = SUM(CASE WHEN f.arr_delay_min >= 15 THEN 1 ELSE 0 END),
     n_delayed_3h = SUM(CASE WHEN f.arr_delay_min >= 180 THEN 1 ELSE 0 END),
     avg_arr_delay_min = AVG(CASE WHEN f.status IN ('Completed','Diverted') THEN f.arr_delay_min END),
     n_incident_flights = SUM(CASE WHEN f.incident_flag = 1 THEN 1 ELSE 0 END)
  FROM feat.Booking_Base b JOIN feat.v_flight f ON f.flight_id = b.flight_id
  WHERE b.is_activity = 1 AND b.booking_date <= @cutoff AND CAST(f.scheduled_departure AS DATE) <= @cutoff
   AND b.booking_status <> 'Cancelled by Customer'
  GROUP BY b.customer_id),
fb AS (
  SELECT customer_id, n_surveys = COUNT(*), avg_overall_satisfaction = AVG(overall_satisfaction), avg_nps = AVG(nps_score),
     avg_seat_comfort = AVG(seat_comfort), avg_food_quality = AVG(food_quality), avg_entertainment = AVG(entertainment),
     avg_crew_service = AVG(crew_service), avg_cleanliness = AVG(cleanliness), avg_punctuality_rating = AVG(punctuality_rating),
     n_safety_concerns = SUM(CASE WHEN safety_concern_reported = 1 THEN 1 ELSE 0 END)
  FROM feat.v_feedback WHERE CAST(survey_date AS DATE) <= @cutoff AND customer_id IS NOT NULL GROUP BY customer_id),
tk AS (
  SELECT customer_id, n_tickets = COUNT(*), avg_resolution_hours = AVG(resolution_hours), avg_csat = AVG(csat),
     n_high_priority_tickets = SUM(CASE WHEN priority = 'High' THEN 1 ELSE 0 END),
     n_safety_tickets = SUM(CASE WHEN category LIKE '%safety%' THEN 1 ELSE 0 END)
  FROM feat.v_ticket WHERE CAST(created_at AS DATE) <= @cutoff AND customer_id IS NOT NULL GROUP BY customer_id)
SELECT c.customer_id,
   c.loyalty_tier,
   tier_rank = CASE WHEN UPPER(c.loyalty_tier) LIKE 'PLAT%' THEN 4 WHEN UPPER(c.loyalty_tier) LIKE 'GOLD%' THEN 3
            WHEN UPPER(c.loyalty_tier) LIKE 'SILV%' THEN 2 WHEN UPPER(c.loyalty_tier) LIKE 'BLUE%' THEN 1 ELSE 0 END,
   age_years = DATEDIFF(YEAR, c.date_of_birth, @cutoff), tenure_days = DATEDIFF(DAY, c.signup_date, @cutoff),
   c.home_country, c.preferred_cabin, c.signup_channel,
   is_corporate = CASE WHEN c.corporate_account_id IS NOT NULL THEN 1 ELSE 0 END,
   c.marketing_opt_in, c.email_verified, c.phone_verified,
   p.n_bookings_total, p.n_bookings_3m, p.n_bookings_6m, p.n_bookings_12m,
   recency_days = DATEDIFF(DAY, p.last_booking_date, @cutoff),
   first_booking_age_days = DATEDIFF(DAY, p.first_booking_date, @cutoff),
   bookings_per_year = p.n_bookings_total / NULLIF(DATEDIFF(DAY, p.first_booking_date, @cutoff) / 365.0, 0),
   bookings_trend_6m = p.n_bookings_6m - (p.n_bookings_12m - p.n_bookings_6m),
   p.n_cancelled_by_customer, p.avg_fare_usd, p.max_fare_usd, p.total_spend_usd, p.spend_12m_usd, p.ancillary_share,
   p.avg_lead_days, p.n_distinct_routes,
   p.pct_web, p.pct_app, p.pct_ota, p.pct_corporate, p.pct_agent_call,
   p.pct_economy, p.pct_premium_economy, p.pct_business_first,
   ISNULL(d.n_flights_booked, 0) AS n_flights_booked, ISNULL(d.n_flights_flown, 0) AS n_flights_flown,
   ISNULL(d.n_flights_cancelled, 0) AS n_flights_cancelled, ISNULL(d.n_flights_diverted, 0) AS n_flights_diverted,
   ISNULL(d.n_delayed_15, 0) AS n_delayed_15, ISNULL(d.n_delayed_3h, 0) AS n_delayed_3h,
   d.avg_arr_delay_min, ISNULL(d.n_incident_flights, 0) AS n_incident_flights,
   disruption_rate = (ISNULL(d.n_flights_cancelled, 0) + ISNULL(d.n_flights_diverted, 0) + ISNULL(d.n_delayed_3h, 0)) * 1.0 / NULLIF(d.n_flights_booked, 0),
   has_disruption = CASE WHEN ISNULL(d.n_flights_cancelled, 0) + ISNULL(d.n_flights_diverted, 0) + ISNULL(d.n_delayed_3h, 0) > 0 THEN 1 ELSE 0 END,
   has_incident_exposure = CASE WHEN ISNULL(d.n_incident_flights, 0) > 0 THEN 1 ELSE 0 END,
   ISNULL(fb.n_surveys, 0) AS n_surveys, fb.avg_overall_satisfaction, fb.avg_nps, fb.avg_seat_comfort, fb.avg_food_quality,
   fb.avg_entertainment, fb.avg_crew_service, fb.avg_cleanliness, fb.avg_punctuality_rating,
   ISNULL(fb.n_safety_concerns, 0) AS n_safety_concerns,
   ISNULL(tk.n_tickets, 0) AS n_tickets, tk.avg_resolution_hours, tk.avg_csat,
   ISNULL(tk.n_high_priority_tickets, 0) AS n_high_priority_tickets, ISNULL(tk.n_safety_tickets, 0) AS n_safety_tickets,
   churned = CASE WHEN ISNULL(po.n_post, 0) = 0 THEN 1 ELSE 0 END
INTO feat.Customer_Features
FROM feat.v_customer c
JOIN pre p ON p.customer_id = c.customer_id
LEFT JOIN post po ON po.customer_id = c.customer_id
LEFT JOIN dis d   ON d.customer_id = c.customer_id
LEFT JOIN fb      ON fb.customer_id = c.customer_id
LEFT JOIN tk      ON tk.customer_id = c.customer_id
WHERE c.customer_id IS NOT NULL;
CREATE UNIQUE CLUSTERED INDEX ix_cf ON feat.Customer_Features(customer_id);
GO
/* =====================================================================
 BATCH 4 : work tables for the fraud features (devices and account events)
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS #dev, #ev, #pay;
SELECT device_id, customer_id, first_seen = MIN(ts) INTO #dev
FROM (SELECT device_id, customer_id, ts = booking_ts FROM feat.Booking_Base
   UNION ALL SELECT device_id, customer_id, event_ts FROM feat.v_event
   UNION ALL SELECT device_id, customer_id, redemption_ts FROM feat.v_redemption) u
WHERE device_id IS NOT NULL AND customer_id IS NOT NULL AND ts IS NOT NULL
GROUP BY device_id, customer_id;
CREATE CLUSTERED INDEX ix_dev ON #dev(device_id, first_seen);
CREATE INDEX ix_dev2 ON #dev(customer_id, device_id);
SELECT customer_id, event_ts,
   f_fail   = CASE WHEN UPPER(event_type) LIKE '%FAIL%' OR (UPPER(event_type) LIKE '%LOGIN%' AND success = 0) THEN 1 ELSE 0 END,
   f_pw     = CASE WHEN UPPER(event_type) LIKE '%PASSWORD%' OR UPPER(event_type) LIKE '%PWD%' THEN 1 ELSE 0 END,
   f_email  = CASE WHEN UPPER(event_type) LIKE '%EMAIL%' THEN 1 ELSE 0 END,
   f_mfa    = CASE WHEN UPPER(event_type) LIKE '%MFA%' OR UPPER(event_type) LIKE '%2FA%' THEN 1 ELSE 0 END,
   f_newdev = CASE WHEN UPPER(event_type) LIKE '%NEW DEVICE%' OR UPPER(event_type) LIKE '%DEVICE ADDED%' THEN 1 ELSE 0 END
INTO #ev FROM feat.v_event WHERE customer_id IS NOT NULL AND event_ts IS NOT NULL;
CREATE CLUSTERED INDEX ix_ev ON #ev(customer_id, event_ts);
;WITH p AS (SELECT booking_id, card_bin_country, three_ds_passed, attempt_no,
         rn = ROW_NUMBER() OVER (PARTITION BY booking_id ORDER BY attempt_no, payment_ts)
      FROM feat.v_payment WHERE booking_id IS NOT NULL)
SELECT booking_id, n_pay_attempts = COUNT(*), max_attempt_no = MAX(attempt_no),
   any_3ds_failed = MAX(CASE WHEN three_ds_passed = 0 THEN 1 ELSE 0 END),
   any_3ds_used = MAX(CASE WHEN three_ds_passed IS NOT NULL THEN 1 ELSE 0 END),
   first_card_bin_country = MAX(CASE WHEN rn = 1 THEN card_bin_country END)
INTO #pay FROM p GROUP BY booking_id;
CREATE CLUSTERED INDEX ix_pay ON #pay(booking_id);
GO
/* =====================================================================
 BATCH 5 : feat.Booking_Fraud_Features   (Objective 3, real-time features only)
 Target: is_fraud (train only where is_labelled = 1; label is empty in the last 45 days).
 baseline_* columns are the legacy rule engine, for comparison only, never as inputs.
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Booking_Fraud_Features;
SELECT b.booking_id, b.customer_id, b.booking_ts, b.flight_id,
   b.is_fraud, is_labelled = CASE WHEN b.is_fraud IS NULL THEN 0 ELSE 1 END,
   account_age_days = DATEDIFF(DAY, c.signup_date, b.booking_date),
   booking_hour = DATEPART(HOUR, b.booking_ts),
   is_night = CASE WHEN DATEPART(HOUR, b.booking_ts) < 6 THEN 1 ELSE 0 END,
   booking_dow = DATEDIFF(DAY, '19000101', b.booking_date) % 7 + 1,
   lead_days = DATEDIFF(DAY, b.booking_date, CAST(f.scheduled_departure AS DATE)),
   is_short_lead = CASE WHEN DATEDIFF(DAY, b.booking_date, CAST(f.scheduled_departure AS DATE)) <= 1 THEN 1 ELSE 0 END,
   b.fare_usd, b.ancillary_usd, fare_to_base_ratio = b.fare_usd / NULLIF(r.base_fare_usd, 0),
   b.fare_class, b.channel, b.payment_method, b.currency, has_promo = CASE WHEN b.promo_code IS NOT NULL THEN 1 ELSE 0 END,
   b.payment_attempts, n_pay_attempts = pay.n_pay_attempts, pay.any_3ds_failed, pay.any_3ds_used,
   ip_billing_mismatch = CASE WHEN b.ip_country IS NOT NULL AND b.billing_country IS NOT NULL AND b.ip_country <> b.billing_country THEN 1 ELSE 0 END,
   card_billing_mismatch = CASE WHEN pay.first_card_bin_country IS NOT NULL AND b.billing_country IS NOT NULL AND pay.first_card_bin_country <> b.billing_country THEN 1 ELSE 0 END,
   accounts_on_device_prior = ISNULL(dv.n, 0),
   is_new_device = nd.is_new, has_device = CASE WHEN b.device_id IS NOT NULL THEN 1 ELSE 0 END,
   prior_bookings = ISNULL(h.n_total, 0), prior_bookings_24h = ISNULL(h24.n_24h, 0),
   failed_logins_24h = ISNULL(ev24.failed24, 0), password_resets_48h = ISNULL(ev.pw48, 0), email_changes_48h = ISNULL(ev.email48, 0),
   mfa_disabled_48h = ISNULL(ev.mfa48, 0), new_devices_48h = ISNULL(ev.newdev48, 0),
   ato_signal_count_48h = ISNULL(ev.pw48, 0) + ISNULL(ev.email48, 0) + ISNULL(ev.mfa48, 0) + ISNULL(ev.newdev48, 0),
   c.loyalty_tier, c.email_verified, c.phone_verified, is_corporate = CASE WHEN c.corporate_account_id IS NOT NULL THEN 1 ELSE 0 END,
   b.baseline_rule_action, b.baseline_rule_score
INTO feat.Booking_Fraud_Features
FROM feat.Booking_Base b
LEFT JOIN feat.v_customer c ON c.customer_id = b.customer_id
LEFT JOIN feat.v_flight f   ON f.flight_id = b.flight_id
LEFT JOIN feat.v_route r    ON r.route_id = f.route_id
LEFT JOIN #pay pay          ON pay.booking_id = b.booking_id
OUTER APPLY (SELECT n = COUNT(*) FROM #dev d WHERE d.device_id = b.device_id AND d.customer_id <> b.customer_id AND d.first_seen < b.booking_ts) dv
OUTER APPLY (SELECT is_new = CASE WHEN b.device_id IS NULL THEN NULL
                 WHEN EXISTS (SELECT 1 FROM #dev d2 WHERE d2.customer_id = b.customer_id AND d2.device_id = b.device_id AND d2.first_seen < b.booking_ts) THEN 0 ELSE 1 END) nd
OUTER APPLY (SELECT n_total = COUNT(*) FROM feat.Booking_Base x WHERE x.customer_id = b.customer_id AND x.booking_ts < b.booking_ts) h
OUTER APPLY (SELECT n_24h = COUNT(*) FROM feat.Booking_Base x WHERE x.customer_id = b.customer_id AND x.booking_ts < b.booking_ts
          AND x.booking_ts >= DATEADD(HOUR, -24, b.booking_ts)) h24
OUTER APPLY (SELECT failed24 = SUM(e.f_fail) FROM #ev e WHERE e.customer_id = b.customer_id AND e.event_ts < b.booking_ts
          AND e.event_ts >= DATEADD(HOUR, -24, b.booking_ts)) ev24
OUTER APPLY (SELECT pw48 = SUM(e.f_pw), email48 = SUM(e.f_email), mfa48 = SUM(e.f_mfa), newdev48 = SUM(e.f_newdev)
      FROM #ev e WHERE e.customer_id = b.customer_id AND e.event_ts < b.booking_ts AND e.event_ts >= DATEADD(HOUR, -48, b.booking_ts)) ev;
CREATE UNIQUE CLUSTERED INDEX ix_bff ON feat.Booking_Fraud_Features(booking_id);
GO
/* =====================================================================
 BATCH 6 : feat.Redemption_Fraud_Features   (Objective 3, loyalty redemptions)
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Redemption_Fraud_Features;
SELECT r.redemption_id, r.customer_id, r.redemption_ts,
   is_fraud = r.confirmed_fraud, is_labelled = CASE WHEN r.confirmed_fraud IS NULL THEN 0 ELSE 1 END,
   account_age_days = DATEDIFF(DAY, c.signup_date, CAST(r.redemption_ts AS DATE)),
   redemption_hour = DATEPART(HOUR, r.redemption_ts),
   is_night = CASE WHEN DATEPART(HOUR, r.redemption_ts) < 6 THEN 1 ELSE 0 END,
   redemption_dow = DATEDIFF(DAY, '19000101', CAST(r.redemption_ts AS DATE)) % 7 + 1,
   r.redemption_type, r.channel, r.points_redeemed, r.points_balance_before,
   redeem_ratio = r.points_redeemed / NULLIF(r.points_balance_before, 0),
   is_balance_drain = CASE WHEN r.points_redeemed / NULLIF(r.points_balance_before, 0) >= 0.9 THEN 1 ELSE 0 END,
   r.value_usd, value_per_point = r.value_usd / NULLIF(r.points_redeemed, 0),
   has_destination = CASE WHEN r.destination_iata IS NOT NULL THEN 1 ELSE 0 END,
   accounts_on_device_prior = ISNULL(dv.n, 0),
   is_new_device = nd.is_new, has_device = CASE WHEN r.device_id IS NOT NULL THEN 1 ELSE 0 END,
   prior_redemptions = ISNULL(h.n, 0),
   days_since_last_redemption = DATEDIFF(DAY, h.last_ts, r.redemption_ts),
   failed_logins_24h = ISNULL(ev24.failed24, 0), password_resets_48h = ISNULL(ev.pw48, 0), email_changes_48h = ISNULL(ev.email48, 0),
   mfa_disabled_48h = ISNULL(ev.mfa48, 0), new_devices_48h = ISNULL(ev.newdev48, 0),
   ato_signal_count_48h = ISNULL(ev.pw48, 0) + ISNULL(ev.email48, 0) + ISNULL(ev.mfa48, 0) + ISNULL(ev.newdev48, 0),
   c.loyalty_tier,
   tier_rank = CASE WHEN UPPER(c.loyalty_tier) LIKE 'PLAT%' THEN 4 WHEN UPPER(c.loyalty_tier) LIKE 'GOLD%' THEN 3
            WHEN UPPER(c.loyalty_tier) LIKE 'SILV%' THEN 2 WHEN UPPER(c.loyalty_tier) LIKE 'BLUE%' THEN 1 ELSE 0 END,
   c.email_verified, c.phone_verified,
   baseline_rule_action = r.rule_engine_action
INTO feat.Redemption_Fraud_Features
FROM feat.v_redemption r
LEFT JOIN feat.v_customer c ON c.customer_id = r.customer_id
OUTER APPLY (SELECT n = COUNT(*) FROM #dev d WHERE d.device_id = r.device_id AND d.customer_id <> r.customer_id AND d.first_seen < r.redemption_ts) dv
OUTER APPLY (SELECT is_new = CASE WHEN r.device_id IS NULL THEN NULL
                 WHEN EXISTS (SELECT 1 FROM #dev d2 WHERE d2.customer_id = r.customer_id AND d2.device_id = r.device_id AND d2.first_seen < r.redemption_ts) THEN 0 ELSE 1 END) nd
OUTER APPLY (SELECT n = COUNT(*), last_ts = MAX(x.redemption_ts) FROM feat.v_redemption x WHERE x.customer_id = r.customer_id AND x.redemption_ts < r.redemption_ts) h
OUTER APPLY (SELECT failed24 = SUM(e.f_fail) FROM #ev e WHERE e.customer_id = r.customer_id AND e.event_ts < r.redemption_ts
          AND e.event_ts >= DATEADD(HOUR, -24, r.redemption_ts)) ev24
OUTER APPLY (SELECT pw48 = SUM(e.f_pw), email48 = SUM(e.f_email), mfa48 = SUM(e.f_mfa), newdev48 = SUM(e.f_newdev)
      FROM #ev e WHERE e.customer_id = r.customer_id AND e.event_ts < r.redemption_ts AND e.event_ts >= DATEADD(HOUR, -48, r.redemption_ts)) ev
WHERE r.redemption_id IS NOT NULL;
CREATE UNIQUE CLUSTERED INDEX ix_rff ON feat.Redemption_Fraud_Features(redemption_id);
GO
/* =====================================================================
 BATCH 7 : feat.Channel_Month   (Objective 1: tickets and revenue per channel and month)
 Targets: tickets, revenue_usd.  Inputs: calendar, lags (earlier months only), marketing data.
 Time-based split: train to 2024-09, test 2024-10 to 2024-12.
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Channel_Month;
;WITH months AS (SELECT m = DATEFROMPARTS(YEAR(booking_date), MONTH(booking_date), 1)
        FROM feat.Booking_Base WHERE booking_date IS NOT NULL GROUP BY DATEFROMPARTS(YEAR(booking_date), MONTH(booking_date), 1)),
  chs AS (SELECT channel FROM (VALUES ('Web'),('App'),('OTA'),('Corporate'),('Travel Agent'),('Call Centre')) v(channel)),
  bk AS (SELECT m = DATEFROMPARTS(YEAR(booking_date), MONTH(booking_date), 1), channel,
         tickets = COUNT(*), revenue_usd = SUM(fare_usd + ISNULL(ancillary_usd, 0)),
         avg_fare_usd = AVG(fare_usd), pct_business_first = AVG(CASE WHEN fare_class IN ('Business','First') THEN 1.0 ELSE 0.0 END)
      FROM feat.Booking_Base WHERE is_valid_booking = 1 AND booking_date IS NOT NULL
      GROUP BY DATEFROMPARTS(YEAR(booking_date), MONTH(booking_date), 1), channel),
  cp AS (SELECT m = DATEFROMPARTS(YEAR(month), MONTH(month), 1),
         channel = CASE WHEN UPPER(channel) LIKE '%CORP%' THEN 'Corporate' WHEN UPPER(channel) LIKE '%WEB%' THEN 'Web'
                 WHEN UPPER(channel) LIKE '%APP%' THEN 'App' WHEN UPPER(channel) LIKE '%ONLINE%' OR UPPER(channel) LIKE '%OTA%' THEN 'OTA'
                 WHEN UPPER(channel) LIKE '%AGENT%' THEN 'Travel Agent' WHEN UPPER(channel) LIKE '%CALL%' THEN 'Call Centre' ELSE 'Other' END,
         sessions = SUM(sessions), marketing_spend_usd = SUM(marketing_spend_usd),
         commission_rate_pct = AVG(commission_rate_pct), distribution_cost_usd = SUM(distribution_cost_usd),
         promo_active = MAX(promo_active)
      FROM feat.v_chperf WHERE month IS NOT NULL
      GROUP BY DATEFROMPARTS(YEAR(month), MONTH(month), 1),
          CASE WHEN UPPER(channel) LIKE '%CORP%' THEN 'Corporate' WHEN UPPER(channel) LIKE '%WEB%' THEN 'Web'
             WHEN UPPER(channel) LIKE '%APP%' THEN 'App' WHEN UPPER(channel) LIKE '%ONLINE%' OR UPPER(channel) LIKE '%OTA%' THEN 'OTA'
             WHEN UPPER(channel) LIKE '%AGENT%' THEN 'Travel Agent' WHEN UPPER(channel) LIKE '%CALL%' THEN 'Call Centre' ELSE 'Other' END),
  g AS (SELECT mo.m, c.channel, tickets = ISNULL(bk.tickets, 0), revenue_usd = ISNULL(bk.revenue_usd, 0),
         bk.avg_fare_usd, bk.pct_business_first,
         cp.sessions, cp.marketing_spend_usd, cp.commission_rate_pct, cp.distribution_cost_usd, cp.promo_active
     FROM months mo CROSS JOIN chs c
     LEFT JOIN bk ON bk.m = mo.m AND bk.channel = c.channel
     LEFT JOIN cp ON cp.m = mo.m AND cp.channel = c.channel)
SELECT g.m AS month_start, g.channel,
   month_num = MONTH(g.m), quarter_num = DATEPART(QUARTER, g.m), year_num = YEAR(g.m),
   month_index = DATEDIFF(MONTH, '2022-01-01', g.m),
   is_peak_month = CASE WHEN MONTH(g.m) IN (6,7,8,12) THEN 1 ELSE 0 END,
   g.sessions, g.marketing_spend_usd, g.commission_rate_pct, g.distribution_cost_usd, g.promo_active,
   tickets_lag1 = LAG(g.tickets, 1) OVER (PARTITION BY g.channel ORDER BY g.m),
   tickets_lag2 = LAG(g.tickets, 2) OVER (PARTITION BY g.channel ORDER BY g.m),
   tickets_lag3 = LAG(g.tickets, 3) OVER (PARTITION BY g.channel ORDER BY g.m),
   tickets_lag12 = LAG(g.tickets, 12) OVER (PARTITION BY g.channel ORDER BY g.m),
   tickets_roll3 = AVG(CAST(g.tickets AS FLOAT)) OVER (PARTITION BY g.channel ORDER BY g.m ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
   revenue_lag1 = LAG(g.revenue_usd, 1) OVER (PARTITION BY g.channel ORDER BY g.m),
   revenue_lag2 = LAG(g.revenue_usd, 2) OVER (PARTITION BY g.channel ORDER BY g.m),
   revenue_lag3 = LAG(g.revenue_usd, 3) OVER (PARTITION BY g.channel ORDER BY g.m),
   revenue_lag12 = LAG(g.revenue_usd, 12) OVER (PARTITION BY g.channel ORDER BY g.m),
   revenue_roll3 = AVG(g.revenue_usd) OVER (PARTITION BY g.channel ORDER BY g.m ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
   sessions_lag1 = LAG(g.sessions, 1) OVER (PARTITION BY g.channel ORDER BY g.m),
   spend_lag1 = LAG(g.marketing_spend_usd, 1) OVER (PARTITION BY g.channel ORDER BY g.m),
   avg_fare_lag1 = LAG(g.avg_fare_usd, 1) OVER (PARTITION BY g.channel ORDER BY g.m),
   tickets_growth_lag1 = LAG(g.tickets, 1) OVER (PARTITION BY g.channel ORDER BY g.m) * 1.0
              / NULLIF(LAG(g.tickets, 2) OVER (PARTITION BY g.channel ORDER BY g.m), 0) - 1,
   g.tickets, g.revenue_usd
INTO feat.Channel_Month
FROM g;
CREATE UNIQUE CLUSTERED INDEX ix_cm ON feat.Channel_Month(channel, month_start);
GO
/* =====================================================================
 BATCH 8 : feat.Route_Profile (served routes) and feat.Route_Candidates (unserved)
 Objective 5: train a regressor on Route_Profile (target avg_net_profit_margin /
 incident_rate), then score Route_Candidates with the same input columns.
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Route_Profile, feat.Route_Candidates, #srch;
SELECT origin, destination,
   total_searches = SUM(ISNULL(web_searches,0) + ISNULL(app_searches,0) + ISNULL(ota_searches,0)),
   weeks_observed = COUNT(DISTINCT week_start),
   avg_weekly_searches = SUM(ISNULL(web_searches,0) + ISNULL(app_searches,0) + ISNULL(ota_searches,0)) * 1.0 / NULLIF(COUNT(DISTINCT week_start), 0),
   pct_searches_app = SUM(ISNULL(app_searches,0)) * 1.0 / NULLIF(SUM(ISNULL(web_searches,0) + ISNULL(app_searches,0) + ISNULL(ota_searches,0)), 0),
   avg_quoted_fare_usd = AVG(avg_quoted_fare_usd), total_visitors = SUM(unique_visitors)
INTO #srch FROM feat.v_search WHERE origin IS NOT NULL AND destination IS NOT NULL GROUP BY origin, destination;
CREATE CLUSTERED INDEX ix_srch ON #srch(origin, destination);
SELECT r.route_id, r.origin, r.destination, r.distance_km, r.route_type, r.base_fare_usd, r.competitor_count,
   o.safety_rating AS origin_safety_rating, o.weather_risk AS origin_weather_risk, o.population_m AS origin_population_m,
   o.gdp_per_capita_k AS origin_gdp_k, o.tourism_index AS origin_tourism_index, o.business_index AS origin_business_index, o.is_hub AS origin_is_hub,
   d.safety_rating AS dest_safety_rating, d.weather_risk AS dest_weather_risk, d.population_m AS dest_population_m,
   d.gdp_per_capita_k AS dest_gdp_k, d.tourism_index AS dest_tourism_index, d.business_index AS dest_business_index,
   d.runway_length_m AS dest_runway_length_m, d.is_hub AS dest_is_hub,
   route_safety_score = (o.safety_rating + d.safety_rating) / 2.0, route_weather_risk = (o.weather_risk + d.weather_risk) / 2.0,
   s.total_searches, s.avg_weekly_searches, s.pct_searches_app, s.avg_quoted_fare_usd, s.total_visitors,
   p.n_flights, p.avg_net_profit_margin, med.median_margin AS median_net_profit_margin, p.incident_rate, p.delay15_rate,
   p.avg_load_factor, p.avg_arr_delay_min, p.avg_net_profit_usd
INTO feat.Route_Profile
FROM feat.v_route r
JOIN feat.v_airport o ON o.iata = r.origin
JOIN feat.v_airport d ON d.iata = r.destination
LEFT JOIN #srch s ON s.origin = r.origin AND s.destination = r.destination
LEFT JOIN (SELECT route_id, n_flights = COUNT(*), avg_net_profit_margin = AVG(net_profit_margin),
         incident_rate = AVG(CAST(incident_flag AS FLOAT)), delay15_rate = AVG(CAST(is_delayed_15 AS FLOAT)),
         avg_load_factor = AVG(load_factor), avg_arr_delay_min = AVG(arr_delay_min), avg_net_profit_usd = AVG(net_profit_usd)
     FROM feat.Flight_Features WHERE use_for_model = 1 GROUP BY route_id) p ON p.route_id = r.route_id
OUTER APPLY (SELECT TOP 1 median_margin = PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x.net_profit_margin) OVER ()
      FROM feat.Flight_Features x WHERE x.route_id = r.route_id AND x.use_for_model = 1) med
WHERE r.route_id IS NOT NULL;
CREATE CLUSTERED INDEX ix_rp ON feat.Route_Profile(route_id);
;WITH cand AS (SELECT * FROM feat.v_airport WHERE served = 0 AND iata IS NOT NULL AND lat IS NOT NULL AND lon IS NOT NULL),
   hubs AS (SELECT * FROM feat.v_airport WHERE is_hub = 1 AND lat IS NOT NULL AND lon IS NOT NULL),
   pr AS (SELECT c.iata AS cand_iata, h.iata AS hub_iata, y.dist,
          rk = ROW_NUMBER() OVER (PARTITION BY c.iata ORDER BY y.dist)
      FROM cand c CROSS JOIN hubs h
      CROSS APPLY (SELECT a = POWER(SIN(RADIANS(c.lat - h.lat) / 2), 2)
                 + COS(RADIANS(h.lat)) * COS(RADIANS(c.lat)) * POWER(SIN(RADIANS(c.lon - h.lon) / 2), 2)) x
      CROSS APPLY (SELECT dist = 2 * 6371 * ASIN(SQRT(CASE WHEN x.a > 1 THEN 1 ELSE x.a END))) y)
SELECT route_id = CAST(NULL AS NVARCHAR(50)), origin = o.iata, destination = d.iata, distance_km = pr.dist,
   route_type = CAST(NULL AS NVARCHAR(200)), base_fare_usd = CAST(NULL AS FLOAT), competitor_count = CAST(NULL AS FLOAT),
   o.safety_rating AS origin_safety_rating, o.weather_risk AS origin_weather_risk, o.population_m AS origin_population_m,
   o.gdp_per_capita_k AS origin_gdp_k, o.tourism_index AS origin_tourism_index, o.business_index AS origin_business_index, o.is_hub AS origin_is_hub,
   d.safety_rating AS dest_safety_rating, d.weather_risk AS dest_weather_risk, d.population_m AS dest_population_m,
   d.gdp_per_capita_k AS dest_gdp_k, d.tourism_index AS dest_tourism_index, d.business_index AS dest_business_index,
   d.runway_length_m AS dest_runway_length_m, d.is_hub AS dest_is_hub,
   route_safety_score = (o.safety_rating + d.safety_rating) / 2.0, route_weather_risk = (o.weather_risk + d.weather_risk) / 2.0,
   s.total_searches, s.avg_weekly_searches, s.pct_searches_app, s.avg_quoted_fare_usd, s.total_visitors,
   candidate_total_searches = SUM(ISNULL(s.total_searches, 0)) OVER (PARTITION BY d.iata),
   d.city AS dest_city, d.country AS dest_country
INTO feat.Route_Candidates
FROM pr
JOIN feat.v_airport d ON d.iata = pr.cand_iata
JOIN feat.v_airport o ON o.iata = pr.hub_iata
LEFT JOIN #srch s ON s.origin = o.iata AND s.destination = d.iata
WHERE pr.rk <= 4;
GO
/* =====================================================================
 BATCH 9 : feat.Feedback_Features   (Objective 4: satisfaction regression)
 Target: overall_satisfaction (1-10).  Sub-ratings are driver analysis inputs;
 drop them if the goal is to predict satisfaction before the survey.
 ===================================================================== */
SET NOCOUNT ON;
DROP TABLE IF EXISTS feat.Feedback_Features;
SELECT fb.feedback_id, fb.booking_id, fb.customer_id, fb.flight_id, fb.survey_date, fb.survey_channel,
   fb.overall_satisfaction, fb.nps_score,
   fb.seat_comfort, fb.food_quality, fb.entertainment, fb.crew_service, fb.cleanliness, fb.punctuality_rating,
   fb.safety_concern_reported,
   ff.status AS flight_status, ff.arr_delay_min, ff.is_delayed_15, ff.incident_flag, ff.delay_cause,
   ff.dep_hour, ff.dep_dow, ff.distance_km, ff.route_type, ff.aircraft_model, ff.aircraft_age_years,
   ff.weather_severity, ff.load_factor, ff.is_disrupted,
   b.fare_class, b.channel, b.fare_usd,
   c.loyalty_tier,
   tier_rank = CASE WHEN UPPER(c.loyalty_tier) LIKE 'PLAT%' THEN 4 WHEN UPPER(c.loyalty_tier) LIKE 'GOLD%' THEN 3
            WHEN UPPER(c.loyalty_tier) LIKE 'SILV%' THEN 2 WHEN UPPER(c.loyalty_tier) LIKE 'BLUE%' THEN 1 ELSE 0 END,
   customer_age_years = DATEDIFF(YEAR, c.date_of_birth, CAST(fb.survey_date AS DATE)),
   tenure_days = DATEDIFF(DAY, c.signup_date, CAST(fb.survey_date AS DATE)),
   prior_tickets = ISNULL(t.n, 0)
INTO feat.Feedback_Features
FROM feat.v_feedback fb
LEFT JOIN feat.Flight_Features ff ON ff.flight_id = fb.flight_id
LEFT JOIN feat.Booking_Base b     ON b.booking_id = fb.booking_id
LEFT JOIN feat.v_customer c       ON c.customer_id = fb.customer_id
OUTER APPLY (SELECT n = COUNT(*) FROM feat.v_ticket tk WHERE tk.customer_id = fb.customer_id AND tk.created_at < fb.survey_date) t
WHERE fb.feedback_id IS NOT NULL;
CREATE UNIQUE CLUSTERED INDEX ix_fbf ON feat.Feedback_Features(feedback_id);
GO
/* =====================================================================
 FINAL : what was built, plus sanity checks on the targets
 ===================================================================== */
SET NOCOUNT ON;
SELECT table_name = t.name,
   row_count = SUM(p.rows),
   column_count = (SELECT COUNT(*) FROM sys.columns c WHERE c.object_id = t.object_id)
FROM sys.tables t JOIN sys.partitions p ON p.object_id = t.object_id AND p.index_id IN (0, 1)
WHERE SCHEMA_NAME(t.schema_id) = 'feat'
GROUP BY t.name, t.object_id ORDER BY t.name;
SELECT missing_table = v.n FROM (VALUES ('Booking_Base'),('Flight_Features'),('Customer_Features'),('Booking_Fraud_Features'),
   ('Redemption_Fraud_Features'),('Channel_Month'),('Route_Profile'),('Route_Candidates'),('Feedback_Features')) v(n)
WHERE OBJECT_ID('feat.' + v.n) IS NULL;
SELECT 'Churn rate (Customer_Features)' AS check_name, CAST(AVG(CAST(churned AS FLOAT)) AS DECIMAL(8,4)) AS value, COUNT(*) AS n FROM feat.Customer_Features
UNION ALL SELECT 'Booking fraud rate (labelled rows)', CAST(AVG(CAST(is_fraud AS FLOAT)) AS DECIMAL(8,4)), COUNT(*) FROM feat.Booking_Fraud_Features WHERE is_labelled = 1
UNION ALL SELECT 'Redemption fraud rate (labelled rows)', CAST(AVG(CAST(is_fraud AS FLOAT)) AS DECIMAL(8,4)), COUNT(*) FROM feat.Redemption_Fraud_Features WHERE is_labelled = 1
UNION ALL SELECT 'Flights usable for modelling', CAST(AVG(CAST(is_delayed_15 AS FLOAT)) AS DECIMAL(8,4)), COUNT(*) FROM feat.Flight_Features WHERE use_for_model = 1
UNION ALL SELECT 'Average net profit margin (modelled flights)', CAST(AVG(net_profit_margin) AS DECIMAL(8,4)), COUNT(*) FROM feat.Flight_Features WHERE use_for_model = 1
UNION ALL SELECT 'Incident rate (modelled flights)', CAST(AVG(CAST(incident_flag AS FLOAT)) AS DECIMAL(8,4)), COUNT(*) FROM feat.Flight_Features WHERE use_for_model = 1
UNION ALL SELECT 'Channel-month rows with tickets > 0', CAST(AVG(CASE WHEN tickets > 0 THEN 1.0 ELSE 0.0 END) AS DECIMAL(8,4)), COUNT(*) FROM feat.Channel_Month
UNION ALL SELECT 'Candidate routes scored later', NULL, COUNT(*) FROM feat.Route_Candidates;
GO
```

---

## 7. Create Relationship Table

Script: `sql/04_relationship_table.sql`.

- Finds every link between the dimension and fact tables from declared foreign keys, matching key names, airport codes and currency codes.
- Builds `dbo.Relationship_Table`: one row per link, with cardinality, child rows, **orphan rows** and a Power BI active flag.
- Builds `dbo.Star_Schema_Tables` (role, grain, rows, primary key) and `dbo.vw_PowerBI_Relationships` for the Power BI model view.
- Can create real `FOREIGN KEY` constraints, so SSMS diagrams and Power BI pick up the star schema.
- Safe to re-run.

### Charts

<img width="1657" height="1069" alt="star_schema" src="https://github.com/user-attachments/assets/eb0f426c-5447-4cae-aef2-19f69d8688f7" />
</p>

### Code: relationship table (T-SQL)

```sql
USE Aurelia_Airways;
SET NOCOUNT ON;
SET ANSI_WARNINGS OFF;
DECLARE @create_foreign_keys BIT = 1;
DROP TABLE IF EXISTS #r_tbl, #r_cols, #r_decl, #r_rel;
DROP VIEW  IF EXISTS dbo.vw_PowerBI_Relationships;
DROP TABLE IF EXISTS dbo.Relationship_Table, dbo.Star_Schema_Tables;

SELECT sch = s.name, tbl = t.name, obj = t.object_id,
   role = CASE WHEN t.name LIKE 'Dim[_]%' THEN 'Dimension' ELSE 'Fact' END
INTO #r_tbl FROM sys.tables t JOIN sys.schemas s ON s.schema_id = t.schema_id
WHERE t.name LIKE 'Dim[_]%' OR t.name LIKE 'Fact[_]%';
IF NOT EXISTS (SELECT 1 FROM #r_tbl) THROW 50001, 'No Dim_* / Fact_* tables found.', 1;
SELECT t.sch, t.tbl, t.role, col = c.name, c.column_id, dt = ty.name, c.is_nullable,
   is_pk = CAST(CASE WHEN EXISTS (SELECT 1 FROM sys.indexes i JOIN sys.index_columns ic ON ic.object_id = i.object_id AND ic.index_id = i.index_id
                   WHERE i.object_id = c.object_id AND i.is_primary_key = 1 AND ic.column_id = c.column_id) THEN 1 ELSE 0 END AS INT)
INTO #r_cols
FROM #r_tbl t JOIN sys.columns c ON c.object_id = t.obj JOIN sys.types ty ON ty.user_type_id = c.user_type_id;
UPDATE c SET is_pk = 1 FROM #r_cols c
WHERE NOT EXISTS (SELECT 1 FROM #r_cols x WHERE x.tbl = c.tbl AND x.is_pk = 1)
 AND c.column_id = (SELECT MIN(y.column_id) FROM #r_cols y WHERE y.tbl = c.tbl);

SELECT child = ct.name, col = cc.name, parent = pt.name, pcol = pc.name, fk_name = fk.name
INTO #r_decl
FROM sys.foreign_key_columns fkc
JOIN sys.foreign_keys fk ON fk.object_id = fkc.constraint_object_id
JOIN sys.tables ct ON ct.object_id = fkc.parent_object_id
JOIN sys.columns cc ON cc.object_id = fkc.parent_object_id AND cc.column_id = fkc.parent_column_id
JOIN sys.tables pt ON pt.object_id = fkc.referenced_object_id
JOIN sys.columns pc ON pc.object_id = fkc.referenced_object_id AND pc.column_id = fkc.referenced_column_id
WHERE (ct.name LIKE 'Dim[_]%' OR ct.name LIKE 'Fact[_]%') AND (pt.name LIKE 'Dim[_]%' OR pt.name LIKE 'Fact[_]%');

CREATE TABLE #r_rel(child SYSNAME, col SYSNAME, parent SYSNAME, pcol SYSNAME, source VARCHAR(40), priority INT);
INSERT #r_rel SELECT child, col, parent, pcol, 'Declared FK', 1 FROM #r_decl;
INSERT #r_rel
SELECT c.tbl, c.col, p.tbl, p.col, 'Inferred (key name)', 2
FROM #r_cols c JOIN #r_cols p ON p.is_pk = 1 AND p.tbl <> c.tbl
      AND (c.col = p.col OR (c.col LIKE '%[_]key' AND c.col LIKE '%' + p.col))
WHERE c.is_pk = 0 AND (SELECT COUNT(*) FROM #r_cols z WHERE z.tbl = p.tbl AND z.is_pk = 1) = 1;
INSERT #r_rel
SELECT c.tbl, c.col, p.tbl, p.col, 'Inferred (natural key)', 3
FROM #r_cols c JOIN #r_cols p ON p.role = 'Dimension' AND p.is_pk = 0 AND p.col LIKE '%[_]id' AND p.tbl <> c.tbl AND c.col = p.col
WHERE c.is_pk = 0 AND c.col <> 'corporate_account_id';
INSERT #r_rel
SELECT c.tbl, c.col, p.tbl, p.col, 'Inferred (code)', 4
FROM #r_cols c JOIN #r_cols p ON p.tbl = 'Dim_Airport' AND p.col = 'iata'
WHERE c.tbl <> 'Dim_Airport' AND c.col IN ('origin','destination','origin_iata','destination_iata') AND c.is_pk = 0;
INSERT #r_rel
SELECT c.tbl, c.col, p.tbl, p.col, 'Inferred (code)', 4
FROM #r_cols c JOIN #r_cols p ON p.tbl = 'Dim_Currency' AND p.col IN ('currency_code','currency')
WHERE c.tbl <> 'Dim_Currency' AND c.col IN ('currency','currency_code') AND c.is_pk = 0;

;WITH d AS (SELECT *, rn = ROW_NUMBER() OVER (PARTITION BY child, col, parent ORDER BY priority) FROM #r_rel),
   u AS (SELECT d.child, d.col, d.parent, d.pcol, d.source, d.priority FROM d WHERE rn = 1),
   a AS (SELECT u.*, act = ROW_NUMBER() OVER (PARTITION BY u.child, u.parent
                         ORDER BY CASE WHEN u.col = u.pcol THEN 0 ELSE 1 END, CASE WHEN u.col LIKE '%origin%' THEN 0 ELSE 1 END, u.col) FROM u)
SELECT relationship_id = CAST(ROW_NUMBER() OVER (ORDER BY ct.role DESC, a.child, a.col) AS INT),
   child_schema = ct.sch, child_table = a.child, child_column = a.col, child_role = ct.role,
   parent_schema = pt.sch, parent_table = a.parent, parent_column = a.pcol, parent_role = pt.role,
   relationship_type = CASE WHEN ct.role = 'Fact' AND pt.role = 'Dimension' THEN 'Fact to Dimension'
                WHEN ct.role = 'Fact' AND pt.role = 'Fact' THEN 'Fact to Fact'
                WHEN ct.role = 'Dimension' AND pt.role = 'Dimension' THEN 'Dimension to Dimension'
                ELSE 'Dimension to Fact' END,
   cardinality = CAST('Many-to-One' AS VARCHAR(20)),
   source = a.source,
   is_active_in_model = CAST(CASE WHEN a.act = 1 THEN 1 ELSE 0 END AS BIT),
   role_playing_note = CAST(CASE WHEN EXISTS (SELECT 1 FROM u u2 WHERE u2.child = a.child AND u2.parent = a.parent AND u2.col <> a.col)
                  THEN CASE WHEN a.act = 1 THEN 'Role-playing dimension: active link' ELSE 'Role-playing dimension: inactive link (use USERELATIONSHIP in DAX)' END END AS NVARCHAR(100)),
   child_rows = CAST(NULL AS BIGINT), child_null_keys = CAST(NULL AS BIGINT), child_distinct_keys = CAST(NULL AS BIGINT),
   parent_rows = CAST(NULL AS BIGINT), parent_distinct_keys = CAST(NULL AS BIGINT),
   orphan_rows = CAST(NULL AS BIGINT), unknown_member_rows = CAST(NULL AS BIGINT),
   match_rate_pct = CAST(NULL AS DECIMAL(7,3)), parent_key_unique = CAST(NULL AS BIT),
   health_status = CAST(NULL AS VARCHAR(10)), health_note = CAST(NULL AS NVARCHAR(200)),
   fk_constraint_name = CAST((SELECT TOP 1 fk_name FROM #r_decl x WHERE x.child = a.child AND x.col = a.col AND x.parent = a.parent) AS SYSNAME),
   fk_status = CAST(NULL AS NVARCHAR(200))
INTO dbo.Relationship_Table
FROM a JOIN #r_tbl ct ON ct.tbl = a.child JOIN #r_tbl pt ON pt.tbl = a.parent;
ALTER TABLE dbo.Relationship_Table ALTER COLUMN relationship_id INT NOT NULL;
ALTER TABLE dbo.Relationship_Table ADD CONSTRAINT PK_Relationship_Table PRIMARY KEY (relationship_id);

DECLARE @id INT = 0, @cs SYSNAME, @ct SYSNAME, @cc SYSNAME, @ps SYSNAME, @pt SYSNAME, @pc SYSNAME, @sql NVARCHAR(MAX), @c NVARCHAR(400), @p NVARCHAR(400), @ccol NVARCHAR(300), @pcol NVARCHAR(300), @num BIT;
WHILE 1 = 1
BEGIN
  SELECT TOP (1) @id = relationship_id, @cs = child_schema, @ct = child_table, @cc = child_column, @ps = parent_schema, @pt = parent_table, @pc = parent_column
  FROM dbo.Relationship_Table WHERE relationship_id > @id ORDER BY relationship_id;
  IF @@ROWCOUNT = 0 BREAK;
  SET @c = QUOTENAME(@cs) + '.' + QUOTENAME(@ct);  SET @p = QUOTENAME(@ps) + '.' + QUOTENAME(@pt);
  SET @ccol = QUOTENAME(@cc);  SET @pcol = QUOTENAME(@pc);
  SET @num = CASE WHEN EXISTS (SELECT 1 FROM #r_cols x WHERE x.tbl = @ct AND x.col = @cc AND x.dt IN ('tinyint','smallint','int','bigint'))
          AND EXISTS (SELECT 1 FROM #r_cols y WHERE y.tbl = @pt AND y.col = @pc AND y.dt IN ('tinyint','smallint','int','bigint')) THEN 1 ELSE 0 END;
  SET @sql = N'UPDATE dbo.Relationship_Table SET '
   + N'child_rows = (SELECT COUNT_BIG(*) FROM ' + @c + N'), '
   + N'child_null_keys = (SELECT COUNT_BIG(*) FROM ' + @c + N' WHERE ' + @ccol + N' IS NULL), '
   + N'child_distinct_keys = (SELECT COUNT_BIG(DISTINCT ' + @ccol + N') FROM ' + @c + N'), '
   + N'parent_rows = (SELECT COUNT_BIG(*) FROM ' + @p + N'), '
   + N'parent_distinct_keys = (SELECT COUNT_BIG(DISTINCT ' + @pcol + N') FROM ' + @p + N'), '
   + N'orphan_rows = (SELECT COUNT_BIG(*) FROM ' + @c + N' c WHERE c.' + @ccol + N' IS NOT NULL AND NOT EXISTS (SELECT 1 FROM ' + @p + N' p WHERE p.' + @pcol + N' = c.' + @ccol + N')), '
   + CASE WHEN @num = 1 THEN N'unknown_member_rows = (SELECT COUNT_BIG(*) FROM ' + @c + N' WHERE ' + @ccol + N' = -1) ' ELSE N'unknown_member_rows = NULL ' END
   + N'WHERE relationship_id = ' + CAST(@id AS NVARCHAR(10));
  BEGIN TRY
    EXEC (@sql);
  END TRY
  BEGIN CATCH
    UPDATE dbo.Relationship_Table SET health_status = 'ERROR', health_note = LEFT(ERROR_MESSAGE(), 200) WHERE relationship_id = @id;
  END CATCH
END
UPDATE dbo.Relationship_Table
SET parent_key_unique = CASE WHEN parent_rows = parent_distinct_keys THEN 1 ELSE 0 END,
  match_rate_pct = CASE WHEN child_rows - child_null_keys > 0
             THEN CAST(100.0 * (child_rows - child_null_keys - orphan_rows) / (child_rows - child_null_keys) AS DECIMAL(7,3)) END,
  cardinality = CASE WHEN parent_rows <> parent_distinct_keys THEN 'Many-to-Many'
           WHEN child_rows - child_null_keys = child_distinct_keys THEN 'One-to-One'
           ELSE 'Many-to-One' END
WHERE health_status IS NULL;
UPDATE dbo.Relationship_Table
SET health_status = CASE WHEN parent_rows <> parent_distinct_keys THEN 'FAIL' WHEN orphan_rows > 0 THEN 'WARN' ELSE 'OK' END,
  health_note   = CASE WHEN parent_rows <> parent_distinct_keys THEN 'Parent key is not unique - cannot be the one side of a relationship'
            WHEN orphan_rows > 0 THEN CAST(orphan_rows AS NVARCHAR(20)) + ' child rows have no matching parent row'
            WHEN unknown_member_rows > 0 THEN CAST(unknown_member_rows AS NVARCHAR(20)) + ' rows point at the unknown member (-1)'
            ELSE 'All child keys match' END
WHERE health_status IS NULL;

DECLARE @fk SYSNAME, @err NVARCHAR(300);
SET @id = 0;
WHILE 1 = 1
BEGIN
  SELECT TOP (1) @id = relationship_id, @cs = child_schema, @ct = child_table, @cc = child_column, @ps = parent_schema, @pt = parent_table, @pc = parent_column
  FROM dbo.Relationship_Table WHERE relationship_id > @id ORDER BY relationship_id;
  IF @@ROWCOUNT = 0 BREAK;
  IF EXISTS (SELECT 1 FROM dbo.Relationship_Table WHERE relationship_id = @id AND fk_constraint_name IS NOT NULL)
  BEGIN UPDATE dbo.Relationship_Table SET fk_status = 'Already declared' WHERE relationship_id = @id; CONTINUE; END
  IF @create_foreign_keys = 0
  BEGIN UPDATE dbo.Relationship_Table SET fk_status = 'Not created (switch is 0)' WHERE relationship_id = @id; CONTINUE; END
  IF EXISTS (SELECT 1 FROM dbo.Relationship_Table WHERE relationship_id = @id AND health_status IN ('FAIL','ERROR'))
  BEGIN UPDATE dbo.Relationship_Table SET fk_status = 'Not created (parent key not unique / error)' WHERE relationship_id = @id; CONTINUE; END
  SET @fk = LEFT('FK_' + @ct + '_' + @cc + '_' + @pt, 128);
  SET @sql = N'ALTER TABLE ' + QUOTENAME(@cs) + N'.' + QUOTENAME(@ct) + N' WITH CHECK ADD CONSTRAINT ' + QUOTENAME(@fk)
      + N' FOREIGN KEY (' + QUOTENAME(@cc) + N') REFERENCES ' + QUOTENAME(@ps) + N'.' + QUOTENAME(@pt) + N' (' + QUOTENAME(@pc) + N')';
  BEGIN TRY
    EXEC (@sql);
    UPDATE dbo.Relationship_Table SET fk_constraint_name = @fk, fk_status = 'Created (trusted)' WHERE relationship_id = @id;
  END TRY
  BEGIN CATCH
    SET @err = ERROR_MESSAGE();
    BEGIN TRY
      SET @sql = REPLACE(@sql, 'WITH CHECK', 'WITH NOCHECK');
      EXEC (@sql);
      UPDATE dbo.Relationship_Table SET fk_constraint_name = @fk, fk_status = 'Created (NOCHECK: existing rows violate it)' WHERE relationship_id = @id;
    END TRY
    BEGIN CATCH
      UPDATE dbo.Relationship_Table SET fk_status = LEFT('Not created: ' + ERROR_MESSAGE(), 200) WHERE relationship_id = @id;
    END CATCH
  END CATCH
END

SELECT st.role AS table_role, st.tbl AS table_name, st.sch AS schema_name,
   row_count = (SELECT SUM(p.rows) FROM sys.partitions p WHERE p.object_id = st.obj AND p.index_id IN (0, 1)),
   column_count = (SELECT COUNT(*) FROM #r_cols c WHERE c.tbl = st.tbl),
   primary_key = STUFF((SELECT ', ' + c.col FROM #r_cols c WHERE c.tbl = st.tbl AND c.is_pk = 1 ORDER BY c.column_id FOR XML PATH('')), 1, 2, ''),
   links_out = (SELECT COUNT(*) FROM dbo.Relationship_Table r WHERE r.child_table = st.tbl),
   links_in  = (SELECT COUNT(*) FROM dbo.Relationship_Table r WHERE r.parent_table = st.tbl),
   grain = CASE WHEN st.tbl LIKE '%Booking%'  THEN 'One row per booking'
          WHEN st.tbl LIKE '%Flight%'   THEN 'One row per flight'
          WHEN st.tbl LIKE '%Payment%'  THEN 'One row per payment attempt'
          WHEN st.tbl LIKE '%Feedback%' THEN 'One row per survey response'
          WHEN st.tbl LIKE '%Ticket%'   THEN 'One row per support ticket'
          WHEN st.tbl LIKE '%Maint%'    THEN 'One row per maintenance event'
          WHEN st.tbl LIKE '%Redemp%'   THEN 'One row per loyalty redemption'
          WHEN st.tbl LIKE '%Event%'    THEN 'One row per digital account event'
          WHEN st.tbl LIKE '%Search%'   THEN 'One row per week and airport pair'
          WHEN st.tbl LIKE '%Channel%' AND st.role = 'Fact' THEN 'One row per month, channel and market region'
          WHEN st.tbl LIKE '%Fx%'       THEN 'One row per date and currency'
          WHEN st.tbl = 'Dim_Customer'  THEN 'One row per customer'
          WHEN st.tbl = 'Dim_Airport'   THEN 'One row per airport'
          WHEN st.tbl = 'Dim_Route'     THEN 'One row per directional route'
          WHEN st.tbl = 'Dim_Aircraft'  THEN 'One row per aircraft'
          WHEN st.tbl = 'Dim_Date'      THEN 'One row per calendar day'
          WHEN st.tbl = 'Dim_Channel'   THEN 'One row per sales channel'
          WHEN st.tbl = 'Dim_Currency'  THEN 'One row per currency'
          ELSE 'See data dictionary' END
INTO dbo.Star_Schema_Tables
FROM #r_tbl st;

EXEC('CREATE VIEW dbo.vw_PowerBI_Relationships AS
SELECT relationship_id,
   FromTable = child_table, FromColumn = child_column, ToTable = parent_table, ToColumn = parent_column,
   Cardinality = CASE cardinality WHEN ''Many-to-One'' THEN ''Many to one (*:1)'' WHEN ''One-to-One'' THEN ''One to one (1:1)'' ELSE ''Many to many (*:*)'' END,
   CrossFilterDirection = ''Single'',
   IsActive = is_active_in_model, relationship_type, health_status, role_playing_note
FROM dbo.Relationship_Table');
=====================================================================
 RESULTS
===================================================================== 
SELECT relationship_id, relationship_type, child_table, child_column, parent_table, parent_column, cardinality,
   is_active_in_model, source, child_rows, orphan_rows, unknown_member_rows, match_rate_pct, health_status, health_note, fk_status
FROM dbo.Relationship_Table ORDER BY relationship_id;
SELECT * FROM dbo.Star_Schema_Tables ORDER BY table_role DESC, table_name;
IF EXISTS (SELECT 1 FROM dbo.Relationship_Table WHERE health_status <> 'OK' OR fk_status LIKE 'Not created%' OR fk_status LIKE '%NOCHECK%')
  SELECT relationship_id, child_table, child_column, parent_table, parent_column, health_status, health_note, fk_status
  FROM dbo.Relationship_Table WHERE health_status <> 'OK' OR fk_status LIKE 'Not created%' OR fk_status LIKE '%NOCHECK%' ORDER BY health_status DESC, relationship_id;
IF EXISTS (SELECT 1 FROM dbo.Star_Schema_Tables WHERE links_in + links_out = 0)
  SELECT table_name AS unlinked_table FROM dbo.Star_Schema_Tables WHERE links_in + links_out = 0;
SELECT diagram_line = line FROM (
  SELECT ord = 0, line = CAST('erDiagram' AS NVARCHAR(400))
  UNION ALL
  SELECT ord = relationship_id,
     line = '    ' + child_table + CASE WHEN is_active_in_model = 1 THEN ' }o--|| ' ELSE ' }o..|| ' END + parent_table + ' : "' + child_column + '"'
  FROM dbo.Relationship_Table) d ORDER BY ord;
```

---

## 8. Exploratory Data Analysis

Script: `python/05_exploratory_data_analysis.py`. It reads the `feat.*` tables from SQL Server, changes nothing, and saves every chart. Eight datasets are profiled, one per modelling table. Findings that stood out:

- **Fraud is rare.** 3.26% of bookings and 3.96% of redemptions, so accuracy would be misleading.
- **Churn is balanced enough.** 29.6% of customers churned, so PR AUC and lift work directly.
- **Satisfaction** averages 5.3 of 10.
- **The strongest fraud signal** is accounts seen on the same device before (fraud rings).

**What I did about it**
- Fraud models are judged on **PR AUC and recall at a fixed review share**, not accuracy.
- Missing values are imputed on train only, and missing flags are kept as features.
- Skewed money and count columns get robust scaling (section 13).

### Charts

#### Booking fraud

<img width="1150" height="688" alt="eda_Booking_Fraud_01_missing_values" src="https://github.com/user-attachments/assets/14681146-ae1d-455d-94ec-9cc4813e0423" />
</p>

<img width="697" height="516" alt="eda_Booking_Fraud_02_target_distribution" src="https://github.com/user-attachments/assets/b49f0a3b-9417-4756-9752-159dd281f705" />
</p>

<img width="2063" height="770" alt="eda_Booking_Fraud_03_numeric_distributions" src="https://github.com/user-attachments/assets/d9e821ac-5066-4adc-b2c7-155d5a986a0f" />

<img width="2062" height="1841" alt="eda_Booking_Fraud_04_categories_vs_target" src="https://github.com/user-attachments/assets/0964dc5f-04b1-424d-a62b-a7458e26c81b" />

<img width="1016" height="818" alt="eda_Booking_Fraud_05_correlation_with_target" src="https://github.com/user-attachments/assets/95a8829e-a4e4-4b87-aeec-830d38a5bcc0" />

<img width="1224" height="1097" alt="eda_Booking_Fraud_06_correlation_heatmap" src="https://github.com/user-attachments/assets/250c312e-b23e-4656-be89-8f0cbdf8950c" />

<img width="1805" height="898" alt="eda_Booking_Fraud_07_top_features_by_class" src="https://github.com/user-attachments/assets/3ddcdfee-6392-4825-868e-3480ee4518bc" />

#### Redemption fraud

<img width="698" height="516" alt="eda_Redemption_Fraud_02_target_distribution" src="https://github.com/user-attachments/assets/e422a4dc-bd70-41ce-8dc5-30f6e6771106" />

<img width="2066" height="1841" alt="eda_Redemption_Fraud_04_categories_vs_target" src="https://github.com/user-attachments/assets/c0277497-f497-4587-aaa6-a9cff494d433" />

<img width="1018" height="818" alt="eda_Redemption_Fraud_05_correlation_with_target" src="https://github.com/user-attachments/assets/1d86cc7a-9e33-4208-b118-949045dfbe38" />
</p>

#### Customer churn

<img width="1149" height="922" alt="eda_Customer_Churn_01_missing_values" src="https://github.com/user-attachments/assets/799cf855-6e6c-43f7-8fae-ea90c7698d2e" />
</p>

<img width="698" height="516" alt="eda_Customer_Churn_02_target_distribution" src="https://github.com/user-attachments/assets/135bc114-b5db-47fd-9845-f6ea84e64017" />

<img width="2063" height="1535" alt="eda_Customer_Churn_03_numeric_distributions" src="https://github.com/user-attachments/assets/8f90b6ea-2d9f-44c6-8fb2-81b7ba0aab50" />

<img width="2065" height="1841" alt="eda_Customer_Churn_04_categories_vs_target" src="https://github.com/user-attachments/assets/e28cb868-2b5a-4c09-b849-4db658d8817e" />

<img width="1018" height="818" alt="eda_Customer_Churn_05_correlation_with_target" src="https://github.com/user-attachments/assets/5a3bfcf0-d50f-4fc1-a46a-6488a7240080" />
</p>

<img width="1811" height="898" alt="eda_Customer_Churn_07_top_features_by_class" src="https://github.com/user-attachments/assets/5d49b7cf-fb80-49fe-815f-058a6b68be93" />

#### Feedback (satisfaction)

<img width="698" height="516" alt="eda_Feedback_02_target_distribution" src="https://github.com/user-attachments/assets/35b46636-ad05-4e17-8844-a0ae629ca5ad" />

<img width="2059" height="1841" alt="eda_Feedback_04_categories_vs_target" src="https://github.com/user-attachments/assets/232ddf11-ade8-46ac-a6cc-d76397ca5f13" />

<img width="1016" height="818" alt="eda_Feedback_05_correlation_with_target" src="https://github.com/user-attachments/assets/53a38fcf-f256-45e1-a845-1d1f0b805dbc" />
</p>

#### Flight safety and margin

<img width="2129" height="516" alt="eda_Flight_Safety_incident_flag_02_target_distribution" src="https://github.com/user-attachments/assets/5567f7ba-44cc-43f6-9040-aa362789685a" />
</p>

<img width="1017" height="818" alt="eda_Flight_Safety_incident_flag_05_correlation_with_target" src="https://github.com/user-attachments/assets/6a41a756-daf2-463e-9d8d-d394a2d4479f" />
</p>

<img width="1802" height="898" alt="eda_Flight_Safety_incident_flag_07_top_features_by_class" src="https://github.com/user-attachments/assets/1500b8d5-ec28-4661-84ef-36f3f72e9838" />
</p>

<img width="2129" height="516" alt="eda_Flight_Safety_net_profit_margin_02_target_distribution" src="https://github.com/user-attachments/assets/b686878a-49b5-4901-9948-d7cf72599d05" />
</p>

<img width="1017" height="818" alt="eda_Flight_Safety_net_profit_margin_05_correlation_with_target" src="https://github.com/user-attachments/assets/3dd531d7-9df0-4fe1-ac45-af7ee77b6be3" />
</p>

#### Channel demand

<img width="1415" height="516" alt="eda_Channel_Demand_revenue_usd_02_target_distribution" src="https://github.com/user-attachments/assets/ff19d2ec-8693-4e77-bac2-bac7e07e3104" />
</p>

<img width="1018" height="818" alt="eda_Channel_Demand_revenue_usd_05_correlation_with_target" src="https://github.com/user-attachments/assets/4ba5dc49-82bc-4813-89a7-30514a3f638a" />
</p>

<img width="1543" height="1025" alt="eda_Channel_Demand_revenue_usd_08_monthly_trend" src="https://github.com/user-attachments/assets/e32c70df-d60b-4760-9f70-b7179eff1dd8" />

#### Route profile

<img width="1415" height="516" alt="eda_Route_Profile_avg_net_profit_margin_02_target_distribution" src="https://github.com/user-attachments/assets/4e41a417-3d0b-45a5-bbaa-263077940c33" />
</p>

<img width="1016" height="818" alt="eda_Route_Profile_avg_net_profit_margin_05_correlation_with_target" src="https://github.com/user-attachments/assets/cb342ac7-ae9c-469a-b3fe-c35dfcc623fc" />
</p>

### Code: exploratory data analysis (Python)

```python
import os, sys, re, datetime, decimal, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
SERVER   = r"localhost\SQLEXPRESS"
DATABASE = "Aurelia_Airways"
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
OUT_DIR  = os.path.join(_BASE, "aurelia_eda")
WRITE_BI_TABLES = True
SHOW_INLINE     = True
PLOT_SAMPLE     = 150000
DATASETS = [
 dict(name="Booking_Fraud",    table="Booking_Fraud_Features",    where="is_labelled = 1",
  targets={"is_fraud": "clf"}, objective="3 Booking and account fraud"),
 dict(name="Redemption_Fraud", table="Redemption_Fraud_Features", where="is_labelled = 1",
  targets={"is_fraud": "clf"}, objective="3 Booking and account fraud"),
 dict(name="Flight_Safety",    table="Flight_Features",           where="use_for_model = 1",
  targets={"is_delayed_15": "clf", "incident_flag": "clf", "net_profit_margin": "reg"},
  objective="2 Operational safety and profit margin"),
 dict(name="Customer_Churn",   table="Customer_Features",         where=None,
  targets={"churned": "clf"}, objective="4 Churn and satisfaction"),
 dict(name="Channel_Demand",   table="Channel_Month",             where=None,
  targets={"tickets": "reg", "revenue_usd": "reg"}, objective="1 Sales and channel demand"),
 dict(name="Route_Profile",    table="Route_Profile",             where=None,
  targets={"avg_net_profit_margin": "reg", "incident_rate": "reg"}, objective="5 Route expansion"),
 dict(name="Route_Candidates", table="Route_Candidates",          where=None,
  targets={}, objective="5 Route expansion"),
 dict(name="Feedback",         table="Feedback_Features",         where=None,
  targets={"overall_satisfaction": "reg"}, objective="4 Churn and satisfaction"),
]
def connect():
 import pyodbc
 drivers = [d for d in pyodbc.drivers() if "SQL Server" in d]
 if not drivers:
  sys.exit("No SQL Server ODBC driver found. Install 'ODBC Driver 17/18 for SQL Server'.")
 pref = [d for d in drivers if "ODBC Driver 18" in d] + [d for d in drivers if "ODBC Driver 17" in d] + drivers
 drv = pref[0]
 extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
 cs = f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}"
 return pyodbc.connect(cs)
def load_table(conn, table, where):
 sql = f"SELECT * FROM feat.[{table}]" + (f" WHERE {where}" if where else "")
 return pd.read_sql(sql, conn)
def table_exists(conn, table):
 cur = conn.cursor()
 cur.execute("SELECT 1 FROM sys.tables t JOIN sys.schemas s ON s.schema_id=t.schema_id WHERE s.name='feat' AND t.name=?", table)
 return cur.fetchone() is not None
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
   elif isinstance(v, (bool, np.bool_)):
    df[c] = df[c].astype("float")
  elif df[c].dtype == bool:
   df[c] = df[c].astype(int)
 return df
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
def profile_columns(df, roles):
 rows = []
 for c in df.columns:
  s = df[c]
  r = dict(column=c, role=roles[c], dtype=str(s.dtype), n_rows=len(s),
    n_missing=int(s.isna().sum()), pct_missing=round(100 * s.isna().mean(), 2),
    n_unique=int(s.nunique(dropna=True)))
  if pd.api.types.is_numeric_dtype(s) and s.notna().any():
   q1, q3 = s.quantile(.25), s.quantile(.75)
   iqr = q3 - q1
   out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() * 100 if iqr > 0 else 0.0
   r.update(mean=s.mean(), std=s.std(), min=s.min(), p25=q1, median=s.median(), p75=q3,
     p99=s.quantile(.99), max=s.max(), skew=s.skew(), pct_outliers_iqr=round(out, 2))
  elif s.notna().any():
   r["top_value"] = str(s.mode().iloc[0])
   r["top_value_pct"] = round(100 * (s == s.mode().iloc[0]).mean(), 2)
  rows.append(r)
 out = pd.DataFrame(rows)
 for c in ("skew", "pct_outliers_iqr"):
  if c not in out.columns:
   out[c] = np.nan
 return out
def _in_notebook():
 try:
  return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
 except NameError:
  return False
IN_NOTEBOOK = _in_notebook()
def save_fig(fig, path):
 fig.tight_layout()
 fig.savefig(path, dpi=130, bbox_inches="tight")
 plt.close(fig)
 if SHOW_INLINE and IN_NOTEBOOK:
  from IPython.display import display, Image
  print(os.path.relpath(path, OUT_DIR))
  display(Image(filename=path))
def safe(fn, label):
 try:
  fn()
 except Exception as e:
  print(f"      (skipped {label}: {str(e)[:90]})")
def target_relations(df, roles, target, kind, ds_name):
 """Rank every feature against one target."""
 rows = []
 y = df[target]
 for c in df.columns:
  r = roles[c]
  if r in ("id", "date", "text_high_card", "target"):
   continue
  s = df[c]
  if r in ("numeric", "flag", "category_num") and pd.api.types.is_numeric_dtype(s):
   ok = s.notna() & y.notna()
   if ok.sum() > 30 and s[ok].nunique() > 1 and y[ok].nunique() > 1:
    rows.append(dict(dataset=ds_name, target=target, feature=c, kind="numeric",
        strength=float(np.corrcoef(s[ok], y[ok])[0, 1]),
        detail="Pearson correlation"))
  if r in ("category", "flag", "category_num"):
   g = df[[c, target]].dropna().groupby(c)[target].agg(["mean", "count"])
   g = g[g["count"] >= 30]
   if len(g) >= 2:
    spread = float(g["mean"].max() - g["mean"].min())
    hi, lo = g["mean"].idxmax(), g["mean"].idxmin()
    rows.append(dict(dataset=ds_name, target=target, feature=c, kind="category_spread",
        strength=spread,
        detail=f"target mean: highest {hi} ({g['mean'].max():.3f}), lowest {lo} ({g['mean'].min():.3f})"))
 return pd.DataFrame(rows)
def plots_for_dataset(df, roles, prof, ds, outdir, main_target, kind, rel):
 name = ds["name"]
 plot_df = df.sample(PLOT_SAMPLE, random_state=42) if len(df) > PLOT_SAMPLE else df
 num_cols = [c for c, r in roles.items() if r == "numeric"]
 cat_cols = [c for c, r in roles.items() if r in ("category", "flag", "category_num")]
 def p_missing():
  m = prof[prof.pct_missing > 0].sort_values("pct_missing", ascending=False).head(25)
  if m.empty:
   return
  fig, ax = plt.subplots(figsize=(9, max(3, .3 * len(m))))
  ax.barh(m["column"][::-1], m["pct_missing"][::-1], color="#c0504d")
  ax.set_xlabel("% missing"); ax.set_title(f"{name}: columns with missing values")
  save_fig(fig, os.path.join(outdir, "01_missing_values.png"))
 safe(p_missing, "missing chart")
 def p_target():
  ts = ds["targets"]
  if not ts:
   return
  fig, axes = plt.subplots(1, len(ts), figsize=(5.5 * len(ts), 4), squeeze=False)
  for ax, (t, k) in zip(axes[0], ts.items()):
   if t not in df.columns:
    ax.axis("off"); continue
   s = df[t].dropna()
   if k == "clf":
    vc = s.value_counts().sort_index()
    bars = ax.bar(vc.index.astype(str), vc.values, color=["#4f81bd", "#c0504d"][:len(vc)])
    for b, v in zip(bars, vc.values):
     ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{100 * v / len(s):.1f}%", ha="center", va="bottom")
   else:
    ax.hist(s, bins=40, color="#4f81bd")
    ax.axvline(s.median(), color="k", ls="--", lw=1); ax.text(s.median(), ax.get_ylim()[1] * .9, " median", fontsize=8)
   ax.set_title(t)
  fig.suptitle(f"{name}: target distribution")
  save_fig(fig, os.path.join(outdir, "02_target_distribution.png"))
 safe(p_target, "target chart")
 def p_hist():
  cols = num_cols
  if not rel.empty:
   order = rel[(rel.kind == "numeric") & (rel.target == main_target)].assign(a=lambda d: d.strength.abs()).sort_values("a", ascending=False).feature.tolist()
   cols = [c for c in order if c in num_cols] + [c for c in num_cols if c not in order]
  cols = cols[:16]
  if not cols:
   return
  nr = int(np.ceil(len(cols) / 4))
  fig, axes = plt.subplots(nr, 4, figsize=(16, 3 * nr), squeeze=False)
  for ax in axes.ravel():
   ax.axis("off")
  for ax, c in zip(axes.ravel(), cols):
   ax.axis("on")
   s = plot_df[c].dropna()
   lo, hi = s.quantile(.005), s.quantile(.995)
   ax.hist(s[(s >= lo) & (s <= hi)], bins=35, color="#4f81bd")
   ax.set_title(f"{c}\nskew {prof.loc[prof['column'] == c, 'skew'].iloc[0]:.1f}", fontsize=9)
  fig.suptitle(f"{name}: numeric distributions (0.5%-99.5% range shown)")
  save_fig(fig, os.path.join(outdir, "03_numeric_distributions.png"))
 safe(p_hist, "histograms")
 def p_cat():
  cols = [c for c in cat_cols if df[c].nunique() >= 2]
  if main_target and not rel.empty:
   order = rel[(rel.kind == "category_spread") & (rel.target == main_target)].sort_values("strength", ascending=False).feature.tolist()
   cols = [c for c in order if c in cols] + [c for c in cols if c not in order]
  cols = cols[:12]
  if not cols:
   return
  nr = int(np.ceil(len(cols) / 3))
  fig, axes = plt.subplots(nr, 3, figsize=(16, 3.6 * nr), squeeze=False)
  for ax in axes.ravel():
   ax.axis("off")
  for ax, c in zip(axes.ravel(), cols):
   ax.axis("on")
   if main_target:
    g = plot_df[[c, main_target]].dropna().groupby(c)[main_target].agg(["mean", "count"])
    g = g[g["count"] >= 20].sort_values("count", ascending=False).head(8).sort_values("mean")
    ax.barh(g.index.astype(str), g["mean"], color="#4f81bd")
    ax.axvline(plot_df[main_target].mean(), color="k", ls="--", lw=1)
    ax.set_title(f"{c}: mean {main_target}", fontsize=9)
   else:
    vc = plot_df[c].value_counts().head(8)[::-1]
    ax.barh(vc.index.astype(str), vc.values, color="#4f81bd"); ax.set_title(c, fontsize=9)
   ax.tick_params(labelsize=8)
  fig.suptitle(f"{name}: categories vs {main_target or 'counts'} (dashed = overall mean)")
  save_fig(fig, os.path.join(outdir, "04_categories_vs_target.png"))
 safe(p_cat, "category chart")
 if main_target and not rel.empty:
  nr_ = rel[(rel.kind == "numeric") & (rel.target == main_target)].assign(a=lambda d: d.strength.abs()).sort_values("a", ascending=False)
  def p_corr():
   top = nr_.head(20)
   if top.empty:
    return
   fig, ax = plt.subplots(figsize=(8, max(3, .32 * len(top))))
   ax.barh(top.feature[::-1], top.strength[::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in top.strength[::-1]])
   ax.axvline(0, color="k", lw=.8); ax.set_xlabel("correlation")
   ax.set_title(f"{name}: strongest numeric links to {main_target}")
   save_fig(fig, os.path.join(outdir, "05_correlation_with_target.png"))
  safe(p_corr, "target correlation")
  def p_heat():
   cols = nr_.head(18).feature.tolist() + [main_target]
   cm = plot_df[cols].corr()
   fig, ax = plt.subplots(figsize=(10, 8.5))
   im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
   ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=8)
   ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8)
   fig.colorbar(im, ax=ax, shrink=.8); ax.set_title(f"{name}: correlation heatmap")
   save_fig(fig, os.path.join(outdir, "06_correlation_heatmap.png"))
  safe(p_heat, "heatmap")
  if kind == "clf":
   def p_box():
    cols = nr_.head(6).feature.tolist()
    if not cols:
     return
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), squeeze=False)
    for ax in axes.ravel():
     ax.axis("off")
    for ax, c in zip(axes.ravel(), cols):
     ax.axis("on")
     d = plot_df[[c, main_target]].dropna()
     groups = [d.loc[d[main_target] == v, c] for v in sorted(d[main_target].unique())]
     ax.boxplot(groups, showfliers=False)
     ax.set_xticklabels([str(v) for v in sorted(d[main_target].unique())])
     ax.set_title(c, fontsize=9)
    fig.suptitle(f"{name}: top features by {main_target} class")
    save_fig(fig, os.path.join(outdir, "07_top_features_by_class.png"))
   safe(p_box, "boxplots")
 def p_time():
  dcols = [c for c, r in roles.items() if r == "date"]
  if not dcols:
   return
  d = dcols[0]
  t = df[[d] + [x for x in ds["targets"] if x in df.columns]].dropna(subset=[d])
  t["_m"] = t[d].dt.to_period("M").dt.to_timestamp()
  ch = next((c for c in df.columns if c.lower() == "channel" or c.lower().startswith("channel")), None)
  if name == "Channel_Demand" and ch:
   fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
   for ax, tg in zip(axes, ["tickets", "revenue_usd"]):
    pv = df.assign(_m=df[d].dt.to_period("M").dt.to_timestamp()).pivot_table(index="_m", columns=ch, values=tg, aggfunc="sum")
    pv.plot(ax=ax); ax.set_ylabel(tg); ax.legend(fontsize=7, ncol=3)
   fig.suptitle("Channel demand by month")
  else:
   tg = [x for x in ds["targets"] if x in df.columns]
   if not tg:
    cnt = t.groupby("_m").size()
    fig, ax = plt.subplots(figsize=(11, 4)); cnt.plot(ax=ax); ax.set_ylabel("rows"); ax.set_title(f"{name}: rows per month")
   else:
    fig, ax = plt.subplots(figsize=(11, 4))
    t.groupby("_m")[tg[0]].mean().plot(ax=ax, marker="o"); ax.set_ylabel(f"mean {tg[0]}")
    ax2 = ax.twinx(); t.groupby("_m").size().plot(ax=ax2, color="grey", alpha=.4, kind="bar" if False else "line"); ax2.set_ylabel("rows")
    ax.set_title(f"{name}: {tg[0]} by month ({d})")
  save_fig(fig, os.path.join(outdir, "08_monthly_trend.png"))
 safe(p_time, "time chart")
def analyse(conn, ds, store):
 name = ds["name"]
 print(f"\n=== {name}  (feat.{ds['table']}) ===")
 if not table_exists(conn, ds["table"]):
  print("   table not found, skipped"); return
 df = fix_types(load_table(conn, ds["table"], ds["where"]))
 if df.empty:
  print("   no rows, skipped"); return
 outdir = os.path.join(OUT_DIR, name); os.makedirs(outdir, exist_ok=True)
 targets = {t: k for t, k in ds["targets"].items() if t in df.columns}
 missing_t = [t for t in ds["targets"] if t not in df.columns]
 ds = dict(ds, targets=targets)
 roles = classify_columns(df, targets)
 prof = profile_columns(df, roles)
 prof.insert(0, "dataset", name)
 print(f"   {len(df):,} rows x {df.shape[1]} columns; targets found: {list(targets) or 'none'}" + (f"; not found: {missing_t}" if missing_t else ""))
 rel_all = pd.DataFrame()
 for t, k in targets.items():
  r = target_relations(df, roles, t, k, name)
  rel_all = pd.concat([rel_all, r], ignore_index=True)
 if not rel_all.empty:
  rel_all = rel_all[~rel_all.feature.isin(targets.keys())]
 main_target = next(iter(targets), None)
 kind = targets.get(main_target)
 for t, k in targets.items():
  sub = outdir if len(targets) == 1 else os.path.join(outdir, t)
  os.makedirs(sub, exist_ok=True)
  plots_for_dataset(df, roles, prof, ds, sub, t, k, rel_all[rel_all.target == t] if not rel_all.empty else rel_all)
 if not targets:
  plots_for_dataset(df, roles, prof, ds, outdir, None, None, pd.DataFrame())
 f = []
 ov = dict(dataset=name, objective=ds["objective"], source_table=f"feat.{ds['table']}", row_filter=ds["where"] or "none",
   rows=len(df), columns=df.shape[1], numeric_cols=int((prof.role == "numeric").sum()),
   category_cols=int(prof.role.isin(["category", "flag", "category_num"]).sum()),
   cols_with_missing=int((prof.pct_missing > 0).sum()),
   duplicate_rows=int(df.drop(columns=[c for c, r in roles.items() if r == "id"], errors="ignore").duplicated().sum()))
 for t, k in targets.items():
  s = df[t].dropna()
  if k == "clf":
   f.append(f"- Target `{t}`: {100 * s.mean():.2f}% positive ({int(s.sum()):,} of {len(s):,} rows)" +
     (" - imbalanced, so use stratified splits and judge by recall/precision/PR-AUC, not accuracy." if s.mean() < .2 or s.mean() > .8 else "."))
   ov[f"{t}_rate"] = round(float(s.mean()), 4)
  else:
   f.append(f"- Target `{t}`: mean {s.mean():,.3f}, median {s.median():,.3f}, std {s.std():,.3f}, skew {s.skew():.2f}" +
     (" - skewed, consider a log transform or a robust loss." if abs(s.skew()) > 1 else "."))
  r = rel_all[(rel_all.target == t) & (rel_all.kind == "numeric")].assign(a=lambda d: d.strength.abs()).sort_values("a", ascending=False)
  if not r.empty:
   f.append(f"  - Strongest numeric links to `{t}`: " + ", ".join(f"{x.feature} ({x.strength:+.2f})" for x in r.head(5).itertuples()))
   leak = r[r.a > .9]
   if not leak.empty:
    f.append(f"  - LEAKAGE CHECK: {', '.join(leak.feature)} correlate above 0.90 with `{t}`; confirm they are known before the event, or drop them.")
  c = rel_all[(rel_all.target == t) & (rel_all.kind == "category_spread")].sort_values("strength", ascending=False).head(3)
  for x in c.itertuples():
   f.append(f"  - `{x.feature}` changes `{t}` by {x.strength:.3f} between groups ({x.detail})")
 miss = prof[prof.pct_missing > 30]
 if not miss.empty:
  f.append("- More than 30% missing (decide in step 7-10: impute, flag or drop): " + ", ".join(f"{r.column} ({r.pct_missing:.0f}%)" for r in miss.itertuples()))
 skewed = prof[(prof.role == "numeric") & (prof["skew"].abs() > 2)]
 if not skewed.empty:
  f.append(f"- {len(skewed)} heavily skewed numeric columns (|skew| > 2), candidates for log or power transform: " + ", ".join(skewed.sort_values("skew", key=abs, ascending=False).column.head(8)))
 outl = prof[(prof.role == "numeric") & (prof["pct_outliers_iqr"] > 10)]
 if not outl.empty:
  f.append("- Over 10% IQR outliers (check they are real, not errors): " + ", ".join(outl.column.head(8)))
 const = prof[(prof.n_unique <= 1)]
 if not const.empty:
  f.append("- Constant columns (no information, drop): " + ", ".join(const.column))
 num = [c for c, r in roles.items() if r == "numeric"]
 if len(num) > 1:
  cm = df[num].sample(min(len(df), 50000), random_state=1).corr().abs()
  pairs = [(a, b, cm.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if cm.loc[a, b] > .9]
  if pairs:
   f.append(f"- {len(pairs)} feature pairs correlated above 0.90 (multicollinearity; matters for linear models): " +
     ", ".join(f"{a}~{b}" for a, b, _ in sorted(pairs, key=lambda x: -x[2])[:6]))
 if ov["duplicate_rows"]:
  f.append(f"- {ov['duplicate_rows']:,} fully duplicated rows (ignoring id columns).")
 store["overview"].append(ov)
 store["profile"].append(prof)
 if not rel_all.empty:
  store["rel"].append(rel_all)
 store["findings"].append((name, ds, ov, f))
 print(f"   charts + {len(f)} findings saved to {outdir}")
def write_table(conn, df, table):
 df = df.copy()
 cur = conn.cursor()
 cur.execute(f"IF OBJECT_ID('dbo.{table}') IS NOT NULL DROP TABLE dbo.{table}")
 cols = []
 for c in df.columns:
  t = "FLOAT" if pd.api.types.is_float_dtype(df[c]) else ("BIGINT" if pd.api.types.is_integer_dtype(df[c]) else "NVARCHAR(500)")
  cols.append(f"[{c}] {t} NULL")
 cur.execute(f"CREATE TABLE dbo.{table} ({', '.join(cols)})")
 data = []
 for row in df.itertuples(index=False):
  data.append([None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else (str(v)[:500] if isinstance(v, str) else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else str(v)[:500]))) for v in row])
 cur.fast_executemany = True
 cur.executemany(f"INSERT INTO dbo.{table} VALUES ({','.join('?' * len(df.columns))})", data)
 conn.commit()
 print(f"   wrote dbo.{table} ({len(df):,} rows)")
def main():
 os.makedirs(OUT_DIR, exist_ok=True)
 conn = connect()
 print(f"Connected to {DATABASE} on {SERVER}. Output folder: {OUT_DIR}")
 store = dict(overview=[], profile=[], rel=[], findings=[])
 for ds in DATASETS:
  try:
   analyse(conn, ds, store)
  except Exception as e:
   print(f"   !! {ds['name']} failed: {e}")
 if not store["overview"]:
  sys.exit("No datasets analysed. Run 03_feature_engineering.sql first.")
 overview = pd.DataFrame(store["overview"])
 profile = pd.concat(store["profile"], ignore_index=True)
 rel = pd.concat(store["rel"], ignore_index=True) if store["rel"] else pd.DataFrame(columns=["dataset", "target", "feature", "kind", "strength", "detail"])
 overview.to_csv(os.path.join(OUT_DIR, "eda_dataset_overview.csv"), index=False)
 profile.to_csv(os.path.join(OUT_DIR, "eda_profile_all.csv"), index=False)
 rel.sort_values(["dataset", "target", "strength"], ascending=[True, True, False]).to_csv(os.path.join(OUT_DIR, "eda_target_corr_all.csv"), index=False)
 L = ["# Aurelia Global Airways: EDA findings", "", f"Generated {datetime.date.today()} from `feat.*` tables in `{DATABASE}`.", "",
  "| Dataset | Objective | Rows | Columns |", "|---|---|---:|---:|"]
 for name, ds, ov, f in store["findings"]:
  L.append(f"| [{name}](#{name.lower().replace('_', '-')}) | {ds['objective']} | {ov['rows']:,} | {ov['columns']} |")
 for name, ds, ov, f in store["findings"]:
  L += ["", f"## {name}", f"Source `feat.{ds['table']}`" + (f", filter `{ds['where']}`" if ds["where"] else ""), ""] + f
 L += ["", "## What happens next", "- Step 6 builds the analytical base table, then steps 7-10 handle encoding, the split and scaling.",
  "- Impute missing values only after the split, using training rows only."]
 with open(os.path.join(OUT_DIR, "EDA_findings.md"), "w", encoding="utf-8") as fh:
  fh.write("\n".join(L))
 if WRITE_BI_TABLES:
  try:
   write_table(conn, overview, "bi_eda_overview")
   write_table(conn, profile, "bi_eda_profile")
   write_table(conn, rel, "bi_eda_target_corr")
  except Exception as e:
   print(f"   (could not write bi_eda_* tables: {e})")
 conn.close()
 print("\nDone. Open aurelia_eda/EDA_findings.md first, then the charts in each dataset folder.")
if __name__ == "__main__":
 main()
```

---

## 9. Analytical Base Table (SQL build + Python load)

**SQL build:** `sql/06_analytical_base_table.sql` creates the eight modelling tables in schema `abt` from the feature tables (section 2). Rows are kept only when usable: labelled bookings, completed flights, served routes. Everything else stays NULL for Python to fill on the training data. The script also creates:
- `abt.ABT_Summary`: rows, duplicate keys, train and test sizes
- `abt.Column_Dictionary`: every column with its role, type, null % and distinct count
- `abt.Target_Summary`: target balance

It also adds a **time split hint** (oldest 80% train, newest 20% test; for demand the fixed cut is October 2024).

**Leakage rules applied**

| Objective | Left out of the features |
|---|---|
| Demand | The other target, IDs |
| Flights | Actual delay, revenue, cost, load factor, status columns |
| Fraud | `confirmed_fraud`, chargeback status, rule engine columns (baseline only) |
| Churn | IDs, dates, post-cutoff bookings |
| Satisfaction | IDs, dates |
| Routes | Profit and incident outcome columns |

**Python load:** `python/06b_load_abt_python.py` reads every ABT from SQL Server, fixes data types (SQL decimals to floats, dates to dates), runs sanity checks, and keeps local copies so later steps do not need the database.

### Code: analytical base tables, SQL build (T-SQL)

```sql
USE Aurelia_Airways;
SET NOCOUNT ON;
IF SCHEMA_ID('abt') IS NULL EXEC('CREATE SCHEMA abt');
DROP TABLE IF EXISTS #a_cfg, #a_dict, #a_tgt, #a_sum, #a_log;
DROP TABLE IF EXISTS abt.ABT_Summary, abt.Column_Dictionary, abt.Target_Summary;
CREATE TABLE #a_cfg(cfg_id INT IDENTITY(1,1), abt SYSNAME, objective NVARCHAR(100), task NVARCHAR(60), src SYSNAME, where_sql NVARCHAR(400),
          id_cols NVARCHAR(400), target_cols NVARCHAR(400), exclude_cols NVARCHAR(MAX), leak_cols NVARCHAR(400), weight_cols NVARCHAR(200),
          key_cols NVARCHAR(200) NULL, time_col NVARCHAR(128) NULL, fixed_cut DATE NULL);
CREATE TABLE #a_dict(abt SYSNAME, column_name SYSNAME, role VARCHAR(20), feature_kind VARCHAR(12), data_type SYSNAME, n_rows BIGINT, n_null BIGINT, n_distinct BIGINT);
CREATE TABLE #a_tgt(abt SYSNAME, target SYSNAME, non_null BIGINT, mean_value FLOAT, min_value FLOAT, max_value FLOAT);
CREATE TABLE #a_sum(abt SYSNAME, row_count BIGINT, duplicate_keys BIGINT, train_rows BIGINT, test_rows BIGINT, split_cutoff DATE, status NVARCHAR(300));
CREATE TABLE #a_log(abt SYSNAME, message NVARCHAR(400));

INSERT #a_cfg (abt, objective, task, src, where_sql, id_cols, target_cols, exclude_cols, leak_cols, weight_cols, key_cols, time_col, fixed_cut) VALUES
('Channel_Demand',  '1 Sales and channel demand', 'Regression (time series)', 'Channel_Month', NULL,
 NULL, 'tickets,revenue_usd', NULL, NULL, NULL, 'channel,month_start', 'month_start', '2024-09-01'),
('Flight_Safety',   '2 Operational safety and profit margin', 'Classification x2 + regression', 'Flight_Features', 'use_for_model = 1',
 'flight_id,route_id,aircraft_id', 'is_delayed_15,incident_flag,net_profit_margin',
 'status,seats_offered,passengers_boarded,load_factor,revenue_usd,total_cost_usd,net_profit_usd,is_loss_making,delay_cost_share,cost_per_passenger_usd,dep_delay_min,arr_delay_min,delay_cause,is_delayed_60,incident_type,incident_severity,is_disrupted,use_for_model',
 NULL, NULL, 'flight_id', 'scheduled_departure', NULL),
('Booking_Fraud',   '3 Booking and account fraud', 'Classification', 'Booking_Fraud_Features', 'is_labelled = 1',
 'booking_id,customer_id,flight_id', 'is_fraud', 'is_labelled', NULL, NULL, 'booking_id', 'booking_ts', NULL),
('Redemption_Fraud','3 Booking and account fraud', 'Classification', 'Redemption_Fraud_Features', 'is_labelled = 1',
 'redemption_id,customer_id', 'is_fraud', 'is_labelled', NULL, NULL, 'redemption_id', 'redemption_ts', NULL),
('Customer_Churn',  '4 Churn and satisfaction (also customer segmentation)', 'Classification', 'Customer_Features', NULL,
 'customer_id', 'churned', NULL, NULL, NULL, 'customer_id', NULL, NULL),
('Customer_Satisfaction', '4 Churn and satisfaction', 'Regression', 'Feedback_Features', NULL,
 'feedback_id,booking_id,customer_id,flight_id', 'overall_satisfaction', NULL, 'nps_score', NULL, 'feedback_id', NULL, NULL),
('Route_Training',  '5 Customer and route expansion', 'Regression', 'Route_Profile', 'n_flights > 0',
 'route_id,origin,destination', 'avg_net_profit_margin,incident_rate',
 'route_type,base_fare_usd,competitor_count,median_net_profit_margin,delay15_rate,avg_load_factor,avg_arr_delay_min,avg_net_profit_usd',
 NULL, 'n_flights', 'route_id', NULL, NULL),
('Route_Candidates','5 Customer and route expansion', 'Scoring only (no target)', 'Route_Candidates', NULL,
 'origin,destination,dest_city,dest_country', NULL, 'route_id,route_type,base_fare_usd,competitor_count', NULL, NULL, 'origin,destination', NULL, NULL);

DECLARE @i INT = 0, @abt SYSNAME, @src SYSNAME, @w NVARCHAR(400), @ids NVARCHAR(400), @tg NVARCHAR(400), @ex NVARCHAR(MAX), @lk NVARCHAR(400),
    @wt NVARCHAR(200), @keys NVARCHAR(200), @tcol SYSNAME, @fcut DATE, @cut DATE, @cols NVARCHAR(MAX), @extra NVARCHAR(MAX), @sql NVARCHAR(MAX),
    @n BIGINT, @dups BIGINT, @tr BIGINT, @te BIGINT, @col SYSNAME, @dt SYSNAME, @role VARCHAR(20), @kind VARCHAR(12), @t SYSNAME;
WHILE 1 = 1
BEGIN
  SELECT TOP (1) @i = cfg_id, @abt = abt, @src = src, @w = ISNULL(where_sql, '1 = 1'), @ids = ISNULL(id_cols, ''), @tg = ISNULL(target_cols, ''),
     @ex = ISNULL(exclude_cols, ''), @lk = ISNULL(leak_cols, ''), @wt = ISNULL(weight_cols, ''), @keys = key_cols, @tcol = time_col, @fcut = fixed_cut
  FROM #a_cfg WHERE cfg_id > @i ORDER BY cfg_id;
  IF @@ROWCOUNT = 0 BREAK;
  IF OBJECT_ID('feat.' + @src) IS NULL
  BEGIN INSERT #a_sum(abt, status) VALUES (@abt, 'SKIPPED: feat.' + @src + ' not found (run step 3)'); CONTINUE; END
  BEGIN TRY
    SET @cut = NULL; SET @extra = N'';
    SET @cols = N'';
    SELECT @cols = @cols + CASE WHEN @cols = N'' THEN N'' ELSE N',' END + QUOTENAME(c.name)
    FROM sys.columns c
    WHERE c.object_id = OBJECT_ID('feat.' + @src)
     AND CHARINDEX(',' + c.name + ',', ',' + REPLACE(@ex, ' ', '') + ',') = 0
    ORDER BY c.column_id;
    IF @cols = N'' THROW 50002, 'No columns found in the source table.', 1;
    IF @tcol IS NOT NULL
    BEGIN
      IF @fcut IS NOT NULL SET @cut = @fcut;
      ELSE
      BEGIN
        SET @sql = N'SELECT @c = MAX(t) FROM (SELECT t = CAST(' + QUOTENAME(@tcol) + N' AS DATE), nt = NTILE(100) OVER (ORDER BY ' + QUOTENAME(@tcol)
            + N') FROM feat.' + QUOTENAME(@src) + N' WHERE ' + @w + N' AND ' + QUOTENAME(@tcol) + N' IS NOT NULL) x WHERE nt <= 80';
        EXEC sp_executesql @sql, N'@c DATE OUTPUT', @c = @cut OUTPUT;
      END
      IF @cut IS NULL SET @cut = '2099-12-31';
      SET @extra = N', time_split_hint = CAST(CASE WHEN ' + QUOTENAME(@tcol) + N' IS NULL OR CAST(' + QUOTENAME(@tcol) + N' AS DATE) <= '''
           + CONVERT(CHAR(10), @cut, 23) + N''' THEN ''train'' ELSE ''test'' END AS VARCHAR(5))';
    END
    SET @sql = N'DROP TABLE IF EXISTS abt.' + QUOTENAME(@abt) + N'; SELECT ' + @cols + @extra + N' INTO abt.' + QUOTENAME(@abt)
        + N' FROM feat.' + QUOTENAME(@src) + N' WHERE ' + @w;
    EXEC (@sql);
    DECLARE cc CURSOR LOCAL FAST_FORWARD FOR
      SELECT c.name, ty.name FROM sys.columns c JOIN sys.types ty ON ty.user_type_id = c.user_type_id
      WHERE c.object_id = OBJECT_ID('abt.' + @abt) ORDER BY c.column_id;
    OPEN cc; FETCH NEXT FROM cc INTO @col, @dt;
    WHILE @@FETCH_STATUS = 0
    BEGIN
      SET @role = CASE
        WHEN @col = 'time_split_hint' THEN 'split_hint'
        WHEN CHARINDEX(',' + @col + ',', ',' + REPLACE(@tg, ' ', '') + ',') > 0 THEN 'target'
        WHEN CHARINDEX(',' + @col + ',', ',' + REPLACE(@ids, ' ', '') + ',') > 0 THEN 'id'
        WHEN CHARINDEX(',' + @col + ',', ',' + REPLACE(@wt, ' ', '') + ',') > 0 THEN 'weight'
        WHEN CHARINDEX(',' + @col + ',', ',' + REPLACE(@lk, ' ', '') + ',') > 0 THEN 'leakage_risk'
        WHEN @col LIKE 'baseline[_]%' THEN 'baseline_only'
        WHEN @dt IN ('date', 'datetime', 'datetime2', 'smalldatetime', 'datetimeoffset') THEN 'date'
        ELSE 'feature' END;
      SET @kind = CASE WHEN @dt IN ('char', 'varchar', 'nchar', 'nvarchar') THEN 'categorical' ELSE 'numeric' END;
      SET @sql = N'INSERT #a_dict SELECT ''' + @abt + N''', ''' + @col + N''', ''' + @role + N''', ''' + @kind + N''', ''' + @dt
          + N''', COUNT_BIG(*), SUM(CASE WHEN ' + QUOTENAME(@col) + N' IS NULL THEN 1 ELSE 0 END), COUNT(DISTINCT ' + QUOTENAME(@col)
          + N') FROM abt.' + QUOTENAME(@abt);
      EXEC (@sql);
      FETCH NEXT FROM cc INTO @col, @dt;
    END
    CLOSE cc; DEALLOCATE cc;
    DECLARE tc CURSOR LOCAL FAST_FORWARD FOR SELECT column_name FROM #a_dict WHERE abt = @abt AND role = 'target';
    OPEN tc; FETCH NEXT FROM tc INTO @t;
    WHILE @@FETCH_STATUS = 0
    BEGIN
      SET @sql = N'INSERT #a_tgt SELECT ''' + @abt + N''', ''' + @t + N''', COUNT(' + QUOTENAME(@t) + N'), AVG(CAST(' + QUOTENAME(@t) + N' AS FLOAT)), MIN(CAST('
          + QUOTENAME(@t) + N' AS FLOAT)), MAX(CAST(' + QUOTENAME(@t) + N' AS FLOAT)) FROM abt.' + QUOTENAME(@abt);
      EXEC (@sql);
      FETCH NEXT FROM tc INTO @t;
    END
    CLOSE tc; DEALLOCATE tc;
    SET @sql = N'SELECT @n = COUNT_BIG(*) FROM abt.' + QUOTENAME(@abt); EXEC sp_executesql @sql, N'@n BIGINT OUTPUT', @n = @n OUTPUT;
    SET @dups = NULL;
    IF @keys IS NOT NULL
    BEGIN
      SET @sql = N'SELECT @d = COUNT_BIG(*) FROM (SELECT 1 AS x FROM abt.' + QUOTENAME(@abt) + N' GROUP BY ' + @keys + N' HAVING COUNT(*) > 1) z';
      EXEC sp_executesql @sql, N'@d BIGINT OUTPUT', @d = @dups OUTPUT;
    END
    SET @tr = NULL; SET @te = NULL;
    IF @tcol IS NOT NULL
    BEGIN
      SET @sql = N'SELECT @a = SUM(CASE WHEN time_split_hint = ''train'' THEN 1 ELSE 0 END), @b = SUM(CASE WHEN time_split_hint = ''test'' THEN 1 ELSE 0 END) FROM abt.' + QUOTENAME(@abt);
      EXEC sp_executesql @sql, N'@a BIGINT OUTPUT, @b BIGINT OUTPUT', @a = @tr OUTPUT, @b = @te OUTPUT;
    END
    INSERT #a_sum VALUES (@abt, @n, @dups, @tr, @te, @cut, CASE WHEN @n = 0 THEN 'WARNING: table is empty' WHEN ISNULL(@dups, 0) > 0 THEN 'WARNING: duplicate keys' ELSE 'OK' END);
  END TRY
  BEGIN CATCH
    INSERT #a_sum(abt, status) VALUES (@abt, LEFT('FAILED at line ' + CAST(ERROR_LINE() AS VARCHAR(10)) + ': ' + ERROR_MESSAGE(), 300));
    INSERT #a_log VALUES (@abt, LEFT(ERROR_MESSAGE(), 400));
    IF CURSOR_STATUS('local', 'cc') >= 0 BEGIN CLOSE cc; DEALLOCATE cc; END
    IF CURSOR_STATUS('local', 'tc') >= 0 BEGIN CLOSE tc; DEALLOCATE tc; END
  END CATCH
END

SELECT abt AS abt_name, column_name, role, feature_kind, data_type, n_rows, n_null,
   pct_null = CAST(100.0 * n_null / NULLIF(n_rows, 0) AS DECIMAL(6,2)), n_distinct
INTO abt.Column_Dictionary FROM #a_dict;
SELECT abt AS abt_name, target, non_null, mean_value, min_value, max_value INTO abt.Target_Summary FROM #a_tgt;
SELECT c.abt AS abt_name, c.objective, c.task AS task_type, source_table = 'feat.' + c.src, s.row_count,
   features = (SELECT COUNT(*) FROM #a_dict d WHERE d.abt = c.abt AND d.role = 'feature'),
   numeric_features = (SELECT COUNT(*) FROM #a_dict d WHERE d.abt = c.abt AND d.role = 'feature' AND d.feature_kind = 'numeric'),
   categorical_features = (SELECT COUNT(*) FROM #a_dict d WHERE d.abt = c.abt AND d.role = 'feature' AND d.feature_kind = 'categorical'),
   targets = c.target_cols, id_columns = c.id_cols, row_filter = c.where_sql, time_column = c.time_col,
   s.split_cutoff, s.train_rows, s.test_rows, s.duplicate_keys,
   max_feature_pct_null = (SELECT MAX(CAST(100.0 * d.n_null / NULLIF(d.n_rows, 0) AS DECIMAL(6,2))) FROM #a_dict d WHERE d.abt = c.abt AND d.role = 'feature'),
   s.status
INTO abt.ABT_Summary
FROM #a_cfg c LEFT JOIN #a_sum s ON s.abt = c.abt;
/*=====================================================================
 RESULTS
 ===================================================================== */
SELECT c.abt AS abt_name, source_table = 'feat.' + c.src,
   source_status = CASE WHEN OBJECT_ID('feat.' + c.src) IS NULL THEN 'MISSING - run step 3' ELSE 'found' END,
   source_rows = (SELECT SUM(p.rows) FROM sys.partitions p WHERE p.object_id = OBJECT_ID('feat.' + c.src) AND p.index_id IN (0, 1))
FROM #a_cfg c ORDER BY c.cfg_id;
SELECT abt_name, objective, task_type, row_count, features, numeric_features, categorical_features, targets, train_rows, test_rows, split_cutoff, duplicate_keys, max_feature_pct_null, status
FROM abt.ABT_Summary ORDER BY abt_name;
SELECT abt_name, target, non_null, mean_value, min_value, max_value FROM abt.Target_Summary ORDER BY abt_name, target;
IF EXISTS (SELECT 1 FROM abt.Column_Dictionary WHERE role = 'feature' AND pct_null > 30)
  SELECT abt_name, column_name, pct_null, data_type FROM abt.Column_Dictionary WHERE role = 'feature' AND pct_null > 30 ORDER BY pct_null DESC;
IF EXISTS (SELECT 1 FROM abt.Column_Dictionary WHERE role = 'feature' AND n_distinct <= 1)
  SELECT abt_name, column_name, data_type, pct_null FROM abt.Column_Dictionary WHERE role = 'feature' AND n_distinct <= 1 ORDER BY abt_name;
IF EXISTS (SELECT 1 FROM abt.Column_Dictionary t WHERE t.abt_name = 'Route_Training' AND t.role = 'feature'
      AND NOT EXISTS (SELECT 1 FROM abt.Column_Dictionary c WHERE c.abt_name = 'Route_Candidates' AND c.column_name = t.column_name))
  SELECT 'Missing from Route_Candidates' AS issue, t.column_name
  FROM abt.Column_Dictionary t WHERE t.abt_name = 'Route_Training' AND t.role = 'feature'
   AND NOT EXISTS (SELECT 1 FROM abt.Column_Dictionary c WHERE c.abt_name = 'Route_Candidates' AND c.column_name = t.column_name);
IF EXISTS (SELECT 1 FROM #a_log) SELECT abt AS failed_abt, message FROM #a_log;
SELECT TOP (60) abt_name, column_name, role, feature_kind, data_type, pct_null, n_distinct FROM abt.Column_Dictionary ORDER BY abt_name, role, column_name;
```

### Code: analytical base tables, Python load

```python
import os, decimal, datetime, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
SERVER   = r"localhost\SQLEXPRESS"
DATABASE = "Aurelia_Airways"
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
CACHE_DIR = os.path.join(_BASE, "aurelia_abt")
SAVE_CACHE = True
def connect():
 import pyodbc
 drivers = [d for d in pyodbc.drivers() if "SQL Server" in d]
 if not drivers:
  raise RuntimeError("No SQL Server ODBC driver found. Install 'ODBC Driver 17/18 for SQL Server'.")
 drv = ([d for d in drivers if "ODBC Driver 18" in d] + [d for d in drivers if "ODBC Driver 17" in d] + drivers)[0]
 extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
 return pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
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
def roles_from_dictionary(dic, name):
 d = dic[dic["abt_name"] == name]
 pick = lambda r: d.loc[d["role"] == r, "column_name"].tolist()
 feats = d[d["role"] == "feature"]
 return dict(ids=pick("id"), targets=pick("target"),
    numeric=feats.loc[feats["feature_kind"] == "numeric", "column_name"].tolist(),
    categorical=feats.loc[feats["feature_kind"] == "categorical", "column_name"].tolist(),
    dates=pick("date"), baseline_only=pick("baseline_only"), leakage_risk=pick("leakage_risk"),
    weight=pick("weight"), split_hint=pick("split_hint"))
def load_abt():
 conn = connect()
 print(f"Connected to {DATABASE} on {SERVER}")
 summary = pd.read_sql("SELECT * FROM abt.ABT_Summary ORDER BY abt_name", conn)
 dic = pd.read_sql("SELECT * FROM abt.Column_Dictionary", conn)
 data, roles = {}, {}
 os.makedirs(CACHE_DIR, exist_ok=True)
 for name in summary.loc[summary["status"].fillna("").str.startswith(("OK", "WARNING")), "abt_name"]:
  df = fix_types(pd.read_sql(f"SELECT * FROM abt.[{name}]", conn))
  data[name] = df
  roles[name] = roles_from_dictionary(dic, name)
  if SAVE_CACHE:
   df.to_pickle(os.path.join(CACHE_DIR, f"{name}.pkl"))
  print(f"  abt.{name:<22} {len(df):>9,} rows x {df.shape[1]:>3} cols")
 bad = summary[~summary["status"].fillna("").str.startswith(("OK", "WARNING"))]
 for r in bad.itertuples():
  print(f"  !! {r.abt_name}: {r.status}")
 if SAVE_CACHE:
  summary.to_pickle(os.path.join(CACHE_DIR, "_summary.pkl"))
  dic.to_pickle(os.path.join(CACHE_DIR, "_dictionary.pkl"))
  pd.to_pickle(roles, os.path.join(CACHE_DIR, "_roles.pkl"))
 conn.close()
 return data, roles, summary, dic
abt_data, abt_roles, abt_summary, abt_dictionary = load_abt()
overview = pd.DataFrame([{ "abt": n, "rows": len(abt_data[n]),
      "targets": ", ".join(abt_roles[n]["targets"]) or "-",
      "numeric": len(abt_roles[n]["numeric"]), "categorical": len(abt_roles[n]["categorical"]),
      "ids": len(abt_roles[n]["ids"]), "dates": len(abt_roles[n]["dates"]),
      "baseline_only": len(abt_roles[n]["baseline_only"]),
      "leakage_risk": len(abt_roles[n]["leakage_risk"]),
      "has_time_split": bool(abt_roles[n]["split_hint"])} for n in abt_data])
try:
 from IPython.display import display
 display(overview)
except Exception:
 print(overview.to_string(index=False))
```

---

## 10. Encode Categorical Columns

Script: `python/07_encode_categorical_columns.py`.

- **Ordered columns** (loyalty tier, fare class, preferred cabin, priority) become `col_ord`.
- **Two-level columns** become `col_bin`.
- **Unordered columns** (channel, payment method, country) are one-hot encoded as `col__level`. The most common level is the baseline and is dropped, and rare levels are grouped as `Other`.
- **Many-level columns** get frequency encoding, `col_freq`.
- Missing text becomes its own level, `Missing`. Unseen values at prediction time fall back to the baseline.
- No target is used, so there is no leakage.
- The recipe is saved (`encoding/_spec.pkl`). The Streamlit app reuses the exact same recipe, so a new customer is encoded the same way as the training data.

### Code: encode categorical columns (Python)

```python
import os, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
MAX_ONEHOT = 15
RARE_PCT   = 1.0
ORDINALS = {
 "loyalty_tier":    ["blue", "silver", "gold", "platinum"],
 "fare_class":      ["economy", "premium economy", "business", "first"],
 "preferred_cabin": ["economy", "premium economy", "business", "first"],
 "priority":        ["low", "medium", "high", "urgent", "critical"],
}
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
IN_DIR  = os.path.join(_BASE, "aurelia_abt")
OUT_DIR = os.path.join(_BASE, "aurelia_encoded")
def _clean(name):
 return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_")
def _norm(s):
 """Text values as plain strings with NaN for missing (object dtype, so it behaves the same on every pandas version)."""
 return s.map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
def fit_column(s, col):
 n = s.notna().sum()
 sn = _norm(s).dropna()
 levels = sorted(sn.unique().tolist())
 if len(levels) <= 1:
  return dict(method="drop", reason="constant or empty")
 if col in ORDINALS:
  order = {v: i for i, v in enumerate(ORDINALS[col])}
  low = sn.str.lower()
  low = low.map(lambda v: next((k for k in order if v == k or v.startswith(k)), None))
  if low.notna().mean() >= 0.9:
   return dict(method="ordinal", mapping=order)
 if len(levels) == 2:
  ranked = sorted(levels, key=lambda v: (str(v).lower() not in ("no", "false", "n", "0", "none"), str(v)))
  return dict(method="binary", mapping={ranked[0]: 0, ranked[1]: 1})
 if len(levels) <= MAX_ONEHOT:
  share = _norm(s).fillna("Missing").value_counts(normalize=True)
  keep = share[share * 100 >= RARE_PCT].index.tolist()
  has_other = len(keep) < len(share)
  keep = [k for k in keep]
  return dict(method="onehot", levels=keep, has_other=has_other)
 freq = (sn.value_counts() / max(n, 1)).to_dict()
 return dict(method="frequency", mapping=freq)
def apply_column(s, col, spec):
 m = spec["method"]
 if m == "drop":
  return pd.DataFrame(index=s.index)
 ss = _norm(s)
 if m == "ordinal":
  order = spec["mapping"]
  out = ss.map(lambda v: next((i for k, i in order.items() if isinstance(v, str) and (v.lower() == k or v.lower().startswith(k))), np.nan))
  return pd.DataFrame({f"{col}_ord": out.astype(float)}, index=s.index)
 if m == "binary":
  return pd.DataFrame({f"{col}_bin": ss.map(spec["mapping"]).astype(float)}, index=s.index)
 if m == "frequency":
  return pd.DataFrame({f"{col}_freq": ss.map(spec["mapping"]).astype(float).fillna(0.0)}, index=s.index)
 levels = spec["levels"]
 v = ss.fillna("Missing")
 if spec["has_other"]:
  v = v.where(v.isin(levels), "Other")
  cols_levels = levels[1:] + ["Other"]
 else:
  cols_levels = levels[1:]
 return pd.DataFrame({f"{col}__{_clean(l)}": (v == l).astype("int8").values for l in cols_levels}, index=s.index)
def encode_abt(df, roles, spec=None, name=""):
 cats = [c for c in roles["categorical"] if c in df.columns]
 fit_now = spec is None
 spec = {} if fit_now else spec
 pieces, log = [], []
 num = [c for c in roles["numeric"] if c in df.columns]
 for c in cats:
  try:
   if fit_now:
    spec[c] = fit_column(df[c], c)
    if c == "loyalty_tier" and "tier_rank" in df.columns:
     spec[c] = dict(method="drop", reason="tier_rank already holds the ordered tier")
   sp = spec.get(c, dict(method="drop", reason="not in training recipe"))
   enc = apply_column(df[c], c, sp)
  except Exception as e:
   sp = dict(method="drop", reason=f"ERROR {type(e).__name__}: {str(e)[:120]}")
   spec[c] = sp
   enc = pd.DataFrame(index=df.index)
   print(f"   !! {name}.{c} could not be encoded: {type(e).__name__}: {e}")
  pieces.append(enc)
  log.append(dict(abt=name, column=c, method=sp["method"], levels=int(df[c].nunique()), missing_pct=round(100 * df[c].isna().mean(), 2),
      new_columns=len(enc.columns), detail=sp.get("reason", ", ".join(enc.columns[:6]) + (" ..." if len(enc.columns) > 6 else ""))))
 encoded = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=df.index)
 keep_other = [c for k in ("ids", "dates", "split_hint", "weight", "targets", "baseline_only", "leakage_risk") for c in roles[k] if c in df.columns]
 out = pd.concat([df[keep_other], df[num], encoded], axis=1)
 new_roles = {k: [c for c in roles[k] if c in df.columns] for k in ("ids", "dates", "split_hint", "weight", "targets", "baseline_only", "leakage_risk")}
 new_roles["numeric"] = num
 new_roles["encoded"] = encoded.columns.tolist()
 new_roles["features"] = num + encoded.columns.tolist()
 return out, new_roles, spec, log
def _load_from_sql():
 """Self-contained loader (same as 06b) used when the ABTs are not in memory and there is no cache."""
 import pyodbc, decimal, datetime
 server, database = r"localhost\SQLEXPRESS", "Aurelia_Airways"
 drv = ([d for d in pyodbc.drivers() if "ODBC Driver 18" in d] + [d for d in pyodbc.drivers() if "ODBC Driver 17" in d] +
  [d for d in pyodbc.drivers() if "SQL Server" in d])[0]
 extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
 conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={server};DATABASE={database};Trusted_Connection=yes{extra}")
 dic = pd.read_sql("SELECT * FROM abt.Column_Dictionary", conn)
 if dic.empty:
  print("abt.Column_Dictionary is EMPTY, so 06_analytical_base_table.sql did not build any table. Its status per table:")
  print(pd.read_sql("SELECT abt_name, row_count, status FROM abt.ABT_Summary ORDER BY abt_name", conn).to_string(index=False))
 data, roles = {}, {}
 for name in dic["abt_name"].unique():
  df = pd.read_sql(f"SELECT * FROM abt.[{name}]", conn)
  for c in df.columns:
   if df[c].dtype == object and df[c].notna().any():
    v = df[c].dropna().iloc[0]
    if isinstance(v, decimal.Decimal):
     df[c] = pd.to_numeric(df[c], errors="coerce")
    elif isinstance(v, (datetime.date, datetime.datetime)):
     df[c] = pd.to_datetime(df[c], errors="coerce")
  d = dic[dic["abt_name"] == name]
  pick = lambda r: d.loc[d["role"] == r, "column_name"].tolist()
  f = d[d["role"] == "feature"]
  data[name] = df
  roles[name] = dict(ids=pick("id"), targets=pick("target"), numeric=f.loc[f["feature_kind"] == "numeric", "column_name"].tolist(),
      categorical=f.loc[f["feature_kind"] == "categorical", "column_name"].tolist(), dates=pick("date"),
      baseline_only=pick("baseline_only"), leakage_risk=pick("leakage_risk"), weight=pick("weight"), split_hint=pick("split_hint"))
 conn.close()
 return data, roles
_have = ("abt_data" in globals()) and ("abt_roles" in globals()) and len(abt_data) > 0
if not _have:
 print("abt_data is not in memory (or is empty).")
 _pk = os.path.join(IN_DIR, "_roles.pkl")
 if os.path.exists(_pk):
  abt_roles = pd.read_pickle(_pk)
  abt_data = {n: pd.read_pickle(os.path.join(IN_DIR, f"{n}.pkl")) for n in abt_roles}
  print("  loaded from the cache folder", IN_DIR)
 if len(globals().get("abt_data", {})) == 0:
  print("  no cache found, loading the abt.* tables straight from SQL Server ...")
  try:
   abt_data, abt_roles = _load_from_sql()
  except Exception as e:
   raise RuntimeError(f"Could not load the ABT tables from SQL Server: {e}\n"
       "If the message says 'Invalid object name abt.Column_Dictionary', run 06_analytical_base_table.sql in SSMS first.") from e
if len(abt_data) == 0:
 raise RuntimeError("No ABT tables found. Look at the status table printed above (a FAILED status shows the SQL error), fix it in SSMS, then re-run this cell.")
print(f"ABT tables to encode: {list(abt_data)}\n")
os.makedirs(OUT_DIR, exist_ok=True)
enc_data, enc_roles, enc_spec, _log = {}, {}, {}, []
order = [n for n in abt_data if n != "Route_Candidates"] + (["Route_Candidates"] if "Route_Candidates" in abt_data else [])
for name in order:
 df, roles = abt_data[name], abt_roles[name]
 if name == "Route_Candidates" and "Route_Training" in enc_spec:
  out, nr, sp, lg = encode_abt(df, roles, spec=enc_spec["Route_Training"], name=name)
  for c in enc_roles["Route_Training"]["features"]:
   if c not in out.columns:
    out[c] = 0
  nr["features"] = list(enc_roles["Route_Training"]["features"])
  nr["numeric"] = [c for c in nr["features"] if c in enc_roles["Route_Training"]["numeric"]]
  nr["encoded"] = [c for c in nr["features"] if c in enc_roles["Route_Training"]["encoded"]]
 else:
  out, nr, sp, lg = encode_abt(df, roles, name=name)
 enc_data[name], enc_roles[name], enc_spec[name] = out, nr, sp
 _log += lg
 bad = [c for c in nr["features"] if not pd.api.types.is_numeric_dtype(out[c])]
 print(f"{name:<22} {len(roles['numeric']) + len(roles['categorical']):>3} features -> {len(nr['features']):>3} "
  f"({len(roles['categorical'])} categorical -> {len(nr['encoded'])} encoded)" + (f"   !! non-numeric left: {bad}" if bad else ""))
 out.to_pickle(os.path.join(OUT_DIR, f"{name}.pkl"))
encoding_log = pd.DataFrame(_log)
encoding_log.to_csv(os.path.join(OUT_DIR, "encoding_log.csv"), index=False)
pd.to_pickle(enc_roles, os.path.join(OUT_DIR, "_roles.pkl"))
pd.to_pickle(enc_spec, os.path.join(OUT_DIR, "_spec.pkl"))
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(encoding_log)
except Exception:
 print(encoding_log.to_string(index=False))
```

---

## 11. Separate X and Y

Script: `python/08_separate_x_and_y.py`. Each task gets its own features (X) and target (y). Keys and dates are kept aside as metadata.

| Task | y (target) | Excluded from X |
|---|---|---|
| Demand_Tickets, Demand_Revenue | `tickets`, `revenue_usd` | The other target, IDs |
| Flight_Delay, Flight_Incident, Flight_Margin | `is_delayed_15`, `incident_flag`, `net_profit_margin` | Actual delay, revenue and cost columns |
| Booking_Fraud, Redemption_Fraud | `is_fraud` | `confirmed_fraud`, chargeback status, rule engine columns |
| Customer_Churn | `churned` | IDs, dates |
| Customer_Satisfaction | `overall_satisfaction` | IDs, dates |
| Customer_Segmentation | none | Both targets |
| Route_Margin, Route_Incident | `avg_net_profit_margin`, `incident_rate` | IDs, outcome columns |

The script also drops constant columns and prints a leakage warning if any single feature correlates with the target above a set limit.

### Code: separate X and Y (Python)

```python
import os
import numpy as np
import pandas as pd
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
IN_DIR  = os.path.join(_BASE, "aurelia_encoded")
OUT_DIR = os.path.join(_BASE, "aurelia_xy")
LEAK_CORR = 0.98
TASKS = [
 ("Demand_Tickets",        "Channel_Demand",        "tickets",                "regression"),
 ("Demand_Revenue",        "Channel_Demand",        "revenue_usd",            "regression"),
 ("Flight_Delay",          "Flight_Safety",         "is_delayed_15",          "classification"),
 ("Flight_Incident",       "Flight_Safety",         "incident_flag",          "classification"),
 ("Flight_Margin",         "Flight_Safety",         "net_profit_margin",      "regression"),
 ("Booking_Fraud",         "Booking_Fraud",         "is_fraud",               "classification"),
 ("Redemption_Fraud",      "Redemption_Fraud",      "is_fraud",               "classification"),
 ("Customer_Churn",        "Customer_Churn",        "churned",                "classification"),
 ("Customer_Satisfaction", "Customer_Satisfaction", "overall_satisfaction",   "regression"),
 ("Customer_Segmentation", "Customer_Churn",        None,                     "clustering"),
 ("Route_Margin",          "Route_Training",        "avg_net_profit_margin",  "regression"),
 ("Route_Incident",        "Route_Training",        "incident_rate",          "regression"),
 ("Route_Candidates_Score","Route_Candidates",      None,                     "scoring"),
]
if "enc_data" not in globals() or "enc_roles" not in globals() or len(enc_data) == 0:
 print("enc_data not in memory: loading from", IN_DIR)
 enc_roles = pd.read_pickle(os.path.join(IN_DIR, "_roles.pkl"))
 enc_data = {n: pd.read_pickle(os.path.join(IN_DIR, f"{n}.pkl")) for n in enc_roles}
if len(enc_data) == 0:
 raise RuntimeError("No encoded tables found. Run step 7 first.")
os.makedirs(OUT_DIR, exist_ok=True)
def build_task(name, abt, target, kind):
 if abt not in enc_data:
  return None, f"ABT {abt} not found"
 df, roles = enc_data[abt], enc_roles[abt]
 feats = [c for c in roles["features"] if c in df.columns]
 banned = set(roles["ids"] + roles["dates"] + roles["targets"] + roles["baseline_only"] + roles["leakage_risk"] + roles["split_hint"] + roles["weight"])
 feats = [c for c in feats if c not in banned]
 keep = df[target].notna() if target else pd.Series(True, index=df.index)
 d = df.loc[keep]
 X = d[feats].replace([np.inf, -np.inf], np.nan).astype(float)
 notes = []
 const = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
 if const:
  X = X.drop(columns=const)
  notes.append(f"dropped {len(const)} constant columns")
 y = None
 if target:
  y = d[target].astype(int) if kind == "classification" else d[target].astype(float)
  c = X.apply(lambda col: col.corr(y) if col.notna().sum() > 30 else np.nan).abs()
  leaks = c[c > LEAK_CORR].index.tolist()
  if leaks:
   notes.append(f"LEAKAGE WARNING |corr|>{LEAK_CORR}: {', '.join(leaks)}")
 meta = d[[c for c in roles["ids"] + roles["dates"] if c in d.columns]]
 split = d[roles["split_hint"][0]] if roles["split_hint"] else None
 weight = d[roles["weight"][0]] if roles["weight"] else None
 return dict(X=X, y=y, meta=meta, split_hint=split, weight=weight, kind=kind, target=target, abt=abt,
    features=X.columns.tolist(), dropped_rows_missing_target=int((~keep).sum())), "; ".join(notes)
tasks, rows = {}, []
for name, abt, target, kind in TASKS:
 t, note = build_task(name, abt, target, kind)
 if t is None:
  print(f"{name:<24} skipped: {note}")
  continue
 tasks[name] = t
 X, y = t["X"], t["y"]
 row = dict(task=name, kind=kind, abt=abt, target=target or "-", rows=len(X), features=X.shape[1],
   rows_dropped_no_target=t["dropped_rows_missing_target"], cells_missing_pct=round(100 * X.isna().mean().mean(), 2),
   time_split_hint=t["split_hint"] is not None, notes=note)
 if kind == "classification":
  row["target_summary"] = f"positive rate {100 * y.mean():.2f}% ({int(y.sum()):,} of {len(y):,})"
 elif kind == "regression":
  row["target_summary"] = f"mean {y.mean():,.3f}, median {y.median():,.3f}, std {y.std():,.3f}"
 else:
  row["target_summary"] = "no target"
 rows.append(row)
 pd.to_pickle(t, os.path.join(OUT_DIR, f"{name}.pkl"))
 print(f"{name:<24} X {X.shape[0]:>8,} x {X.shape[1]:>3} | {row['target_summary']}" + (f" | {note}" if note else ""))
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT_DIR, "tasks_summary.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(summary)
except Exception:
 print(summary.to_string(index=False))
```

---

## 12. Train Test Split

Script: `python/09_train_test_split.py`. The split matches how each model will be used.

| Task | Split | Why |
|---|---|---|
| Demand, flights, booking fraud, redemption fraud | **Time-based**: oldest rows train, newest 20% test (demand test = Oct to Dec 2024) | A model must predict the future from the past, so a random split would leak |
| Churn | Random 80/20, **stratified on churn** | Both sets keep the same churn rate |
| Satisfaction, segmentation, routes | Random 80/20 | |
| Unserved route candidates | Never split | They are the list the final route model scores |

Test sizes: 4,651 customers for churn and 10,114 surveys for satisfaction. Fraud labels are empty for the last 45 days (chargeback window), so only labelled rows are used.

### Code: train test split (Python)

```python
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
TEST_SIZE = 0.20
SEED      = 42
FORCE_RANDOM = []
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
IN_DIR  = os.path.join(_BASE, "aurelia_xy")
OUT_DIR = os.path.join(_BASE, "aurelia_split")
if "tasks" not in globals() or len(tasks) == 0:
 print("tasks not in memory: loading from", IN_DIR)
 tasks = {f[:-4]: pd.read_pickle(os.path.join(IN_DIR, f)) for f in sorted(os.listdir(IN_DIR)) if f.endswith(".pkl")}
if len(tasks) == 0:
 raise RuntimeError("No tasks found. Run step 8 first.")
os.makedirs(OUT_DIR, exist_ok=True)
def split_task(name, t):
 X, y = t["X"], t["y"]
 kind = t["kind"]
 w, meta, hint = t["weight"], t["meta"], t["split_hint"]
 if kind == "scoring":
  return None, "not split (scoring set)"
 if hint is not None and name not in FORCE_RANDOM:
  mode = "time (oldest -> train, newest -> test)"
  is_train = (hint.loc[X.index] == "train").values
  if is_train.all() or (~is_train).all():
   hint = None
 if hint is None or name in FORCE_RANDOM:
  idx = np.arange(len(X))
  strat = y if (kind == "classification" and y is not None and y.nunique() > 1 and y.value_counts().min() >= 2) else None
  tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=strat)
  is_train = np.zeros(len(X), dtype=bool); is_train[tr] = True
  mode = "random 80/20" + (", stratified" if strat is not None else "")
 tr_i, te_i = X.index[is_train], X.index[~is_train]
 out = dict(X_train=X.loc[tr_i], X_test=X.loc[te_i],
   y_train=None if y is None else y.loc[tr_i], y_test=None if y is None else y.loc[te_i],
   w_train=None if w is None else w.loc[tr_i], w_test=None if w is None else w.loc[te_i],
   meta_train=meta.loc[tr_i], meta_test=meta.loc[te_i], mode=mode, kind=kind, target=t["target"], features=t["features"])
 return out, mode
splits, rows = {}, []
for name, t in tasks.items():
 out, mode = split_task(name, t)
 if out is None:
  print(f"{name:<24} {mode}")
  continue
 splits[name] = out
 Xtr, Xte, ytr, yte = out["X_train"], out["X_test"], out["y_train"], out["y_test"]
 warn = []
 if set(Xtr.index) & set(Xte.index):
  warn.append("OVERLAP between train and test")
 if ytr is not None and out["kind"] == "classification":
  if ytr.nunique() < 2 or yte.nunique() < 2:
   warn.append("a class is missing from train or test")
  if int(yte.sum()) < 20:
   warn.append(f"only {int(yte.sum())} positives in test, metrics will be noisy")
 row = dict(task=name, kind=out["kind"], split=mode, train_rows=len(Xtr), test_rows=len(Xte),
   test_share_pct=round(100 * len(Xte) / (len(Xtr) + len(Xte)), 1), features=Xtr.shape[1])
 if ytr is not None:
  if out["kind"] == "classification":
   row["train_target"] = f"{100 * ytr.mean():.2f}% positive"; row["test_target"] = f"{100 * yte.mean():.2f}% positive"
  else:
   row["train_target"] = f"mean {ytr.mean():,.3f}"; row["test_target"] = f"mean {yte.mean():,.3f}"
 row["warnings"] = "; ".join(warn)
 rows.append(row)
 pd.to_pickle(out, os.path.join(OUT_DIR, f"{name}.pkl"))
 print(f"{name:<24} train {len(Xtr):>8,} | test {len(Xte):>7,} | {mode}" + (f" | !! {'; '.join(warn)}" if warn else ""))
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT_DIR, "split_summary.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(summary)
except Exception:
 print(summary.to_string(index=False))
```

---

## 13. Feature Scaling of Numerical Columns

Script: `python/10_feature_scaling.py`. **Everything is fitted on train only** and then applied to test. Each task gets one scikit-learn `ColumnTransformer` with four branches:

| Branch | Columns | Treatment |
|---|---|---|
| `std` | Well-behaved numeric columns | Median imputation, then `StandardScaler` |
| `robust` | Skewed columns (money, counts) | Median imputation, then `RobustScaler` |
| `flag` | 0/1 columns | Most-frequent imputation, left unscaled |
| `miss` | Columns with enough missing values | Missing-value indicator column added |

Saved per task: the fitted preprocessor, with its input and output column lists, for the Streamlit app.

### Code: feature scaling (Python)

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
warnings.filterwarnings("ignore")
SKEW_LIMIT   = 2.0
MISSING_FLAG = 5.0
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SPLIT_DIR = os.path.join(_BASE, "aurelia_split")
XY_DIR    = os.path.join(_BASE, "aurelia_xy")
OUT_DIR   = os.path.join(_BASE, "aurelia_scaled")
if "splits" not in globals() or len(splits) == 0:
 print("splits not in memory: loading from", SPLIT_DIR)
 splits = {f[:-4]: pd.read_pickle(os.path.join(SPLIT_DIR, f)) for f in sorted(os.listdir(SPLIT_DIR))
   if f.endswith(".pkl")}
if len(splits) == 0:
 raise RuntimeError("No splits found. Run step 9 first.")
os.makedirs(OUT_DIR, exist_ok=True)
def group_columns(Xtr):
 flag, std, robust = [], [], []
 for c in Xtr.columns:
  vals = pd.unique(Xtr[c].dropna())
  if len(vals) <= 2 and set(np.round(vals, 6)).issubset({0.0, 1.0}):
   flag.append(c)
  elif abs(Xtr[c].skew()) > SKEW_LIMIT:
   robust.append(c)
  else:
   std.append(c)
 return flag, std, robust
def build_prep(Xtr):
 flag, std, robust = group_columns(Xtr)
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
 try:
  ct.set_output(transform="pandas")
 except Exception:
  pass
 ct.fit(Xtr)
 return ct, dict(flag=flag, std=std, robust=robust, miss=miss)
def apply_prep(ct, X):
 cols = list(ct.feature_names_in_)
 out = ct.transform(X[cols])
 if not isinstance(out, pd.DataFrame):
  out = pd.DataFrame(out, columns=ct.get_feature_names_out(), index=X.index)
 out.index = X.index
 return out
scaled, preps, log_rows, summary = {}, {}, [], []
for name, s in splits.items():
 Xtr, Xte = s["X_train"], s["X_test"]
 ct, g = build_prep(Xtr)
 Ztr, Zte = apply_prep(ct, Xtr), apply_prep(ct, Xte)
 notes = []
 if Ztr.isna().any().any() or Zte.isna().any().any():
  notes.append("NaN left after imputing")
 if g["std"]:
  sd = Ztr[g["std"]].std()
  if (sd.dropna() - 1).abs().max() > 0.05:
   notes.append("train std not 1 after scaling")
 out = dict(s)
 out.update(X_train=Ztr, X_test=Zte, prep=ct, columns=Ztr.columns.tolist(), groups=g)
 scaled[name] = out
 preps[name] = ct
 for grp in ("std", "robust", "flag"):
  for c in g[grp]:
   log_rows.append(dict(task=name, column=c, group=grp, train_missing_pct=round(100 * Xtr[c].isna().mean(), 2),
        train_mean=Xtr[c].mean(), train_std=Xtr[c].std(), train_skew=Xtr[c].skew()))
 summary.append(dict(task=name, train_rows=len(Ztr), test_rows=len(Zte), features_in=Xtr.shape[1], features_out=Ztr.shape[1],
      standard=len(g["std"]), robust=len(g["robust"]), flags_unscaled=len(g["flag"]),
      missing_indicators=len(g["miss"]), notes="; ".join(notes)))
 pd.to_pickle(out, os.path.join(OUT_DIR, f"{name}.pkl"))
 joblib.dump(dict(prep=ct, features_in=list(ct.feature_names_in_), features_out=Ztr.columns.tolist()),
    os.path.join(OUT_DIR, f"{name}_prep.joblib"))
 print(f"{name:<24} {Xtr.shape[1]:>3} -> {Ztr.shape[1]:>3} cols | scaled {len(g['std'])} std + {len(g['robust'])} robust | "
  f"{len(g['flag'])} flags kept | {len(g['miss'])} missing flags" + (f" | !! {'; '.join(notes)}" if notes else ""))
try:
 xy = globals().get("tasks") or {n: pd.read_pickle(os.path.join(XY_DIR, f"{n}.pkl")) for n in ["Route_Candidates_Score"]
         if os.path.exists(os.path.join(XY_DIR, f"{n}.pkl"))}
 if "Route_Candidates_Score" in xy and "Route_Margin" in preps:
  ct = preps["Route_Margin"]
  Xc = xy["Route_Candidates_Score"]["X"]
  for c in ct.feature_names_in_:
   if c not in Xc.columns:
    Xc[c] = 0.0
  Zc = apply_prep(ct, Xc)
  scaled["Route_Candidates_Score"] = dict(X_score=Zc, meta=xy["Route_Candidates_Score"]["meta"], prep=ct, columns=Zc.columns.tolist())
  pd.to_pickle(scaled["Route_Candidates_Score"], os.path.join(OUT_DIR, "Route_Candidates_Score.pkl"))
  print(f"{'Route_Candidates_Score':<24} {Zc.shape[0]} candidate routes scaled with the Route_Margin recipe")
except Exception as e:
 print("   (Route_Candidates_Score not scaled:", str(e)[:100], ")")
scaling_log = pd.DataFrame(log_rows)
scaling_log.to_csv(os.path.join(OUT_DIR, "scaling_log.csv"), index=False)
summary = pd.DataFrame(summary)
summary.to_csv(os.path.join(OUT_DIR, "scaling_summary.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(summary)
except Exception:
 print(summary.to_string(index=False))
```

---

## 14. Train Model

Scripts: `python/11_train_model_obj1..5_*.py`. Several candidate models for each task, each compared with a **simple baseline**:

| Classification | Regression |
|---|---|
| Logistic Regression | Ridge Regression |
| Random Forest | Random Forest |
| Gradient Boosting | Gradient Boosting |
| XGBoost | XGBoost |

**How the champion is chosen**
- **Cross-validation inside the train set only.** Time-ordered tasks use time-ordered folds, customer tasks use customer-grouped folds, routes use repeated cross-validation.
- Classification uses **class weights** for rare events, and fraud is tuned on **recall at a 5% review share**.
- Every model is compared with a baseline a business would use today (route history, days since last booking, the legacy fraud rules, the train mean).
- **Segmentation:** K-Means and Gaussian Mixture with 3 to 7 groups, chosen on silhouette, Davies-Bouldin and stability.
- The champion is picked on training cross-validation and then scored once on the test set.

### Code: train model (Python)

#### Objective 1: sales and channel demand

```python
import os, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.compose import TransformedTargetRegressor
warnings.filterwarnings("ignore")
SEED = 42
TASKS_OBJ1 = ["Demand_Tickets", "Demand_Revenue"]
N_FOLDS = 3
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR = os.path.join(_BASE, "aurelia_scaled")
XY_DIR     = os.path.join(_BASE, "aurelia_xy")
OUT_DIR    = os.path.join(_BASE, "aurelia_models")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ1):
 print("scaled not in memory: loading from", SCALED_DIR)
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ1 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}
if not scaled:
 raise RuntimeError("Demand tasks not found. Run steps 8 to 10 first.")
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ1 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
optional = {}
try:
 from xgboost import XGBRegressor
 optional["XGBoost"] = (XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0), {"n_estimators": [200, 400], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
except Exception:
 pass
try:
 from lightgbm import LGBMRegressor
 optional["LightGBM"] = (LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1), {"n_estimators": [200, 400], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
except Exception:
 pass
CANDIDATES = {
 "Ridge":             (Ridge(), {"alpha": [0.1, 1, 10, 100]}),
 "Random Forest":     (RandomForestRegressor(random_state=SEED, n_jobs=-1), {"n_estimators": [200, 400], "max_depth": [6, 12, None], "min_samples_leaf": [1, 3]}),
 "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED), {"n_estimators": [150, 300], "max_depth": [2, 3], "learning_rate": [0.05, 0.1]}),
}
CANDIDATES.update(optional)
def month_folds(months):
 """Expanding-window folds over whole months: train on the past, validate on the next block of months."""
 u = np.sort(pd.unique(months))
 if len(u) < N_FOLDS + 2:
  raise ValueError(f"only {len(u)} months in train, need at least {N_FOLDS + 2}")
 block = max(1, len(u) // (N_FOLDS + 2))
 folds = []
 for k in range(N_FOLDS):
  v_start = len(u) - (N_FOLDS - k) * block
  tr = np.where(months < u[v_start])[0]
  va = np.where((months >= u[v_start]) & (months < (u[v_start + block] if v_start + block < len(u) else np.datetime64("2262-01-01"))))[0]
  if len(tr) and len(va):
   folds.append((tr, va))
 return folds
def rmse(y, p):
 return float(np.sqrt(mean_squared_error(y, p)))
def baseline_scores(name, raw_X, target_col, y, folds):
 """CV scores of the simple rules, using the RAW (unscaled) lag columns."""
 out = []
 lag_names = {"Demand_Tickets": ("tickets_lag1", "tickets_lag12"), "Demand_Revenue": ("revenue_lag1", "revenue_lag12")}[name]
 rules = {"Baseline: train mean": None, f"Baseline: last month ({lag_names[0]})": lag_names[0], f"Baseline: same month last year ({lag_names[1]})": lag_names[1]}
 for label, col in rules.items():
  rm, ma = [], []
  for tr, va in folds:
   if col is None:
    p = np.full(len(va), y.iloc[tr].mean())
   else:
    if col not in raw_X.columns:
     p = None; break
    p = raw_X[col].iloc[va].fillna(y.iloc[tr].mean()).values
   rm.append(rmse(y.iloc[va], p)); ma.append(mean_absolute_error(y.iloc[va], p))
  if rm and len(rm) == len(folds):
   out.append(dict(model=label, cv_rmse=np.mean(rm), cv_mae=np.mean(ma), best_params="-", kind="baseline"))
 return out
models, all_cv = {}, []
for task in TASKS_OBJ1:
 if task not in scaled:
  print(f"{task}: not found, skipped"); continue
 s = scaled[task]
 Xtr, ytr, meta = s["X_train"].copy(), s["y_train"].copy(), s["meta_train"]
 mcol = next((c for c in meta.columns if "month" in c.lower() or "date" in c.lower()), None)
 months = pd.to_datetime(meta[mcol]).values if mcol else np.arange(len(Xtr))
 order = np.argsort(months, kind="stable")
 Xtr, ytr, months = Xtr.iloc[order], ytr.iloc[order], months[order]
 folds = month_folds(months)
 print(f"\n=== {task}: {len(Xtr):,} train rows, {Xtr.shape[1]} features, {len(folds)} time folds ===")
 rows = []
 if task in tasks:
  raw = tasks[task]["X"].loc[Xtr.index]
  rows += baseline_scores(task, raw, task, ytr, folds)
 fitted = {}
 for name, (est, grid) in CANDIDATES.items():
  t0 = time.time()
  wrapped = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1) if name == "Ridge" else est
  g = {(f"regressor__{k}" if name == "Ridge" else k): v for k, v in grid.items()}
  gs = GridSearchCV(wrapped, g, cv=folds, scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
      refit="rmse", n_jobs=-1, error_score="raise")
  gs.fit(Xtr, ytr)
  i = gs.best_index_
  rows.append(dict(model=name, cv_rmse=-gs.cv_results_["mean_test_rmse"][i], cv_mae=-gs.cv_results_["mean_test_mae"][i],
      best_params={k.replace("regressor__", ""): v for k, v in gs.best_params_.items()}, kind="model"))
  fitted[name] = gs.best_estimator_
  print(f"   {name:<18} CV RMSE {rows[-1]['cv_rmse']:>14,.2f} | CV MAE {rows[-1]['cv_mae']:>14,.2f} | {time.time() - t0:4.0f}s")
 cv = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
 cv.insert(0, "task", task)
 cv["mae_pct_of_mean"] = (100 * cv["cv_mae"] / float(ytr.mean())).round(1)
 best_name = cv.loc[cv["kind"] == "model", "model"].iloc[0]
 best = fitted[best_name]
 base_best = cv.loc[cv["kind"] == "baseline", "cv_rmse"].min() if (cv["kind"] == "baseline").any() else np.nan
 gain = 100 * (1 - cv.loc[cv["model"] == best_name, "cv_rmse"].iloc[0] / base_best) if base_best == base_best else np.nan
 print(f"   -> winner: {best_name}" + (f" ({gain:.0f}% lower error than the best simple baseline)" if gain == gain else ""))
 models[task] = dict(best_name=best_name, best_model=best, candidates=fitted, cv_table=cv, features=Xtr.columns.tolist(), target=task)
 joblib.dump(dict(model=best, name=best_name, features=Xtr.columns.tolist(), target=task), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump(fitted, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 all_cv.append(cv)
cv_all = pd.concat(all_cv, ignore_index=True)
cv_all.to_csv(os.path.join(OUT_DIR, "obj1_cv_results.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(cv_all)
except Exception:
 print(cv_all.to_string(index=False))
```

#### Objective 2: operational safety and profit margin

```python
import os, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")
SEED = 42
TASKS_OBJ2 = {"Flight_Delay": ("classification", "route_delay_rate_prior"),
   "Flight_Incident": ("classification", "route_incident_rate_prior"),
   "Flight_Margin": ("regression", None)}
N_FOLDS = 3
SEARCH_MAX_ROWS = 60000
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR = os.path.join(_BASE, "aurelia_scaled"), os.path.join(_BASE, "aurelia_xy")
OUT_DIR = os.path.join(_BASE, "aurelia_models")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ2):
 print("scaled not in memory: loading from", SCALED_DIR)
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}
if not scaled:
 raise RuntimeError("Flight tasks not found. Run steps 8 to 10 first.")
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
if "models" not in globals():
 models = {}
def hgb_clf():
 try:
  return HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")
 except TypeError:
  return HistGradientBoostingClassifier(random_state=SEED)
def candidates(kind):
 c = {}
 if kind == "classification":
  c["Logistic Regression"] = (LogisticRegression(max_iter=2000, class_weight="balanced"), {"C": [0.01, 0.1, 1]})
  c["Random Forest"] = (RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"),
       {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]})
  c["Gradient Boosting"] = (hgb_clf(), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})
  try:
   from xgboost import XGBClassifier
   c["XGBoost"] = (XGBClassifier(random_state=SEED, n_jobs=-1, verbosity=0, eval_metric="logloss"),
       {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
  try:
   from lightgbm import LGBMClassifier
   c["LightGBM"] = (LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced"),
       {"n_estimators": [300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
 else:
  c["Ridge"] = (Ridge(), {"alpha": [0.1, 1, 10, 100]})
  c["Random Forest"] = (RandomForestRegressor(random_state=SEED, n_jobs=-1), {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]})
  c["Gradient Boosting"] = (HistGradientBoostingRegressor(random_state=SEED), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})
  try:
   from xgboost import XGBRegressor
   c["XGBoost"] = (XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0), {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
  try:
   from lightgbm import LGBMRegressor
   c["LightGBM"] = (LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1), {"n_estimators": [300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
 return c
def time_folds(when, y, kind):
 """Expanding-window folds over whole months. Falls back to stratified folds if the time folds lack positives."""
 m = pd.to_datetime(when).to_period("M").astype("int64").values if when is not None else None
 folds = []
 if m is not None:
  u = np.sort(np.unique(m))
  if len(u) >= N_FOLDS + 2:
   block = max(1, len(u) // (N_FOLDS + 2))
   for k in range(N_FOLDS):
    s = len(u) - (N_FOLDS - k) * block
    tr = np.where(m < u[s])[0]
    va = np.where((m >= u[s]) & (m < (u[s + block] if s + block < len(u) else 10 ** 9)))[0]
    if len(tr) < 50 or len(va) < 50:
     continue
    if kind == "classification" and (y.iloc[tr].nunique() < 2 or y.iloc[va].sum() < 5):
     continue
    folds.append((tr, va))
 if len(folds) >= 2:
  return folds, "time"
 if kind == "classification":
  return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)), "stratified random (time folds had too few events)"
 from sklearn.model_selection import KFold
 return list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)))), "random (not enough months)"
def rmse(y, p):
 return float(np.sqrt(mean_squared_error(y, p)))
def baseline_rows(kind, rule_col, raw, y, folds):
 out = []
 if kind == "classification":
  ap, auc = [], []
  for tr, va in folds:
   ap.append(average_precision_score(y.iloc[va], np.full(len(va), y.iloc[tr].mean()) + 1e-9 * np.arange(len(va))))
   auc.append(0.5)
  out.append(dict(model="Baseline: overall rate (no skill)", cv_primary=float(np.mean(ap)), cv_secondary=0.5, best_params="-", kind="baseline"))
  if rule_col and rule_col in raw.columns:
   ap, auc = [], []
   for tr, va in folds:
    p = raw[rule_col].iloc[va].fillna(raw[rule_col].iloc[tr].mean()).values
    ap.append(average_precision_score(y.iloc[va], p)); auc.append(roc_auc_score(y.iloc[va], p))
   out.append(dict(model=f"Baseline: route history ({rule_col})", cv_primary=float(np.mean(ap)), cv_secondary=float(np.mean(auc)), best_params="-", kind="baseline"))
 else:
  r1, r2 = [], []
  for tr, va in folds:
   r1.append(rmse(y.iloc[va], np.full(len(va), y.iloc[tr].mean()))); r2.append(mean_absolute_error(y.iloc[va], np.full(len(va), y.iloc[tr].mean())))
  out.append(dict(model="Baseline: train mean", cv_primary=float(np.mean(r1)), cv_secondary=float(np.mean(r2)), best_params="-", kind="baseline"))
 return out
all_cv = []
for task, (kind, rule_col) in TASKS_OBJ2.items():
 if task not in scaled:
  print(f"{task}: not found, skipped"); continue
 s = scaled[task]
 Xtr, ytr, meta = s["X_train"].copy(), s["y_train"].copy(), s["meta_train"]
 dcol = next((c for c in meta.columns if any(k in c.lower() for k in ("depart", "date", "month", "time"))), None)
 when = pd.to_datetime(meta[dcol]).values if dcol else None
 order = np.argsort(when, kind="stable") if when is not None else np.arange(len(Xtr))
 Xtr, ytr = Xtr.iloc[order], ytr.iloc[order]
 when = when[order] if when is not None else None
 raw = tasks[task]["X"].loc[Xtr.index] if task in tasks else pd.DataFrame(index=Xtr.index)
 if len(Xtr) > SEARCH_MAX_ROWS:
  keep = np.sort(np.random.default_rng(SEED).choice(len(Xtr), SEARCH_MAX_ROWS, replace=False))
 else:
  keep = np.arange(len(Xtr))
 Xs, ys, ws = Xtr.iloc[keep], ytr.iloc[keep], (when[keep] if when is not None else None)
 folds, fold_kind = time_folds(ws, ys, kind)
 pos = f", {100 * ytr.mean():.2f}% positive" if kind == "classification" else ""
 print(f"\n=== {task} ({kind}): {len(Xtr):,} train rows{pos}, {Xtr.shape[1]} features | search on {len(Xs):,} rows, {len(folds)} {fold_kind} folds ===")
 rows = baseline_rows(kind, rule_col, raw.iloc[keep] if len(raw) else raw, ys, folds)
 fitted = {}
 for name, (est, grid) in candidates(kind).items():
  t0 = time.time()
  if kind == "classification":
   scoring, refit = {"ap": "average_precision", "auc": "roc_auc"}, "ap"
  else:
   scoring, refit = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}, "rmse"
  gs = GridSearchCV(est, grid, cv=folds, scoring=scoring, refit=False, n_jobs=1, error_score="raise")
  gs.fit(Xs, ys)
  i = int(np.argmax(gs.cv_results_[f"mean_test_{refit}"]))
  params = gs.cv_results_["params"][i]
  final = est.__class__(**{**est.get_params(), **params}).fit(Xtr, ytr)
  if kind == "classification":
   row = dict(model=name, cv_primary=float(gs.cv_results_["mean_test_ap"][i]), cv_secondary=float(gs.cv_results_["mean_test_auc"][i]))
  else:
   row = dict(model=name, cv_primary=-float(gs.cv_results_["mean_test_rmse"][i]), cv_secondary=-float(gs.cv_results_["mean_test_mae"][i]))
  row.update(best_params=params, kind="model")
  rows.append(row); fitted[name] = final
  print(f"   {name:<20} CV {'PR-AUC' if kind == 'classification' else 'RMSE'} {row['cv_primary']:>9.4f} | "
   f"{'ROC-AUC' if kind == 'classification' else 'MAE'} {row['cv_secondary']:>9.4f} | {time.time() - t0:4.0f}s")
 cv = pd.DataFrame(rows)
 asc = kind == "regression"
 cv = cv.sort_values("cv_primary", ascending=asc).reset_index(drop=True)
 cv.insert(0, "task", task)
 cv["primary_metric"] = "PR-AUC (higher is better)" if kind == "classification" else "RMSE (lower is better)"
 cv["secondary_metric"] = "ROC-AUC" if kind == "classification" else "MAE"
 best_name = cv.loc[cv["kind"] == "model", "model"].iloc[0]
 b = cv.loc[cv["model"] == best_name, "cv_primary"].iloc[0]
 bb = cv.loc[cv["kind"] == "baseline", "cv_primary"]
 if len(bb):
  ref = bb.max() if kind == "classification" else bb.min()
  msg = f"{b / ref:.1f}x the best baseline's PR-AUC" if kind == "classification" else f"{100 * (1 - b / ref):.0f}% lower RMSE than the train-average baseline"
  print(f"   -> winner: {best_name} ({msg})")
 models[task] = dict(best_name=best_name, best_model=fitted[best_name], candidates=fitted, cv_table=cv, features=Xtr.columns.tolist(), target=task, kind=kind)
 joblib.dump(dict(model=fitted[best_name], name=best_name, features=Xtr.columns.tolist(), target=task, kind=kind), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump(fitted, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 all_cv.append(cv)
cv_all = pd.concat(all_cv, ignore_index=True)
cv_all.to_csv(os.path.join(OUT_DIR, "obj2_cv_results.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(cv_all)
except Exception:
 print(cv_all.to_string(index=False))
```

#### Objective 3: booking and account fraud

```python
import os, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score
warnings.filterwarnings("ignore")
SEED = 42
TASKS_OBJ3 = {"Booking_Fraud": "Booking_Fraud", "Redemption_Fraud": "Redemption_Fraud"}
N_FOLDS = 3
REVIEW_SHARE = 0.05
SEARCH_MAX_ROWS = 100000
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, ENC_DIR = os.path.join(_BASE, "aurelia_scaled"), os.path.join(_BASE, "aurelia_encoded")
OUT_DIR = os.path.join(_BASE, "aurelia_models")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ3):
 print("scaled not in memory: loading from", SCALED_DIR)
 _disk = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ3 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}
 scaled = {**(scaled if "scaled" in globals() else {}), **_disk}
def where_did_they_go():
 """Say exactly at which step the two fraud tasks dropped out. Returned as text so it is part of the error message itself."""
 g = globals()
 out = ["", "DIAGNOSIS: the fraud tasks are missing. Following them step by step (first MISSING line = where it broke):"]
 for t in TASKS_OBJ3:
  enc_rows = None
  try:
   if "enc_data" in g and t in enc_data:
    enc_rows = len(enc_data[t])
   elif os.path.exists(os.path.join(ENC_DIR, f"{t}.pkl")):
    enc_rows = len(pd.read_pickle(os.path.join(ENC_DIR, f"{t}.pkl")))
  except Exception:
   pass
  stages = [("step 7 encoded table", enc_rows),
    ("step 8 tasks", len(g["tasks"][t]["X"]) if "tasks" in g and t in g["tasks"] else None),
    ("step 9 splits", len(g["splits"][t]["X_train"]) if "splits" in g and t in g["splits"] else None),
    ("step 10 scaled", len(g["scaled"][t]["X_train"]) if "scaled" in g and t in g["scaled"] else None)]
  out.append(f"  {t}")
  for label, n in stages:
   out.append(f"     {label:<22} " + ("MISSING" if n is None else f"{n:,} rows"))
 out.append("  step 7 encoded tables present: " + (", ".join(sorted(enc_data)) if "enc_data" in g else "enc_data not in memory"))
 out.append("  tasks in step 8: " + (", ".join(sorted(g["tasks"])) if "tasks" in g else "tasks not in memory"))
 out.append("  tasks in step 9: " + (", ".join(sorted(g["splits"])) if "splits" in g else "splits not in memory"))
 out.append("  tasks in step 10: " + (", ".join(sorted(g["scaled"])) if "scaled" in g else "scaled not in memory"))
 out.append("  If step 7 is MISSING or 0 rows, abt.Booking_Fraud / abt.Redemption_Fraud are empty or not built in SQL.")
 return "\n".join(out)
if not any(t in scaled for t in TASKS_OBJ3):
 raise RuntimeError("Fraud tasks not found." + where_did_they_go())
if "models" not in globals():
 models = {}
def legacy_frame(abt_name):
 """The legacy rule-engine columns (baseline_*) for the same rows, from the encoded table (they pass through step 7 untouched)."""
 src = None
 if "enc_data" in globals() and abt_name in enc_data:
  src = enc_data[abt_name]
 elif os.path.exists(os.path.join(ENC_DIR, f"{abt_name}.pkl")):
  src = pd.read_pickle(os.path.join(ENC_DIR, f"{abt_name}.pkl"))
 if src is None:
  return pd.DataFrame()
 return src[[c for c in src.columns if c.startswith("baseline_")]]
def recall_at_share(y, p, share=REVIEW_SHARE):
 y, p = np.asarray(y), np.asarray(p)
 k = max(1, int(round(share * len(y))))
 top = np.argsort(-p, kind="stable")[:k]
 return float(y[top].sum() / y.sum()) if y.sum() else np.nan
def scorer_recall(est, X, y):
 return recall_at_share(y, est.predict_proba(X)[:, 1])
def hgb():
 try:
  return HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")
 except TypeError:
  return HistGradientBoostingClassifier(random_state=SEED)
def candidates(pos_weight):
 c = {"Logistic Regression": (LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1]}),
  "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"),
      {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]}),
  "Gradient Boosting": (hgb(), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})}
 try:
  from xgboost import XGBClassifier
  c["XGBoost"] = (XGBClassifier(random_state=SEED, n_jobs=-1, verbosity=0, eval_metric="logloss", scale_pos_weight=pos_weight),
      {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
 except Exception:
  pass
 try:
  from lightgbm import LGBMClassifier
  c["LightGBM"] = (LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced"),
      {"n_estimators": [300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
 except Exception:
  pass
 return c
def time_folds(when, y):
 folds = []
 if when is not None:
  m = pd.to_datetime(when).to_period("M").astype("int64").values
  u = np.sort(np.unique(m))
  if len(u) >= N_FOLDS + 2:
   block = max(1, len(u) // (N_FOLDS + 2))
   for k in range(N_FOLDS):
    s = len(u) - (N_FOLDS - k) * block
    tr = np.where(m < u[s])[0]
    va = np.where((m >= u[s]) & (m < (u[s + block] if s + block < len(u) else 10 ** 9)))[0]
    if len(tr) >= 100 and len(va) >= 100 and y.iloc[tr].sum() >= 5 and y.iloc[va].sum() >= 5:
     folds.append((tr, va))
 if len(folds) >= 2:
  return folds, "time"
 return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)), "stratified random (time folds had too few fraud cases)"
def legacy_score(leg, train_idx, fold_idx, ytr):
 """Turn the legacy columns into one risk score: a numeric score is used as is; a text action is mapped to its fraud rate in TRAIN."""
 out = {}
 for c in leg.columns:
  s = leg[c]
  if pd.api.types.is_numeric_dtype(s):
   sign = 1.0
   tr = s.iloc[train_idx].fillna(s.iloc[train_idx].median())
   if tr.nunique() > 1 and roc_auc_score(ytr.iloc[train_idx], tr) < 0.5:
    sign = -1.0
   out[c] = sign * s.iloc[fold_idx].fillna(s.iloc[train_idx].median()).values
  else:
   rate = ytr.iloc[train_idx].groupby(s.iloc[train_idx].astype(str)).mean()
   out[c] = s.iloc[fold_idx].astype(str).map(rate).fillna(ytr.iloc[train_idx].mean()).values
 return out
all_cv = []
for task, abt_name in TASKS_OBJ3.items():
 if task not in scaled:
  print(f"{task}: not found, skipped"); continue
 s = scaled[task]
 Xtr, ytr, meta = s["X_train"].copy(), s["y_train"].copy().astype(int), s["meta_train"]
 dcol = next((c for c in meta.columns if any(k in c.lower() for k in ("_ts", "date", "time"))), None)
 when = pd.to_datetime(meta[dcol]).values if dcol else None
 order = np.argsort(when, kind="stable") if when is not None else np.arange(len(Xtr))
 Xtr, ytr = Xtr.iloc[order], ytr.iloc[order]
 when = when[order] if when is not None else None
 leg = legacy_frame(abt_name)
 leg = leg.loc[Xtr.index] if len(leg) else leg
 if len(Xtr) > SEARCH_MAX_ROWS:
  keep = np.sort(np.random.default_rng(SEED).choice(len(Xtr), SEARCH_MAX_ROWS, replace=False))
 else:
  keep = np.arange(len(Xtr))
 Xs, ys, ws = Xtr.iloc[keep], ytr.iloc[keep], (when[keep] if when is not None else None)
 legs = leg.iloc[keep] if len(leg) else leg
 folds, fold_kind = time_folds(ws, ys)
 pos_w = float((len(ys) - ys.sum()) / max(ys.sum(), 1))
 print(f"\n=== {task}: {len(Xtr):,} train rows, {100 * ytr.mean():.2f}% fraud ({int(ytr.sum()):,} cases), {Xtr.shape[1]} features | "
  f"search on {len(Xs):,} rows, {len(folds)} {fold_kind} folds ===")
 uni = {}
 for c in Xs.columns:
  v = Xs[c]
  if v.nunique() > 1:
   a = roc_auc_score(ys, v)
   uni[c] = max(a, 1 - a)
 suspicious = {k: round(v, 3) for k, v in sorted(uni.items(), key=lambda kv: -kv[1]) if v > 0.95}
 top3 = ", ".join(f"{k} ({v:.2f})" for k, v in sorted(uni.items(), key=lambda kv: -kv[1])[:3])
 print(f"   strongest single features (AUC): {top3}")
 if suspicious:
  print(f"   !! LEAKAGE GUARD: {suspicious} separate fraud almost perfectly on their own. Check they are known at booking time.")
 rows = []
 ap0 = [average_precision_score(ys.iloc[va], np.full(len(va), ys.iloc[tr].mean()) + 1e-9 * np.arange(len(va))) for tr, va in folds]
 rows.append(dict(model="Baseline: no skill (overall fraud rate)", cv_primary=float(np.mean(ap0)), cv_roc_auc=0.5, cv_recall_at_5pct=REVIEW_SHARE, best_params="-", kind="baseline"))
 if len(legs):
  for c in legs.columns:
   ap, au, rc = [], [], []
   for tr, va in folds:
    sc = legacy_score(legs[[c]], tr, va, ys)[c]
    ap.append(average_precision_score(ys.iloc[va], sc)); au.append(roc_auc_score(ys.iloc[va], sc)); rc.append(recall_at_share(ys.iloc[va], sc))
   rows.append(dict(model=f"Baseline: legacy rule engine ({c})", cv_primary=float(np.mean(ap)), cv_roc_auc=float(np.mean(au)),
       cv_recall_at_5pct=float(np.mean(rc)), best_params="-", kind="baseline"))
 else:
  print("   (legacy rule-engine columns not found, so only the no-skill baseline is shown)")
 fitted = {}
 for name, (est, grid) in candidates(pos_w).items():
  t0 = time.time()
  gs = GridSearchCV(est, grid, cv=folds, scoring={"ap": "average_precision", "auc": "roc_auc", "rec": scorer_recall}, refit=False, n_jobs=1, error_score="raise")
  gs.fit(Xs, ys)
  i = int(np.argmax(gs.cv_results_["mean_test_ap"]))
  params = gs.cv_results_["params"][i]
  fitted[name] = est.__class__(**{**est.get_params(), **params}).fit(Xtr, ytr)
  rows.append(dict(model=name, cv_primary=float(gs.cv_results_["mean_test_ap"][i]), cv_roc_auc=float(gs.cv_results_["mean_test_auc"][i]),
      cv_recall_at_5pct=float(gs.cv_results_["mean_test_rec"][i]), best_params=params, kind="model"))
  print(f"   {name:<20} PR-AUC {rows[-1]['cv_primary']:.4f} | ROC-AUC {rows[-1]['cv_roc_auc']:.4f} | recall@5% {rows[-1]['cv_recall_at_5pct']:.1%} | {time.time() - t0:4.0f}s")
 cv = pd.DataFrame(rows).sort_values("cv_primary", ascending=False).reset_index(drop=True)
 cv.insert(0, "task", task)
 best_name = cv.loc[cv["kind"] == "model", "model"].iloc[0]
 b = cv.loc[cv["model"] == best_name].iloc[0]
 leg_rows = cv[cv["model"].str.contains("legacy")]
 if len(leg_rows):
  l = leg_rows.iloc[0]
  print(f"   -> winner: {best_name} | catches {b['cv_recall_at_5pct']:.0%} of fraud at 5% review vs {l['cv_recall_at_5pct']:.0%} for the legacy rules "
   f"(PR-AUC {b['cv_primary']:.3f} vs {l['cv_primary']:.3f})")
 else:
  print(f"   -> winner: {best_name} | catches {b['cv_recall_at_5pct']:.0%} of fraud at 5% review")
 models[task] = dict(best_name=best_name, best_model=fitted[best_name], candidates=fitted, cv_table=cv, features=Xtr.columns.tolist(), target=task, kind="classification")
 joblib.dump(dict(model=fitted[best_name], name=best_name, features=Xtr.columns.tolist(), target=task, kind="classification"), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump(fitted, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 all_cv.append(cv)
cv_all = pd.concat(all_cv, ignore_index=True)
cv_all.to_csv(os.path.join(OUT_DIR, "obj3_cv_results.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(cv_all)
except Exception:
 print(cv_all.to_string(index=False))
```

#### Objective 4: churn and satisfaction

```python
import os, re, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, StratifiedKFold, GroupKFold, KFold
from sklearn.metrics import average_precision_score, roc_auc_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
warnings.filterwarnings("ignore")
SEED = 42
N_FOLDS = 5
OUTREACH_SHARE = 0.20
SEARCH_MAX_ROWS = 60000
K_RANGE, MIN_GROUP_SHARE, SIL_SAMPLE, GMM_FIT_ROWS = range(3, 8), 0.03, 8000, 20000
TASKS_OBJ4 = {"Customer_Churn": "classification", "Customer_Satisfaction": "regression", "Customer_Segmentation": "clustering"}
CHURN_SIGNALS = ["recency_days", "n_bookings_6m", "bookings_trend_6m", "tier_rank"]
RATING_COLS = ["seat_comfort", "food_quality", "entertainment", "crew_service", "cleanliness", "punctuality_rating"]
BEHAVIOUR = ("recency", "n_bookings", "bookings_", "spend", "avg_fare", "max_fare", "ancillary", "pct_", "lead_days", "n_distinct", "tenure", "tier_rank",
   "disruption", "n_delayed", "n_flights_cancelled", "avg_overall_satisfaction", "avg_nps", "n_tickets", "n_cancelled", "age_years")
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR = os.path.join(_BASE, "aurelia_scaled"), os.path.join(_BASE, "aurelia_xy")
OUT_DIR = os.path.join(_BASE, "aurelia_models")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ4):
 print("scaled not in memory: loading from", SCALED_DIR)
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ4 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if not any(t in scaled for t in TASKS_OBJ4):
 raise RuntimeError("Customer tasks not found. Run steps 8 to 10 first.")
if "tasks" not in globals() or not any(t in tasks for t in TASKS_OBJ4):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ4 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
if "models" not in globals():
 models = {}
def hgb_clf():
 try:
  return HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")
 except TypeError:
  return HistGradientBoostingClassifier(random_state=SEED)
def candidates(kind, pos_weight=1.0):
 c = {}
 if kind == "classification":
  c["Logistic Regression"] = (LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1]})
  c["Random Forest"] = (RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"),
       {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]})
  c["Gradient Boosting"] = (hgb_clf(), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})
  try:
   from xgboost import XGBClassifier
   c["XGBoost"] = (XGBClassifier(random_state=SEED, n_jobs=-1, verbosity=0, eval_metric="logloss", scale_pos_weight=pos_weight),
       {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
  try:
   from lightgbm import LGBMClassifier
   c["LightGBM"] = (LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced"),
       {"n_estimators": [300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
 else:
  c["Ridge"] = (Ridge(), {"alpha": [0.1, 1, 10, 100]})
  c["Random Forest"] = (RandomForestRegressor(random_state=SEED, n_jobs=-1), {"n_estimators": [200], "max_depth": [8, 14], "min_samples_leaf": [5, 20]})
  c["Gradient Boosting"] = (HistGradientBoostingRegressor(random_state=SEED), {"max_iter": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [4, None]})
  try:
   from xgboost import XGBRegressor
   c["XGBoost"] = (XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0), {"n_estimators": [300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
  try:
   from lightgbm import LGBMRegressor
   c["LightGBM"] = (LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1), {"n_estimators": [300], "num_leaves": [15, 31], "learning_rate": [0.05, 0.1]})
  except Exception:
   pass
 return c
def recall_at_share(y, p, share=OUTREACH_SHARE):
 y, p = np.asarray(y), np.asarray(p)
 k = max(1, int(round(share * len(y))))
 top = np.argsort(-p, kind="stable")[:k]
 return float(y[top].sum() / y.sum()) if y.sum() else np.nan
def scorer_recall(est, X, y):
 return recall_at_share(y, est.predict_proba(X)[:, 1])
def rmse(y, p):
 return float(np.sqrt(mean_squared_error(y, p)))
def leakage_guard(Xs, ys, kind):
 uni = {}
 for c in Xs.columns:
  v = Xs[c]
  if v.nunique() > 1:
   uni[c] = abs(np.corrcoef(v.fillna(v.median()), ys)[0, 1]) if kind == "regression" else max(roc_auc_score(ys, v.fillna(v.median())), 1 - roc_auc_score(ys, v.fillna(v.median())))
 top = sorted(uni.items(), key=lambda kv: -kv[1])[:3]
 print("   strongest single features (" + ("|corr|" if kind == "regression" else "AUC") + "): " + ", ".join(f"{k} ({v:.2f})" for k, v in top))
 lim = 0.95 if kind == "classification" else 0.90
 bad = {k: round(v, 3) for k, v in uni.items() if v > lim}
 if bad:
  print(f"   !! LEAKAGE GUARD: {bad} almost determine the target on their own. Check they are known before the outcome.")
def churn_baselines(raw, y, folds):
 out = []
 ap = [average_precision_score(y.iloc[va], np.full(len(va), y.iloc[tr].mean()) + 1e-9 * np.arange(len(va))) for tr, va in folds]
 out.append(dict(model="Baseline: overall churn rate (no skill)", cv_primary=float(np.mean(ap)), cv_secondary=0.5, cv_extra=OUTREACH_SHARE, best_params="-", kind="baseline"))
 for c in CHURN_SIGNALS:
  if c in raw.columns and raw[c].nunique() > 1:
   a, u, r = [], [], []
   for tr, va in folds:
    med = raw[c].iloc[tr].median()
    sign = -1.0 if roc_auc_score(y.iloc[tr], raw[c].iloc[tr].fillna(med)) < 0.5 else 1.0
    sc = sign * raw[c].iloc[va].fillna(med).values
    a.append(average_precision_score(y.iloc[va], sc)); u.append(roc_auc_score(y.iloc[va], sc)); r.append(recall_at_share(y.iloc[va], sc))
   out.append(dict(model=f"Baseline: single signal ({c})", cv_primary=float(np.mean(a)), cv_secondary=float(np.mean(u)), cv_extra=float(np.mean(r)), best_params="-", kind="baseline"))
 return out
def sat_baselines(raw, y, folds):
 out = []
 r1 = [rmse(y.iloc[va], np.full(len(va), y.iloc[tr].mean())) for tr, va in folds]
 m1 = [mean_absolute_error(y.iloc[va], np.full(len(va), y.iloc[tr].mean())) for tr, va in folds]
 out.append(dict(model="Baseline: train average", cv_primary=float(np.mean(r1)), cv_secondary=float(np.mean(m1)), cv_extra=0.0, best_params="-", kind="baseline"))
 rc = [c for c in RATING_COLS if c in raw.columns]
 if len(rc) >= 2:
  avg = raw[rc].mean(axis=1)
  r2, m2, rr = [], [], []
  for tr, va in folds:
   fill = avg.iloc[tr].mean()
   lr = LinearRegression().fit(avg.iloc[tr].fillna(fill).values.reshape(-1, 1), y.iloc[tr])
   p = lr.predict(avg.iloc[va].fillna(fill).values.reshape(-1, 1))
   r2.append(rmse(y.iloc[va], p)); m2.append(mean_absolute_error(y.iloc[va], p))
   rr.append(1 - ((y.iloc[va] - p) ** 2).sum() / ((y.iloc[va] - y.iloc[va].mean()) ** 2).sum())
  out.append(dict(model="Baseline: average of own sub-ratings (straight line)", cv_primary=float(np.mean(r2)), cv_secondary=float(np.mean(m2)), cv_extra=float(np.mean(rr)), best_params="-", kind="baseline"))
 return out
all_cv = []
for task in ("Customer_Churn", "Customer_Satisfaction"):
 kind = TASKS_OBJ4[task]
 if task not in scaled:
  print(f"{task}: not found, skipped"); continue
 s = scaled[task]
 Xtr, ytr, meta = s["X_train"].copy(), s["y_train"].copy(), s["meta_train"]
 ytr = ytr.astype(int) if kind == "classification" else ytr.astype(float)
 raw = tasks[task]["X"].loc[Xtr.index] if task in tasks else pd.DataFrame(index=Xtr.index)
 if len(Xtr) > SEARCH_MAX_ROWS:
  keep = np.sort(np.random.default_rng(SEED).choice(len(Xtr), SEARCH_MAX_ROWS, replace=False))
 else:
  keep = np.arange(len(Xtr))
 Xs, ys, rs = Xtr.iloc[keep], ytr.iloc[keep], raw.iloc[keep]
 if kind == "classification":
  folds, fold_kind = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(ys)), ys)), "stratified"
 elif "customer_id" in meta.columns:
  g = meta["customer_id"].iloc[keep].astype(str).values
  folds, fold_kind = list(GroupKFold(N_FOLDS).split(Xs, ys, g)), "customer-grouped"
 else:
  folds, fold_kind = list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(ys)))), "random"
 pos = f", {100 * ytr.mean():.1f}% churned" if kind == "classification" else f", average score {ytr.mean():.2f} (spread {ytr.std():.2f})"
 print(f"\n=== {task} ({kind}): {len(Xtr):,} train rows{pos}, {Xtr.shape[1]} features | search on {len(Xs):,} rows, {len(folds)} {fold_kind} folds ===")
 leakage_guard(Xs, ys, kind)
 rows = churn_baselines(rs, ys, folds) if kind == "classification" else sat_baselines(rs, ys, folds)
 fitted = {}
 pw = float((len(ys) - ys.sum()) / max(ys.sum(), 1)) if kind == "classification" else 1.0
 for name, (est, grid) in candidates(kind, pw).items():
  t0 = time.time()
  if kind == "classification":
   scoring, refit = {"ap": "average_precision", "auc": "roc_auc", "rec": scorer_recall}, "ap"
  else:
   scoring, refit = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}, "rmse"
  gs = GridSearchCV(est, grid, cv=folds, scoring=scoring, refit=False, n_jobs=1, error_score="raise")
  gs.fit(Xs, ys)
  i = int(np.argmax(gs.cv_results_[f"mean_test_{refit}"]))
  params = gs.cv_results_["params"][i]
  fitted[name] = est.__class__(**{**est.get_params(), **params}).fit(Xtr, ytr)
  res = gs.cv_results_
  if kind == "classification":
   row = dict(model=name, cv_primary=float(res["mean_test_ap"][i]), cv_secondary=float(res["mean_test_auc"][i]), cv_extra=float(res["mean_test_rec"][i]))
  else:
   row = dict(model=name, cv_primary=-float(res["mean_test_rmse"][i]), cv_secondary=-float(res["mean_test_mae"][i]), cv_extra=float(res["mean_test_r2"][i]))
  row.update(best_params=params, kind="model")
  rows.append(row)
  print(f"   {name:<20} " + (f"PR-AUC {row['cv_primary']:.4f} | ROC-AUC {row['cv_secondary']:.4f} | recall in top {OUTREACH_SHARE:.0%} {row['cv_extra']:.1%}"
        if kind == "classification" else f"RMSE {row['cv_primary']:.4f} | MAE {row['cv_secondary']:.4f} | R2 {row['cv_extra']:.3f}") + f" | {time.time() - t0:4.0f}s")
 cv = pd.DataFrame(rows).sort_values("cv_primary", ascending=(kind == "regression")).reset_index(drop=True)
 cv.insert(0, "task", task)
 cv["primary_metric"] = "PR-AUC (higher is better)" if kind == "classification" else "RMSE (lower is better)"
 cv["secondary_metric"] = "ROC-AUC" if kind == "classification" else "MAE"
 cv["extra_metric"] = f"recall in top {OUTREACH_SHARE:.0%}" if kind == "classification" else "R2"
 best_name = cv.loc[cv["kind"] == "model", "model"].iloc[0]
 b = cv.loc[cv["model"] == best_name].iloc[0]
 bb = cv[cv["kind"] == "baseline"]
 if len(bb):
  if kind == "classification":
   l = bb.sort_values("cv_primary", ascending=False).iloc[0]
   print(f"   -> winner: {best_name} | reaches {b['cv_extra']:.0%} of churners in the top {OUTREACH_SHARE:.0%} vs {l['cv_extra']:.0%} for the best simple signal ({l['model'].split('(')[-1].rstrip(')')}); PR-AUC {b['cv_primary']:.3f} vs {l['cv_primary']:.3f}")
  else:
   l = bb.sort_values("cv_primary").iloc[0]
   print(f"   -> winner: {best_name} | RMSE {b['cv_primary']:.3f} vs {l['cv_primary']:.3f} for the best baseline ({100 * (1 - b['cv_primary'] / l['cv_primary']):+.0f}% error change, positive = better); R2 {b['cv_extra']:.2f}")
 models[task] = dict(best_name=best_name, best_model=fitted[best_name], candidates=fitted, cv_table=cv, features=Xtr.columns.tolist(), target=task, kind=kind)
 joblib.dump(dict(model=fitted[best_name], name=best_name, features=Xtr.columns.tolist(), target=task, kind=kind), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump(fitted, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 all_cv.append(cv)
seg_scores = pd.DataFrame()
task = "Customer_Segmentation"
if task in scaled:
 s = scaled[task]
 Xtr = s["X_train"]
 cols = [c for c in Xtr.columns if any(k in c.lower() for k in BEHAVIOUR) and not c.lower().startswith("missingindicator_")]
 cols = [c for c in cols if Xtr[c].std() > 0]
 if len(cols) < 5:
  cols = [c for c in Xtr.columns if not c.lower().startswith("missingindicator_") and Xtr[c].std() > 0]
 Z = Xtr[cols]
 rng = np.random.default_rng(SEED)
 sil_ix = rng.choice(len(Z), min(SIL_SAMPLE, len(Z)), replace=False)
 gmm_ix = rng.choice(len(Z), min(GMM_FIT_ROWS, len(Z)), replace=False)
 print(f"\n=== {task} (clustering): {len(Z):,} train customers, {len(cols)} behaviour columns, trying 3 to 7 groups ===")
 rows, fitted = [], {}
 for algo in ("K-Means", "Gaussian Mixture"):
  for k in K_RANGE:
   t0 = time.time()
   if algo == "K-Means":
    mdl = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
   else:
    mdl = GaussianMixture(n_components=k, covariance_type="diag", random_state=SEED, n_init=2).fit(Z.iloc[gmm_ix])
   lab = mdl.predict(Z.iloc[sil_ix])
   sizes = pd.Series(mdl.predict(Z)).value_counts(normalize=True)
   sil = silhouette_score(Z.iloc[sil_ix], lab) if len(np.unique(lab)) > 1 else np.nan
   db = davies_bouldin_score(Z.iloc[sil_ix], lab) if len(np.unique(lab)) > 1 else np.nan
   rows.append(dict(algorithm=algo, k=k, silhouette=float(sil), davies_bouldin=float(db), smallest_group_pct=float(100 * sizes.min()),
       largest_group_pct=float(100 * sizes.max()), ok=bool(sizes.min() >= MIN_GROUP_SHARE and len(sizes) == k)))
   fitted[(algo, k)] = mdl
 seg_scores = pd.DataFrame(rows)
 seg_scores.insert(0, "task", task)
 pool = seg_scores[seg_scores["ok"]]
 pool = pool if len(pool) else seg_scores
 win = pool.sort_values("silhouette", ascending=False).iloc[0]
 wk, walgo = int(win["k"]), win["algorithm"]
 print(seg_scores[["algorithm", "k", "silhouette", "davies_bouldin", "smallest_group_pct", "largest_group_pct", "ok"]].round(3).to_string(index=False))
 half = rng.permutation(len(Z)); a, b_ = half[:len(Z) // 2], half[len(Z) // 2:]
 probe = Z.iloc[sil_ix]
 if walgo == "K-Means":
  m1, m2 = KMeans(wk, n_init=10, random_state=1).fit(Z.iloc[a]), KMeans(wk, n_init=10, random_state=2).fit(Z.iloc[b_])
 else:
  m1 = GaussianMixture(wk, covariance_type="diag", random_state=1).fit(Z.iloc[a[:GMM_FIT_ROWS]]); m2 = GaussianMixture(wk, covariance_type="diag", random_state=2).fit(Z.iloc[b_[:GMM_FIT_ROWS]])
 ari = float(adjusted_rand_score(m1.predict(probe), m2.predict(probe)))
 best = fitted[(walgo, wk)]
 train_labels = pd.Series(best.predict(Z), index=Z.index, name="segment")
 print(f"   -> winner: {walgo} with {wk} groups | silhouette {win['silhouette']:.3f} | stability (ARI) {ari:.2f}" + ("" if ari >= 0.6 else "  (below 0.6: the groups move when the data changes, treat them as a rough guide)"))
 print("   group sizes (train):", ", ".join(f"group {i}: {100 * v:.0f}%" for i, v in train_labels.value_counts(normalize=True).sort_index().items()))
 models[task] = dict(best_name=f"{walgo} ({wk} groups)", best_model=best, candidates={f"{a_} k={k_}": m_ for (a_, k_), m_ in fitted.items()}, features=cols, target=None,
      kind="clustering", k=wk, silhouette=float(win["silhouette"]), stability_ari=ari, train_segments=train_labels, k_scores=seg_scores)
 joblib.dump(dict(model=best, name=f"{walgo} ({wk} groups)", features=cols, target=None, kind="clustering", k=wk), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump({f"{a_} k={k_}": m_ for (a_, k_), m_ in fitted.items()}, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 seg_scores.to_csv(os.path.join(OUT_DIR, "obj4_segmentation_k_scores.csv"), index=False)
else:
 print(f"\n{task}: not found, skipped")
cv_all = pd.concat(all_cv, ignore_index=True) if all_cv else pd.DataFrame()
cv_all.to_csv(os.path.join(OUT_DIR, "obj4_cv_results.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
try:
 from IPython.display import display
 display(cv_all)
except Exception:
 print(cv_all.to_string(index=False))
```

#### Objective 5: route expansion

```python
import os, time, warnings
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold, ParameterGrid
from sklearn.metrics import mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")
SEED = 42
N_SPLITS, N_REPEATS = 5, 3
TASKS_OBJ5 = ["Route_Margin", "Route_Incident"]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR = os.path.join(_BASE, "aurelia_scaled"), os.path.join(_BASE, "aurelia_xy")
OUT_DIR = os.path.join(_BASE, "aurelia_models")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ5):
 print("scaled not in memory: loading from", SCALED_DIR)
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ5 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if not any(t in scaled for t in TASKS_OBJ5):
 raise RuntimeError("Route tasks not found. Run steps 8 to 10 first.")
if "tasks" not in globals() or not any(t in tasks for t in TASKS_OBJ5):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ5 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
if "models" not in globals():
 models = {}
def candidates():
 return {"Ridge": (Ridge(), {"alpha": [0.1, 1, 10, 100, 1000]}),
   "Elastic Net": (ElasticNet(max_iter=20000, random_state=SEED), {"alpha": [0.001, 0.01, 0.1, 1], "l1_ratio": [0.2, 0.5, 0.8]}),
   "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1), {"n_estimators": [300], "max_depth": [3, 5, None], "min_samples_leaf": [2, 5]}),
   "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED), {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3], "subsample": [0.8]})}
def fit_w(est, X, y, w):
 try:
  return est.fit(X, y, sample_weight=w) if w is not None else est.fit(X, y)
 except TypeError:
  return est.fit(X, y)
def scores(y, p):
 y, p = np.asarray(y, float), np.asarray(p, float)
 ss = ((y - y.mean()) ** 2).sum()
 rho = spearmanr(y, p)[0] if len(y) > 2 and np.std(p) > 0 else np.nan
 return np.sqrt(mean_squared_error(y, p)), mean_absolute_error(y, p), (1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan), rho
def summarise(fold_scores):
 a = np.array(fold_scores, float)
 return dict(cv_primary=float(np.nanmean(a[:, 0])), cv_primary_sd=float(np.nanstd(a[:, 0])), cv_secondary=float(np.nanmean(a[:, 1])),
    cv_extra=float(np.nanmean(a[:, 2])), cv_rank_corr=float(np.nanmean(a[:, 3])))
all_cv = []
for task in TASKS_OBJ5:
 if task not in scaled:
  print(f"{task}: not found, skipped"); continue
 s = scaled[task]
 Xtr, ytr = s["X_train"].copy(), s["y_train"].astype(float).copy()
 w = s.get("w_train")
 w = None if w is None else pd.Series(w, index=Xtr.index).astype(float).fillna(1.0)
 raw = tasks[task]["X"].loc[Xtr.index] if task in tasks else pd.DataFrame(index=Xtr.index)
 folds = list(RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(Xtr))
 print(f"\n=== {task} (regression): {len(Xtr):,} train routes, {Xtr.shape[1]} features, target mean {ytr.mean():.4f} (spread {ytr.std():.4f}) | "
  f"{N_SPLITS}-fold x {N_REPEATS} repeats = {len(folds)} splits, flight-weighted fit: {'yes' if w is not None else 'no'} ===")
 if len(Xtr) < 40:
  print("   !! fewer than 40 training routes: treat every number below as indicative only")
 cc = Xtr.apply(lambda c: abs(np.corrcoef(c.fillna(c.median()), ytr)[0, 1]) if c.nunique() > 1 else 0.0)
 top = cc.sort_values(ascending=False).head(3)
 print("   strongest single features (|corr|): " + ", ".join(f"{k} ({v:.2f})" for k, v in top.items()))
 if (cc > 0.90).any():
  print(f"   !! LEAKAGE GUARD: {cc[cc > 0.90].round(3).to_dict()} almost equal the target. Check they are known before the outcome.")
 rows = []
 fs = [scores(ytr.iloc[va], np.full(len(va), ytr.iloc[tr].mean())) for tr, va in folds]
 rows.append(dict(model="Baseline: train average", best_params="-", kind="baseline", **summarise(fs)))
 best_feat = cc.sort_values(ascending=False).index[0]
 fs = []
 for tr, va in folds:
  lr = LinearRegression().fit(Xtr[[best_feat]].iloc[tr].fillna(0), ytr.iloc[tr])
  fs.append(scores(ytr.iloc[va], lr.predict(Xtr[[best_feat]].iloc[va].fillna(0))))
 rows.append(dict(model=f"Baseline: best single feature ({best_feat})", best_params="-", kind="baseline", **summarise(fs)))
 fitted = {}
 for name, (est, grid) in candidates().items():
  t0 = time.time()
  best = None
  for params in ParameterGrid(grid):
   fs = []
   for tr, va in folds:
    m_ = est.__class__(**{**est.get_params(), **params})
    fit_w(m_, Xtr.iloc[tr], ytr.iloc[tr], None if w is None else w.iloc[tr].values)
    fs.append(scores(ytr.iloc[va], m_.predict(Xtr.iloc[va])))
   sm = summarise(fs)
   if best is None or sm["cv_primary"] < best[0]["cv_primary"]:
    best = (sm, params)
  sm, params = best
  fitted[name] = fit_w(est.__class__(**{**est.get_params(), **params}), Xtr, ytr, None if w is None else w.values)
  rows.append(dict(model=name, best_params=params, kind="model", **sm))
  print(f"   {name:<20} RMSE {sm['cv_primary']:.4f} (+/- {sm['cv_primary_sd']:.4f}) | MAE {sm['cv_secondary']:.4f} | R2 {sm['cv_extra']:6.3f} | rank corr {sm['cv_rank_corr']:5.2f} | {time.time() - t0:4.0f}s")
 cv = pd.DataFrame(rows).sort_values("cv_primary").reset_index(drop=True)
 cv.insert(0, "task", task)
 cv["primary_metric"] = "RMSE (lower is better)"; cv["secondary_metric"] = "MAE"; cv["extra_metric"] = "R2"
 best_name = cv.loc[cv["kind"] == "model", "model"].iloc[0]
 b = cv.loc[cv["model"] == best_name].iloc[0]
 l = cv[cv["kind"] == "baseline"].sort_values("cv_primary").iloc[0]
 gain = 100 * (1 - b["cv_primary"] / l["cv_primary"])
 verdict = "clearly better" if gain >= 10 and b["cv_primary"] + b["cv_primary_sd"] < l["cv_primary"] else "only slightly better (inside the noise)" if gain > 0 else "NOT better"
 print(f"   -> winner: {best_name} | RMSE {b['cv_primary']:.4f} vs {l['cv_primary']:.4f} for the best baseline ({gain:+.0f}%, {verdict}); R2 {b['cv_extra']:.2f}; rank corr {b['cv_rank_corr']:.2f}")
 models[task] = dict(best_name=best_name, best_model=fitted[best_name], candidates=fitted, cv_table=cv, features=Xtr.columns.tolist(), target=task, kind="regression")
 joblib.dump(dict(model=fitted[best_name], name=best_name, features=Xtr.columns.tolist(), target=task, kind="regression"), os.path.join(OUT_DIR, f"{task}_best.joblib"))
 joblib.dump(fitted, os.path.join(OUT_DIR, f"{task}_all_models.joblib"))
 all_cv.append(cv)
cv_all = pd.concat(all_cv, ignore_index=True) if all_cv else pd.DataFrame()
cv_all.to_csv(os.path.join(OUT_DIR, "obj5_cv_results.csv"), index=False)
print(f"\nSaved to {OUT_DIR}")
print("Next: step 12 scores the unserved airports (Route_Candidates_Score) with these two models.")
try:
 from IPython.display import display
 display(cv_all)
except Exception:
 print(cv_all.to_string(index=False))
```

---

## 15. Predict X_test

Scripts: `python/12_predict_x_test_obj1..5_*.py`. Each script loads the saved models and predicts the test set only.

- Fraud and churn: a probability for every record, plus a **risk band** (High, Medium, Low).
- Satisfaction and margin: a predicted score.
- Segmentation: a segment for each customer.
- Route candidates: scored with the route model into an expansion ranking.
- No scores are calculated here. Predictions are saved and written to `bi_obj*_predictions` tables for Power BI.

### Charts

<img width="1934" height="1180" alt="obj1_test_predictions" src="https://github.com/user-attachments/assets/1258b66f-f3f7-4e53-b65b-b83f38d65651" />

<img width="2404" height="610" alt="obj2_test_predictions" src="https://github.com/user-attachments/assets/fc980214-5125-441f-9bfc-1461947543b2" />

<img width="1598" height="610" alt="obj3_test_predictions" src="https://github.com/user-attachments/assets/231ae7cd-9b73-4686-ad63-d632e6eae644" />

<img width="2402" height="610" alt="obj4_test_predictions" src="https://github.com/user-attachments/assets/cdf864a8-5d99-4f7e-9510-9cd6fed1d78c" />
</p>

<img width="1597" height="610" alt="obj5_test_predictions" src="https://github.com/user-attachments/assets/2fc20df3-2264-4c67-ab15-54bdea2bd708" />

<img width="1400" height="1000" alt="obj5_expansion_ranking" src="https://github.com/user-attachments/assets/5f27dba6-8e7b-4ce5-9c3f-7ae276cd1d05" />
</p>

### Code: predict x_test (Python)

#### Objective 1: sales and channel demand

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ1 = ["Demand_Tickets", "Demand_Revenue"]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, ABT_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_abt"))
MODEL_DIR = os.path.join(_BASE, "aurelia_models")
OUT_DIR   = os.path.join(_BASE, "aurelia_predictions")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ1):
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ1}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ1):
 models = {}
 for t in TASKS_OBJ1:
  best = joblib.load(os.path.join(MODEL_DIR, f"{t}_best.joblib"))
  models[t] = dict(best_name=best["name"], best_model=best["model"], features=best["features"],
      candidates=joblib.load(os.path.join(MODEL_DIR, f"{t}_all_models.joblib")))
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ1 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
def channel_labels(index, X_raw):
 """Channel name per test row: from the ABT table when available, else rebuilt from the one-hot columns."""
 src = None
 if "abt_data" in globals() and "Channel_Demand" in abt_data:
  src = abt_data["Channel_Demand"]
 elif os.path.exists(os.path.join(ABT_DIR, "Channel_Demand.pkl")):
  src = pd.read_pickle(os.path.join(ABT_DIR, "Channel_Demand.pkl"))
 if src is not None and "channel" in src.columns:
  return src.loc[index, "channel"].astype(str).values
 oh = [c for c in X_raw.columns if c.startswith("channel__")]
 if not oh:
  return np.array(["(unknown)"] * len(index))
 names = np.array([c.split("__", 1)[1] for c in oh] + ["(baseline channel)"])
 arr = X_raw[oh].values
 return names[np.where(arr.sum(axis=1) > 0, arr.argmax(axis=1), len(oh))]
preds = {}
for task in TASKS_OBJ1:
 if task not in scaled or task not in models:
  print(f"{task}: missing, skipped"); continue
 s, m = scaled[task], models[task]
 Xte, yte, meta = s["X_test"], s["y_test"], s["meta_test"]
 feats = m["features"] if "features" in m else Xte.columns.tolist()
 Xte = Xte[feats]
 mcol = next((c for c in meta.columns if "month" in c.lower() or "date" in c.lower()), None)
 raw = tasks[task]["X"].loc[Xte.index] if task in tasks else pd.DataFrame(index=Xte.index)
 out = pd.DataFrame({"month_start": pd.to_datetime(meta[mcol]).values if mcol else np.arange(len(Xte)),
      "channel": channel_labels(Xte.index, raw), "actual": yte.values}, index=Xte.index)
 out["predicted"] = np.clip(m["best_model"].predict(Xte), 0, None)
 out["model"] = m["best_name"]
 for name, mod in m["candidates"].items():
  out[f"pred_{name.lower().replace(' ', '_')}"] = np.clip(mod.predict(Xte), 0, None)
 lag1, lag12 = ("tickets_lag1", "tickets_lag12") if task == "Demand_Tickets" else ("revenue_lag1", "revenue_lag12")
 out["baseline_last_month"]      = raw[lag1].values  if lag1 in raw.columns else np.nan
 out["baseline_same_month_ly"]   = raw[lag12].values if lag12 in raw.columns else np.nan
 out.insert(0, "task", task)
 out = out.sort_values(["month_start", "channel"]).reset_index()
 out = out.rename(columns={"index": "row_id"}) if "index" in out.columns else out
 preds[task] = out
 out.to_csv(os.path.join(OUT_DIR, f"obj1_{task}_test_predictions.csv"), index=False)
 print(f"{task:<16} {len(out):>5} test rows | {out['month_start'].min():%Y-%m} to {out['month_start'].max():%Y-%m} | "
  f"winner: {m['best_name']} | predictions in {os.path.join(OUT_DIR, f'obj1_{task}_test_predictions.csv')}")
if preds:
 fig, axes = plt.subplots(len(preds), 2, figsize=(15, 4.6 * len(preds)), squeeze=False)
 for r, (task, d) in enumerate(preds.items()):
  tot = d.groupby("month_start")[["actual", "predicted"]].sum()
  ax = axes[r][0]
  ax.plot(tot.index, tot["actual"], marker="o", label="Actual")
  ax.plot(tot.index, tot["predicted"], marker="s", ls="--", label=f"Predicted ({d['model'].iloc[0]})")
  ax.set_title(f"{task}: all channels, test months"); ax.legend(); ax.tick_params(axis="x", rotation=30)
  ax = axes[r][1]
  by = d.groupby("channel")[["actual", "predicted"]].sum().sort_values("actual")
  pos = np.arange(len(by)); w = 0.4
  ax.barh(pos - w / 2, by["actual"], w, label="Actual"); ax.barh(pos + w / 2, by["predicted"], w, label="Predicted")
  ax.set_yticks(pos); ax.set_yticklabels(by.index); ax.set_title(f"{task}: total by channel over the test months"); ax.legend()
 fig.tight_layout()
 _p = os.path.join(OUT_DIR, "obj1_test_predictions.png")
 fig.savefig(_p, dpi=130, bbox_inches="tight")
 plt.close(fig)
 try:
  from IPython.display import display, Image
  display(Image(filename=_p))
 except Exception:
  print("chart saved to", _p)
 try:
  from IPython.display import display
  for task, d in preds.items():
   print(f"\n{task}: first test rows")
   display(d.drop(columns=["task"]).head(12))
 except Exception:
  pass
if WRITE_BI and preds:
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] +
   [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor()
  cur.execute("IF OBJECT_ID('dbo.bi_obj1_predictions') IS NOT NULL DROP TABLE dbo.bi_obj1_predictions")
  cur.execute("""CREATE TABLE dbo.bi_obj1_predictions(task NVARCHAR(40), month_start DATE, channel NVARCHAR(60), actual FLOAT, predicted FLOAT,
                       model NVARCHAR(40), baseline_last_month FLOAT, baseline_same_month_ly FLOAT)""")
  rows = []
  for d in preds.values():
   for r in d.itertuples(index=False):
    f = lambda v: None if pd.isna(v) else float(v)
    rows.append((r.task, pd.Timestamp(r.month_start).date(), str(r.channel), f(r.actual), f(r.predicted), r.model,
       f(r.baseline_last_month), f(r.baseline_same_month_ly)))
  cur.fast_executemany = True
  cur.executemany("INSERT INTO dbo.bi_obj1_predictions VALUES (?,?,?,?,?,?,?,?)", rows)
  conn.commit(); conn.close()
  print(f"\nWrote {len(rows):,} rows to dbo.bi_obj1_predictions (for Power BI)")
 except Exception as e:
  print("\n(could not write dbo.bi_obj1_predictions:", str(e)[:150], ")")
```

#### Objective 2: operational safety and profit margin

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ2 = {"Flight_Delay": ("classification", "route_delay_rate_prior"),
   "Flight_Incident": ("classification", "route_incident_rate_prior"),
   "Flight_Margin": ("regression", None)}
HIGH_SHARE, MEDIUM_SHARE = 0.10, 0.20
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_predictions")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ2):
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ2):
 models = {}
 for t in TASKS_OBJ2:
  b = joblib.load(os.path.join(MODEL_DIR, f"{t}_best.joblib"))
  models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"],
      candidates=joblib.load(os.path.join(MODEL_DIR, f"{t}_all_models.joblib")))
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
if "preds" not in globals():
 preds = {}
def score_of(model, X, kind):
 if kind == "classification":
  return model.predict_proba(X)[:, 1]
 return model.predict(X)
def risk_bands(score):
 """High = top 10% scores, Medium = next 20%, Low = rest. Ranking only, no labels."""
 r = pd.Series(score).rank(pct=True, ascending=False, method="first").values
 return np.where(r <= HIGH_SHARE, "High", np.where(r <= HIGH_SHARE + MEDIUM_SHARE, "Medium", "Low"))
for task, (kind, rule_col) in TASKS_OBJ2.items():
 if task not in scaled or task not in models:
  print(f"{task}: missing, skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte, meta = s["X_test"][feats], s["y_test"], s["meta_test"]
 raw = tasks[task]["X"].loc[Xte.index] if task in tasks else pd.DataFrame(index=Xte.index)
 out = meta.copy()
 out.insert(0, "task", task)
 out["actual"] = yte.values
 out["predicted"] = score_of(m["best_model"], Xte, kind)
 out["model"] = m["best_name"]
 if kind == "classification":
  out["predicted_class"] = (out["predicted"] >= 0.5).astype(int)
  out["risk_band"] = risk_bands(out["predicted"].values)
 else:
  out["predicted_loss_flag"] = (out["predicted"] < 0).astype(int)
  out["risk_band"] = risk_bands(-out["predicted"].values)
 for name, mod in m["candidates"].items():
  if name != m["best_name"]:
   out[f"pred_{name.lower().replace(' ', '_')}"] = score_of(mod, Xte, kind)
 if rule_col and rule_col in raw.columns:
  out["baseline_route_history"] = raw[rule_col].values
 if kind == "regression":
  out["baseline_train_mean"] = float(s["y_train"].mean())
 preds[task] = out
 p = os.path.join(OUT_DIR, f"obj2_{task}_test_predictions.csv")
 out.to_csv(p, index=False)
 extra = (f" | {100 * out['predicted_class'].mean():.1f}% flagged at 0.5, {int(out['actual'].sum())} actual positives" if kind == "classification"
   else f" | predicted loss-making: {int(out['predicted_loss_flag'].sum())}")
 print(f"{task:<16} {len(out):>7,} test flights | winner: {m['best_name']}{extra}")
done = [t for t in TASKS_OBJ2 if t in preds]
if done:
 fig, axes = plt.subplots(1, len(done), figsize=(6.2 * len(done), 4.8), squeeze=False)
 for ax, t in zip(axes[0], done):
  d = preds[t]
  if TASKS_OBJ2[t][0] == "classification":
   bins = np.linspace(0, 1, 26)
   ax.hist(d.loc[d["actual"] == 0, "predicted"], bins=bins, alpha=.65, label="actually no", color="#4f81bd")
   ax.hist(d.loc[d["actual"] == 1, "predicted"], bins=bins, alpha=.75, label="actually yes", color="#c0504d")
   ax.set_yscale("log"); ax.set_xlabel("predicted probability"); ax.set_ylabel("flights (log scale)"); ax.legend()
   ax.set_title(f"{t}: scores for each real outcome")
  else:
   ax.scatter(d["actual"], d["predicted"], s=6, alpha=.35, color="#4f81bd")
   lim = [min(d["actual"].min(), d["predicted"].min()), max(d["actual"].max(), d["predicted"].max())]
   ax.plot(lim, lim, color="#c0504d", ls="--"); ax.set_xlabel("actual margin"); ax.set_ylabel("predicted margin")
   ax.set_title(f"{t}: predicted vs actual (dashed = perfect)")
 fig.tight_layout()
 _p = os.path.join(OUT_DIR, "obj2_test_predictions.png")
 fig.savefig(_p, dpi=130, bbox_inches="tight"); plt.close(fig)
 try:
  from IPython.display import display, Image
  display(Image(filename=_p))
  for t in done:
   print(f"\n{t}: first test flights")
   display(preds[t].drop(columns=["task"]).head(8))
 except Exception:
  print("chart saved to", _p)
if WRITE_BI and done:
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor()
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_predictions') IS NOT NULL DROP TABLE dbo.bi_obj2_predictions")
  cur.execute("""CREATE TABLE dbo.bi_obj2_predictions(task NVARCHAR(40), flight_id NVARCHAR(60), route_id NVARCHAR(60), aircraft_id NVARCHAR(60),
                       scheduled_departure DATETIME2, actual FLOAT, predicted FLOAT, risk_band NVARCHAR(10), model NVARCHAR(40), baseline FLOAT)""")
  f = lambda v: None if pd.isna(v) else float(v)
  g = lambda d, c: str(d[c]) if c in d and pd.notna(d[c]) else None
  rows = []
  for t in done:
   d = preds[t]
   base = d["baseline_route_history"] if "baseline_route_history" in d else (d["baseline_train_mean"] if "baseline_train_mean" in d else pd.Series(np.nan, index=d.index))
   for i, r in enumerate(d.to_dict("records")):
    dep = pd.to_datetime(r.get("scheduled_departure")) if r.get("scheduled_departure") is not None else None
    rows.append((t, g(r, "flight_id"), g(r, "route_id"), g(r, "aircraft_id"), None if dep is None or pd.isna(dep) else dep.to_pydatetime(),
       f(r["actual"]), f(r["predicted"]), r["risk_band"], r["model"], f(base.iloc[i])))
  cur.fast_executemany = True
  cur.executemany("INSERT INTO dbo.bi_obj2_predictions VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
  conn.commit(); conn.close()
  print(f"\nWrote {len(rows):,} rows to dbo.bi_obj2_predictions (for Power BI)")
 except Exception as e:
  print("\n(could not write dbo.bi_obj2_predictions:", str(e)[:150], ")")
```

#### Objective 3: booking and account fraud

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ3 = {"Booking_Fraud": "Booking_Fraud", "Redemption_Fraud": "Redemption_Fraud"}
HIGH_SHARE, MEDIUM_SHARE = 0.05, 0.15
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, ENC_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_encoded", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_predictions")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ3):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ3 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ3):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ3:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"],
       candidates=joblib.load(os.path.join(MODEL_DIR, f"{t}_all_models.joblib")))
if "preds" not in globals():
 preds = {}
def legacy_frame(abt_name):
 """The legacy rule-engine columns (baseline_*) from the encoded table; they were never used as model inputs."""
 src = None
 if "enc_data" in globals() and abt_name in enc_data:
  src = enc_data[abt_name]
 elif os.path.exists(os.path.join(ENC_DIR, f"{abt_name}.pkl")):
  src = pd.read_pickle(os.path.join(ENC_DIR, f"{abt_name}.pkl"))
 if src is None:
  return pd.DataFrame()
 return src[[c for c in src.columns if c.startswith("baseline_")]]
def legacy_risk(leg_tr, y_tr, leg_te):
 """One risk score from the legacy columns. Numeric score: used as is (sign flipped if a lower score means riskier, judged on TRAIN).
    Text action: replaced by its fraud rate in TRAIN. Returns (score for the test rows, name of the column used)."""
 best, best_name = None, None
 for c in leg_tr.columns:
  a, b = leg_tr[c], leg_te[c]
  if pd.api.types.is_numeric_dtype(a):
   med = a.median()
   sign = -1.0 if a.fillna(med).nunique() > 1 and roc_auc_score(y_tr, a.fillna(med)) < 0.5 else 1.0
   score = sign * b.fillna(med).values
   if best is None or best_name.startswith("baseline_rule_action"):
    best, best_name = score, c
  else:
   rate = y_tr.groupby(a.astype(str)).mean()
   score = b.astype(str).map(rate).fillna(y_tr.mean()).values
   if best is None:
    best, best_name = score, c
 return best, best_name
def risk_bands(score):
 """High = top 5% scores, Medium = next 15%, Low = rest. Ranking only, no labels."""
 r = pd.Series(score).rank(pct=True, ascending=False, method="first").values
 return np.where(r <= HIGH_SHARE, "High", np.where(r <= HIGH_SHARE + MEDIUM_SHARE, "Medium", "Low"))
for task, abt_name in TASKS_OBJ3.items():
 if task not in scaled or task not in models:
  print(f"{task}: missing (run step 11 for objective 3 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte, meta = s["X_test"][feats], s["y_test"].astype(int), s["meta_test"]
 out = meta.copy()
 out.insert(0, "task", task)
 out["actual"] = yte.values
 out["predicted"] = m["best_model"].predict_proba(Xte)[:, 1]
 out["model"] = m["best_name"]
 out["predicted_class"] = (out["predicted"] >= 0.5).astype(int)
 out["risk_band"] = risk_bands(out["predicted"].values)
 for name, mod in m["candidates"].items():
  if name != m["best_name"]:
   out[f"pred_{name.lower().replace(' ', '_')}"] = mod.predict_proba(Xte)[:, 1]
 leg = legacy_frame(abt_name)
 if len(leg) and set(Xte.index) <= set(leg.index) and set(s["X_train"].index) <= set(leg.index):
  sc, used = legacy_risk(leg.loc[s["X_train"].index], s["y_train"].astype(int), leg.loc[Xte.index])
  out["legacy_score"] = sc
  out["legacy_column_used"] = used
  for c in leg.columns:
   out[c] = leg.loc[Xte.index, c].values
 else:
  print(f"   ({task}: legacy rule-engine columns not found, so no legacy comparison column)")
 preds[task] = out
 out.to_csv(os.path.join(OUT_DIR, f"obj3_{task}_test_predictions.csv"), index=False)
 n_fraud = int(out["actual"].sum())
 high = out[out["risk_band"] == "High"]
 print(f"{task:<17} {len(out):>8,} test rows | winner: {m['best_name']} | {n_fraud:,} real fraud cases | "
  f"High band ({len(high):,} rows) holds {int(high['actual'].sum()):,} of them ({high['actual'].sum() / max(n_fraud, 1):.0%})")
done = [t for t in TASKS_OBJ3 if t in preds]
if done:
 fig, axes = plt.subplots(1, len(done), figsize=(6.2 * len(done), 4.8), squeeze=False)
 for ax, t in zip(axes[0], done):
  d = preds[t]
  bins = np.linspace(0, 1, 26)
  ax.hist(d.loc[d["actual"] == 0, "predicted"], bins=bins, alpha=.65, label="genuine", color="#4f81bd")
  ax.hist(d.loc[d["actual"] == 1, "predicted"], bins=bins, alpha=.80, label="fraud", color="#c0504d")
  ax.set_yscale("log"); ax.set_xlabel("predicted fraud probability"); ax.set_ylabel("test rows (log scale)"); ax.legend()
  ax.set_title(f"{t}: scores for each real outcome")
 fig.tight_layout()
 _p = os.path.join(OUT_DIR, "obj3_test_predictions.png")
 fig.savefig(_p, dpi=130, bbox_inches="tight"); plt.close(fig)
 try:
  from IPython.display import display, Image
  display(Image(filename=_p))
  for t in done:
   print(f"\n{t}: the 8 highest-scored test rows")
   display(preds[t].drop(columns=["task"]).sort_values("predicted", ascending=False).head(8))
 except Exception:
  print("chart saved to", _p)
if WRITE_BI and done:
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor()
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_predictions') IS NOT NULL DROP TABLE dbo.bi_obj3_predictions")
  cur.execute("""CREATE TABLE dbo.bi_obj3_predictions(task NVARCHAR(40), record_id NVARCHAR(60), customer_id NVARCHAR(60), event_ts DATETIME2,
                       actual FLOAT, predicted FLOAT, risk_band NVARCHAR(10), model NVARCHAR(40), legacy_score FLOAT)""")
  f = lambda v: None if v is None or pd.isna(v) else float(v)
  g = lambda d, c: str(d[c]) if c in d and pd.notna(d[c]) else None
  rows = []
  for t in done:
   for r in preds[t].to_dict("records"):
    ts = next((pd.to_datetime(r[c]) for c in ("booking_ts", "redemption_ts") if c in r and pd.notna(r[c])), None)
    rid = next((g(r, c) for c in ("booking_id", "redemption_id") if g(r, c) is not None), None)
    rows.append((t, rid, g(r, "customer_id"), None if ts is None else ts.to_pydatetime(),
       f(r["actual"]), f(r["predicted"]), r["risk_band"], r["model"], f(r.get("legacy_score"))))
  cur.fast_executemany = True
  cur.executemany("INSERT INTO dbo.bi_obj3_predictions VALUES (?,?,?,?,?,?,?,?,?)", rows)
  conn.commit(); conn.close()
  print(f"\nWrote {len(rows):,} rows to dbo.bi_obj3_predictions (for Power BI)")
 except Exception as e:
  print("\n(could not write dbo.bi_obj3_predictions:", str(e)[:150], ")")
```

#### Objective 4: churn and satisfaction

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ4 = {"Customer_Churn": "classification", "Customer_Satisfaction": "regression", "Customer_Segmentation": "clustering"}
HIGH_SHARE, MEDIUM_SHARE = 0.10, 0.20
SCORE_MIN, SCORE_MAX = 1.0, 10.0
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_predictions")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ4):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ4 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ4):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ4:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"], k=b.get("k"),
       candidates=joblib.load(os.path.join(MODEL_DIR, f"{t}_all_models.joblib")))
if "tasks" not in globals() or not any(t in tasks for t in TASKS_OBJ4):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ4 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
if "preds" not in globals():
 preds = {}
def risk_bands(score):
 """High = top 10% scores, Medium = next 20%, Low = rest. Ranking only, no labels."""
 r = pd.Series(score).rank(pct=True, ascending=False, method="first").values
 return np.where(r <= HIGH_SHARE, "High", np.where(r <= HIGH_SHARE + MEDIUM_SHARE, "Medium", "Low"))
def segment_of(raw_rows):
 """Behaviour group for any customers, using the segmentation model and ITS OWN scaler (fitted in step 10 on its train customers)."""
 s, m = scaled["Customer_Segmentation"], models["Customer_Segmentation"]
 ct = s["prep"]
 cols = list(ct.feature_names_in_)
 Xr = raw_rows.copy()
 for c in cols:
  if c not in Xr.columns:
   Xr[c] = np.nan
 Z = ct.transform(Xr[cols])
 if not isinstance(Z, pd.DataFrame):
  Z = pd.DataFrame(Z, columns=ct.get_feature_names_out(), index=Xr.index)
 return m["best_model"].predict(Z[m["features"]])
for task in ("Customer_Churn", "Customer_Satisfaction"):
 kind = TASKS_OBJ4[task]
 if task not in scaled or task not in models:
  print(f"{task}: missing (run step 11 for objective 4 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte, meta = s["X_test"][feats], s["y_test"], s["meta_test"]
 raw = tasks[task]["X"].loc[Xte.index] if task in tasks else pd.DataFrame(index=Xte.index)
 out = meta.copy()
 out.insert(0, "task", task)
 out["actual"] = yte.values
 out["model"] = m["best_name"]
 if kind == "classification":
  out["predicted"] = m["best_model"].predict_proba(Xte)[:, 1]
  out["predicted_class"] = (out["predicted"] >= 0.5).astype(int)
  out["risk_band"] = risk_bands(out["predicted"].values)
  for name, mod in m["candidates"].items():
   if name != m["best_name"]:
    out[f"pred_{name.lower().replace(' ', '_')}"] = mod.predict_proba(Xte)[:, 1]
  if "recency_days" in raw.columns:
   out["baseline_recency_days"] = raw["recency_days"].values
  if "Customer_Segmentation" in scaled and "Customer_Segmentation" in models and len(raw):
   try:
    out["segment"] = segment_of(raw)
   except Exception as e:
    print(f"   (segment for churn customers not added: {str(e)[:100]})")
  hi = out[out["risk_band"] == "High"]
  n_pos = int(out["actual"].sum())
  print(f"{task:<22} {len(out):>7,} test customers | winner: {m['best_name']} | {100 * out['actual'].mean():.1f}% actually churned | "
   f"High band ({len(hi):,}) holds {int(hi['actual'].sum()):,} of {n_pos:,} churners ({hi['actual'].sum() / max(n_pos, 1):.0%}), churn rate {100 * hi['actual'].mean():.0f}%")
 else:
  out["predicted"] = np.clip(m["best_model"].predict(Xte), SCORE_MIN, SCORE_MAX)
  out["risk_band"] = risk_bands(-out["predicted"].values)
  for name, mod in m["candidates"].items():
   if name != m["best_name"]:
    out[f"pred_{name.lower().replace(' ', '_')}"] = np.clip(mod.predict(Xte), SCORE_MIN, SCORE_MAX)
  out["baseline_train_mean"] = float(s["y_train"].mean())
  hi = out[out["risk_band"] == "High"]
  print(f"{task:<22} {len(out):>7,} test surveys   | winner: {m['best_name']} | average actual {out['actual'].mean():.2f}, predicted {out['predicted'].mean():.2f} | "
   f"High band ({len(hi):,}) averages {hi['actual'].mean():.2f} vs {out['actual'].mean():.2f} overall")
 preds[task] = out
 out.to_csv(os.path.join(OUT_DIR, f"obj4_{task}_test_predictions.csv"), index=False)
task = "Customer_Segmentation"
if task in scaled and task in models:
 s, m = scaled[task], models[task]
 Xte = s["X_test"][[c for c in m["features"]]]
 out = s["meta_test"].copy()
 out.insert(0, "task", task)
 out["segment"] = m["best_model"].predict(Xte)
 out["model"] = m["best_name"]
 preds[task] = out
 out.to_csv(os.path.join(OUT_DIR, f"obj4_{task}_test_predictions.csv"), index=False)
 tr_share = m["train_segments"].value_counts(normalize=True).sort_index() if "train_segments" in m else pd.Series(dtype=float)
 te_share = out["segment"].value_counts(normalize=True).sort_index()
 cmp_ = pd.DataFrame({"train_pct": 100 * tr_share, "test_pct": 100 * te_share}).fillna(0).round(1)
 cmp_.index.name = "segment"
 print(f"{task:<22} {len(out):>7,} test customers | {m['best_name']} | share of customers in each group, train vs test:")
 print(cmp_.to_string())
else:
 print(f"{task}: missing, skipped")
done = [t for t in TASKS_OBJ4 if t in preds]
if done:
 fig, axes = plt.subplots(1, len(done), figsize=(6.2 * len(done), 4.8), squeeze=False)
 for ax, t in zip(axes[0], done):
  d = preds[t]
  if t == "Customer_Churn":
   bins = np.linspace(0, 1, 26)
   ax.hist(d.loc[d["actual"] == 0, "predicted"], bins=bins, alpha=.65, label="stayed", color="#4f81bd")
   ax.hist(d.loc[d["actual"] == 1, "predicted"], bins=bins, alpha=.75, label="churned", color="#c0504d")
   ax.set_xlabel("predicted churn probability"); ax.set_ylabel("customers"); ax.legend(); ax.set_title("Customer_Churn: scores for each real outcome")
  elif t == "Customer_Satisfaction":
   ax.scatter(d["actual"] + np.random.default_rng(1).normal(0, .08, len(d)), d["predicted"], s=5, alpha=.25, color="#4f81bd")
   ax.plot([1, 10], [1, 10], color="#c0504d", ls="--"); ax.set_xlabel("actual score"); ax.set_ylabel("predicted score")
   ax.set_title("Customer_Satisfaction: predicted vs actual (dashed = perfect)")
  else:
   vc = d["segment"].value_counts().sort_index()
   ax.bar(vc.index.astype(str), vc.values, color="#4f81bd"); ax.set_xlabel("segment"); ax.set_ylabel("test customers")
   ax.set_title("Customer_Segmentation: customers per group")
 fig.tight_layout()
 _p = os.path.join(OUT_DIR, "obj4_test_predictions.png")
 fig.savefig(_p, dpi=130, bbox_inches="tight"); plt.close(fig)
 try:
  from IPython.display import display, Image
  display(Image(filename=_p))
  for t in done:
   print(f"\n{t}: first test rows")
   display(preds[t].drop(columns=["task"]).head(8))
 except Exception:
  print("chart saved to", _p)
if WRITE_BI and done:
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor()
  cur.execute("IF OBJECT_ID('dbo.bi_obj4_predictions') IS NOT NULL DROP TABLE dbo.bi_obj4_predictions")
  cur.execute("""CREATE TABLE dbo.bi_obj4_predictions(task NVARCHAR(40), customer_id NVARCHAR(60), record_id NVARCHAR(60), flight_id NVARCHAR(60),
                       actual FLOAT, predicted FLOAT, risk_band NVARCHAR(10), segment INT, model NVARCHAR(60), baseline FLOAT)""")
  f = lambda v: None if v is None or pd.isna(v) else float(v)
  g = lambda d, c: str(d[c]) if c in d and pd.notna(d[c]) else None
  rows = []
  for t in done:
   for r in preds[t].to_dict("records"):
    base = r.get("baseline_recency_days", r.get("baseline_train_mean"))
    seg = r.get("segment")
    rows.append((t, g(r, "customer_id"), g(r, "feedback_id"), g(r, "flight_id"), f(r.get("actual")), f(r.get("predicted")), r.get("risk_band"),
       None if seg is None or pd.isna(seg) else int(seg), r["model"], f(base)))
  cur.fast_executemany = True
  cur.executemany("INSERT INTO dbo.bi_obj4_predictions VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
  conn.commit(); conn.close()
  print(f"\nWrote {len(rows):,} rows to dbo.bi_obj4_predictions (for Power BI)")
 except Exception as e:
  print("\n(could not write dbo.bi_obj4_predictions:", str(e)[:150], ")")
```

#### Objective 5: route expansion

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ5 = ["Route_Margin", "Route_Incident"]
W_MARGIN, W_DEMAND, W_SAFETY = 0.50, 0.30, 0.20
LAUNCH_FIRST, NEXT_WAVE = 5, 10
OUTSIDE_RANGE_WARN = 3
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_predictions")
os.makedirs(OUT_DIR, exist_ok=True)
NEED = TASKS_OBJ5 + ["Route_Candidates_Score"]
if "scaled" not in globals() or not any(t in scaled for t in NEED):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in NEED if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ5):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ5:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"],
       candidates=joblib.load(os.path.join(MODEL_DIR, f"{t}_all_models.joblib")))
cv_path = os.path.join(MODEL_DIR, "obj5_cv_results.csv")
cv_all = pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame()
if "tasks" not in globals() or not any(t in tasks for t in NEED):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in NEED if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
if "preds" not in globals():
 preds = {}
def cv_rmse(task, name):
 if len(cv_all) and "task" in cv_all:
  h = cv_all[(cv_all["task"] == task) & (cv_all["model"] == name)]
  if len(h):
   return float(h["cv_primary"].iloc[0])
 if "cv_table" in models.get(task, {}):
  h = models[task]["cv_table"]
  h = h[h["model"] == name]
  if len(h):
   return float(h["cv_primary"].iloc[0])
 return np.nan
for task in TASKS_OBJ5:
 if task not in scaled or task not in models:
  print(f"{task}: missing (run step 11 for objective 5 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte, meta = s["X_test"][feats], s["y_test"].astype(float), s["meta_test"]
 out = meta.copy()
 out.insert(0, "task", task)
 out["actual"] = yte.values
 out["predicted"] = m["best_model"].predict(Xte)
 out["model"] = m["best_name"]
 for name, mod in m["candidates"].items():
  if name != m["best_name"]:
   out[f"pred_{name.lower().replace(' ', '_')}"] = mod.predict(Xte)
 out["baseline_train_mean"] = float(s["y_train"].mean())
 out["actual_rank"] = out["actual"].rank(ascending=False, method="first").astype(int)
 out["predicted_rank"] = out["predicted"].rank(ascending=False, method="first").astype(int)
 preds[task] = out
 out.to_csv(os.path.join(OUT_DIR, f"obj5_{task}_test_predictions.csv"), index=False)
 rho = out["actual"].corr(out["predicted"], method="spearman")
 print(f"{task:<15} {len(out):>3} test routes | winner: {m['best_name']} | average actual {out['actual'].mean():.4f}, predicted {out['predicted'].mean():.4f} | rank agreement {rho:+.2f}")
expansion, pairs = pd.DataFrame(), pd.DataFrame()
if "Route_Candidates_Score" in scaled and all(t in models for t in TASKS_OBJ5):
 sc = scaled["Route_Candidates_Score"]
 Zc, meta = sc["X_score"], sc["meta"].copy()
 pairs = meta.reset_index(drop=True).copy()
 for task in TASKS_OBJ5:
  m = models[task]
  Zt = Zc.copy()
  for c in m["features"]:
   if c not in Zt.columns:
    Zt[c] = 0.0
  Zt = Zt[m["features"]]
  key = "margin" if task == "Route_Margin" else "incident_rate"
  pairs[f"pred_{key}"] = m["best_model"].predict(Zt)
  pairs[f"model_{key}"] = m["best_name"]
  allp = np.column_stack([mod.predict(Zt) for mod in m["candidates"].values()])
  pairs[f"{key}_model_min"], pairs[f"{key}_model_max"] = allp.min(axis=1), allp.max(axis=1)
  err = cv_rmse(task, m["best_name"])
  pairs[f"{key}_low"], pairs[f"{key}_high"] = pairs[f"pred_{key}"] - err, pairs[f"pred_{key}"] + err
 pairs["pred_incident_rate"] = pairs["pred_incident_rate"].clip(lower=0)
 rawc = tasks["Route_Candidates_Score"]["X"].reset_index(drop=True) if "Route_Candidates_Score" in tasks else pd.DataFrame()
 for c in ("distance_km", "candidate_total_searches", "total_searches", "avg_weekly_searches", "dest_population_m"):
  if c in rawc.columns:
   pairs[c] = rawc[c].values
 demand_col = next((c for c in ("candidate_total_searches", "total_searches", "avg_weekly_searches", "dest_population_m") if c in pairs.columns), None)
 pairs["demand_searches"] = pairs[demand_col].fillna(0) if demand_col else 0.0
 out_ct = np.zeros(len(pairs), dtype=int)
 if "Route_Margin" in tasks and len(rawc):
  ref = tasks["Route_Margin"]["X"]
  for c in rawc.columns:
   if c in ref.columns and ref[c].nunique() > 1:
    lo, hi = ref[c].min(), ref[c].max()
    out_ct += ((rawc[c] < lo) | (rawc[c] > hi)).fillna(False).values.astype(int)
 pairs["features_outside_training_range"] = out_ct
 pairs["extrapolation_warning"] = (out_ct >= OUTSIDE_RANGE_WARN).astype(int)
 r = lambda s_: s_.rank(pct=True, method="average")
 pairs["score_profit"] = r(pairs["pred_margin"])
 pairs["score_demand"] = r(pairs["demand_searches"])
 pairs["score_safety"] = 1 - r(pairs["pred_incident_rate"])
 pairs["expansion_score"] = (100 * (W_MARGIN * pairs["score_profit"] + W_DEMAND * pairs["score_demand"] + W_SAFETY * pairs["score_safety"])).round(1)
 dest_key = "destination" if "destination" in pairs.columns else pairs.columns[0]
 pairs["rank_within_destination"] = pairs.groupby(dest_key)["expansion_score"].rank(ascending=False, method="first").astype(int)
 expansion = pairs[pairs["rank_within_destination"] == 1].sort_values("expansion_score", ascending=False).reset_index(drop=True)
 expansion.insert(0, "rank", np.arange(1, len(expansion) + 1))
 expansion["tier"] = np.where(expansion["rank"] <= LAUNCH_FIRST, "Launch first", np.where(expansion["rank"] <= NEXT_WAVE, "Next wave", "Watch"))
 expansion = expansion.rename(columns={"origin": "best_hub", "destination": "destination_iata"})
 pairs = pairs.sort_values(["expansion_score"], ascending=False).reset_index(drop=True)
 expansion.to_csv(os.path.join(OUT_DIR, "obj5_expansion_ranking.csv"), index=False)
 pairs.to_csv(os.path.join(OUT_DIR, "obj5_expansion_pairs.csv"), index=False)
 preds["Route_Candidates_Score"] = pairs
 show = [c for c in ("rank", "dest_city", "dest_country", "destination_iata", "best_hub", "distance_km", "pred_margin", "margin_low", "margin_high", "pred_incident_rate",
      "demand_searches", "expansion_score", "tier", "features_outside_training_range") if c in expansion.columns]
 print(f"\n=== Unserved airports: {len(expansion)} destinations, {len(pairs)} hub pairings scored (weights: profit {W_MARGIN:.0%}, demand {W_DEMAND:.0%}, safety {W_SAFETY:.0%}) ===")
 print(expansion[show].head(15).round(3).to_string(index=False))
 nw = int(expansion["extrapolation_warning"].sum())
 if nw:
  print(f"\n   !! {nw} destination(s) have {OUTSIDE_RANGE_WARN}+ features outside the training range: read their rank with extra care (column features_outside_training_range).")
 print(f"   Margin band = predicted margin +/- the model's cross-validated RMSE ({cv_rmse('Route_Margin', models['Route_Margin']['best_name']):.4f}). If two destinations' bands overlap, their order is not reliable.")
else:
 print("\nRoute_Candidates_Score not found in `scaled`: re-run step 10 (it needs step 8's Route_Candidates_Score task), then run this again.")
_p1 = None
done = [t for t in TASKS_OBJ5 if t in preds]
if done:
 fig, axes = plt.subplots(1, len(done), figsize=(6.2 * len(done), 4.8), squeeze=False)
 for ax, t in zip(axes[0], done):
  d = preds[t]
  ax.scatter(d["actual"], d["predicted"], s=40, alpha=.75, color="#4f81bd")
  lim = [min(d["actual"].min(), d["predicted"].min()), max(d["actual"].max(), d["predicted"].max())]
  ax.plot(lim, lim, color="#c0504d", ls="--"); ax.set_xlabel("actual"); ax.set_ylabel("predicted")
  ax.set_title(f"{t}: {len(d)} held-out routes (dashed = perfect)")
 fig.tight_layout(); _p1 = os.path.join(OUT_DIR, "obj5_test_predictions.png"); fig.savefig(_p1, dpi=130, bbox_inches="tight"); plt.close(fig)
_p2 = None
if len(expansion):
 top = expansion.head(12)[::-1]
 lab = [f"{(r.dest_city if 'dest_city' in top.columns and pd.notna(r.dest_city) else r.destination_iata)} ({r.destination_iata}) via {r.best_hub}" for r in top.itertuples()]
 colr = top["tier"].map({"Launch first": "#2e7d32", "Next wave": "#e6a23c", "Watch": "#9e9e9e"})
 fig, ax = plt.subplots(figsize=(10, 0.5 * len(top) + 1.8))
 ax.barh(lab, top["expansion_score"], color=colr)
 for i, r in enumerate(top.itertuples()):
  ax.text(r.expansion_score + 0.5, i, f"margin {r.pred_margin:+.1%}" + (" !" if r.extrapolation_warning else ""), va="center", fontsize=8)
 ax.set_xlabel("expansion score (0 to 100)"); ax.set_xlim(0, 112)
 ax.set_title("Top expansion destinations (green = launch first, amber = next wave; ! = features outside the training range)")
 fig.tight_layout(); _p2 = os.path.join(OUT_DIR, "obj5_expansion_ranking.png"); fig.savefig(_p2, dpi=130, bbox_inches="tight"); plt.close(fig)
try:
 from IPython.display import display, Image
 for _p in (_p1, _p2):
  if _p:
   display(Image(filename=_p))
 if len(expansion):
  print("\nExpansion ranking (all destinations):")
  display(expansion[[c for c in show if c in expansion.columns]])
except Exception:
 print("charts saved to", OUT_DIR)
if WRITE_BI and (done or len(expansion)):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if v is None or pd.isna(v) else float(v)
  t = lambda v: None if v is None or pd.isna(v) else str(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj5_predictions') IS NOT NULL DROP TABLE dbo.bi_obj5_predictions")
  cur.execute("""CREATE TABLE dbo.bi_obj5_predictions(task NVARCHAR(40), route_id NVARCHAR(60), origin NVARCHAR(20), destination NVARCHAR(20), actual FLOAT, predicted FLOAT,
                       model NVARCHAR(60), baseline FLOAT, actual_rank INT, predicted_rank INT)""")
  rows = [(tk, t(r.get("route_id")), t(r.get("origin")), t(r.get("destination")), f(r["actual"]), f(r["predicted"]), r["model"], f(r["baseline_train_mean"]),
    int(r["actual_rank"]), int(r["predicted_rank"])) for tk in done for r in preds[tk].to_dict("records")]
  if rows:
   cur.executemany("INSERT INTO dbo.bi_obj5_predictions VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
  cur.execute("IF OBJECT_ID('dbo.bi_obj5_expansion_ranking') IS NOT NULL DROP TABLE dbo.bi_obj5_expansion_ranking")
  cur.execute("""CREATE TABLE dbo.bi_obj5_expansion_ranking(rank_no INT, dest_city NVARCHAR(100), dest_country NVARCHAR(100), destination_iata NVARCHAR(20), best_hub NVARCHAR(20),
                       distance_km FLOAT, pred_margin FLOAT, margin_low FLOAT, margin_high FLOAT, pred_incident_rate FLOAT, demand_searches FLOAT, score_profit FLOAT, score_demand FLOAT,
                       score_safety FLOAT, expansion_score FLOAT, tier NVARCHAR(20), features_outside_training_range INT, extrapolation_warning INT)""")
  if len(expansion):
   cur.executemany("INSERT INTO dbo.bi_obj5_expansion_ranking VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
       [(int(r["rank"]), t(r.get("dest_city")), t(r.get("dest_country")), t(r.get("destination_iata")), t(r.get("best_hub")), f(r.get("distance_km")), f(r["pred_margin"]),
       f(r["margin_low"]), f(r["margin_high"]), f(r["pred_incident_rate"]), f(r["demand_searches"]), f(r["score_profit"]), f(r["score_demand"]), f(r["score_safety"]),
       f(r["expansion_score"]), r["tier"], int(r["features_outside_training_range"]), int(r["extrapolation_warning"])) for r in expansion.to_dict("records")])
  conn.commit(); conn.close()
  print("\nWrote dbo.bi_obj5_predictions and dbo.bi_obj5_expansion_ranking (for Power BI)")
 except Exception as e:
  print("\n(could not write the bi_obj5_* tables:", str(e)[:150], ")")
```

---

## 16. Compare X and Y

Scripts: `python/13_compare_features_and_target_obj1..5_*.py`.

- **Target:** actual against predicted, and outcome rates by risk band.
- **Features:** which features drive each model, using **permutation importance on the test set** next to the model's own importance and correlations. A driver is only trusted when the methods agree.
- **Flag effects:** outcome with a safety buffer or fraud signal ON versus OFF.

### Charts

#### Objective 1: sales and channel demand

<img width="1934" height="1025" alt="obj1_seasonality_and_channels" src="https://github.com/user-attachments/assets/11aa4b52-4578-4a6c-bc6a-c009fdedab25" />
</p>

<img width="1926" height="1065" alt="obj1_Demand_Tickets_importance" src="https://github.com/user-attachments/assets/a6bf9e39-ca93-45f0-a21f-2744ed2736e4" />
</p>

<img width="1927" height="1065" alt="obj1_Demand_Revenue_importance" src="https://github.com/user-attachments/assets/9008abf8-159b-4009-b749-dcf8ebe8da1a" />
</p>

#### Objective 2: operational safety and profit margin

<img width="2512" height="662" alt="obj2_flag_effects" src="https://github.com/user-attachments/assets/b615f9f9-5058-4334-9fe5-22910a6df49a" />
</p>

<img width="1949" height="1066" alt="obj2_Flight_Delay_importance" src="https://github.com/user-attachments/assets/1870381e-95fd-4efd-a65e-f37d45c41c5a" />
</p>

<img width="1927" height="1066" alt="obj2_Flight_Incident_importance" src="https://github.com/user-attachments/assets/2a938a97-404f-433d-8c0a-aa9021f8399e" />
</p>

<img width="1947" height="1066" alt="obj2_Flight_Margin_importance" src="https://github.com/user-attachments/assets/1660dc09-de3e-4830-9f60-27badc9311f3" />
</p>

#### Objective 3: booking and account fraud

<img width="1670" height="662" alt="obj3_flag_effects" src="https://github.com/user-attachments/assets/7e7b4a85-c1cc-42a8-ad9f-7450f6240858" />
</p>

<img width="1924" height="1066" alt="obj3_Booking_Fraud_importance" src="https://github.com/user-attachments/assets/16b852d4-45bb-4ca7-9535-403ff2470f64" />
</p>

<img width="1017" height="454" alt="obj3_Redemption_Fraud_families" src="https://github.com/user-attachments/assets/333d183a-1bf5-4bf7-8549-a6ae002f7682" />
</p>

<img width="1962" height="1066" alt="obj3_Redemption_Fraud_importance" src="https://github.com/user-attachments/assets/3bb875ca-7334-465a-97d2-de3e9a8d7a17" />
</p>

#### Objective 4: churn and satisfaction

<img width="1663" height="662" alt="obj4_flag_effects" src="https://github.com/user-attachments/assets/f7cf1320-cc9b-4f9f-bfc4-270de75c7819" />
</p>

<img width="2190" height="1488" alt="obj4_segment_profile" src="https://github.com/user-attachments/assets/8d3aa002-b823-4f86-81c3-e0c1fb207742" />
</p>

<img width="1929" height="1066" alt="obj4_Customer_Churn_importance" src="https://github.com/user-attachments/assets/e2482225-a90d-4142-9816-e2a6746daf0e" />
</p>

<img width="1995" height="1066" alt="obj4_Customer_Satisfaction_importance" src="https://github.com/user-attachments/assets/c9e2f1ea-1148-47cf-ad05-7fb516191f87" />
</p>

#### Objective 5: route expansion

<img width="988" height="683" alt="obj5_tier_profile" src="https://github.com/user-attachments/assets/1e5deb58-c183-4da7-a84f-9183de2bdea0" />
</p>

<img width="1940" height="902" alt="obj5_Route_Margin_importance" src="https://github.com/user-attachments/assets/30002bb9-a704-4dfe-abfc-65117e4ab8d8" />
</p>

### Code: compare X and Y (Python)

#### Objective 1: sales and channel demand

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ1 = ["Demand_Tickets", "Demand_Revenue"]
TOP_N = 15
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, ABT_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_abt", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_insights")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ1):
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ1}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ1):
 models = {}
 for t in TASKS_OBJ1:
  b = joblib.load(os.path.join(MODEL_DIR, f"{t}_best.joblib"))
  models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"])
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ1 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
abt = None
if "abt_data" in globals() and "Channel_Demand" in abt_data:
 abt = abt_data["Channel_Demand"]
elif os.path.exists(os.path.join(ABT_DIR, "Channel_Demand.pkl")):
 abt = pd.read_pickle(os.path.join(ABT_DIR, "Channel_Demand.pkl"))
def _show_png(path):
 """Display a saved PNG under the cell. Works whatever matplotlib backend the kernel is using."""
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def native_importance(model, feats):
 est = getattr(model, "regressor_", model)
 if hasattr(est, "feature_importances_"):
  return pd.Series(est.feature_importances_, index=feats)
 if hasattr(est, "coef_"):
  return pd.Series(np.abs(np.ravel(est.coef_)), index=feats)
 return pd.Series(np.nan, index=feats)
def describe(feature, pear, spear, share):
 way = "rises" if spear > 0 else "falls"
 strength = "strongly" if abs(spear) >= 0.6 else "moderately" if abs(spear) >= 0.3 else "weakly"
 return f"{feature}: {share:.0f}% of the model's reliance; target {strength} {way} as it increases (rank corr {spear:+.2f})"
fvt, summaries = {}, []
for task in TASKS_OBJ1:
 if task not in scaled or task not in models:
  print(f"{task}: missing, skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte = s["X_test"][feats], s["y_test"]
 raw = tasks[task]["X"] if task in tasks else None
 yall = tasks[task]["y"] if task in tasks else pd.concat([s["y_train"], s["y_test"]])
 if raw is not None:
  raw = raw.loc[yall.index]
  pear = raw.apply(lambda c: c.corr(yall) if c.notna().sum() > 10 else np.nan)
  spear = raw.apply(lambda c: c.corr(yall, method="spearman") if c.notna().sum() > 10 else np.nan)
 else:
  pear = spear = pd.Series(np.nan, index=feats)
 pi = permutation_importance(m["best_model"], Xte, yte, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=SEED, n_jobs=-1)
 perm = pd.Series(pi.importances_mean, index=feats)
 perm_sd = pd.Series(pi.importances_std, index=feats)
 nat = native_importance(m["best_model"], feats)
 d = pd.DataFrame({"task": task, "feature": feats,
     "perm_importance_rmse": perm.values, "perm_importance_sd": perm_sd.values,
     "native_importance": nat.values,
     "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
 pos = d["perm_importance_rmse"].clip(lower=0)
 d["importance_share_pct"] = (100 * pos / pos.sum()).round(2) if pos.sum() > 0 else 0.0
 d = d.sort_values("perm_importance_rmse", ascending=False).reset_index(drop=True)
 d["rank"] = np.arange(1, len(d) + 1)
 d["reading"] = [describe(r.feature, r.pearson_corr, r.spearman_corr if r.spearman_corr == r.spearman_corr else 0, r.importance_share_pct) for r in d.itertuples()]
 fvt[task] = d
 base_rmse = float(np.sqrt(np.mean((yte.values - m["best_model"].predict(Xte)) ** 2)))
 summaries.append((task, m["best_name"], base_rmse))
 top = d.head(TOP_N)
 fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * TOP_N + 2))
 ax[0].barh(top["feature"][::-1], top["perm_importance_rmse"][::-1], xerr=top["perm_importance_sd"][::-1], color="#4f81bd")
 ax[0].set_title(f"{task}: how much the test error grows when the feature is shuffled"); ax[0].set_xlabel("increase in RMSE")
 c = d.dropna(subset=["spearman_corr"]).assign(a=lambda x: x["spearman_corr"].abs()).sort_values("a", ascending=False).head(TOP_N)
 ax[1].barh(c["feature"][::-1], c["spearman_corr"][::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in c["spearman_corr"][::-1]])
 ax[1].axvline(0, color="k", lw=.8); ax[1].set_title(f"{task}: rank correlation with the target (raw units)")
 fig.tight_layout(); _p = os.path.join(OUT_DIR, f"obj1_{task}_importance.png"); fig.savefig(_p, dpi=130, bbox_inches="tight")
 plt.close(fig); _show_png(_p)
 if raw is not None:
  cols = [c for c in d["feature"] if c in raw.columns][:6]
  fig, axes = plt.subplots(2, 3, figsize=(16, 8))
  for a, col in zip(axes.ravel(), cols):
   x = raw[col]
   ok = x.notna()
   if x[ok].nunique() <= 6:
    gmean = pd.DataFrame({"x": x[ok], "y": yall[ok]}).groupby("x")["y"].mean()
    a.bar(gmean.index.astype(str), gmean.values, color="#4f81bd")
   else:
    a.scatter(x[ok], yall[ok], s=10, alpha=.45, color="#4f81bd")
    k = np.polyfit(x[ok], yall[ok], 1); xs = np.linspace(x[ok].min(), x[ok].max(), 50)
    a.plot(xs, np.polyval(k, xs), color="#c0504d", lw=2)
   a.set_title(col, fontsize=10); a.set_ylabel(task)
  fig.suptitle(f"{task}: the six most relied-on features against the target (red = straight-line trend)")
  fig.tight_layout(); _p = os.path.join(OUT_DIR, f"obj1_{task}_top_features_scatter.png"); fig.savefig(_p, dpi=130, bbox_inches="tight")
  plt.close(fig); _show_png(_p)
if abt is not None and {"channel", "month_num"}.issubset(abt.columns):
 fig, axes = plt.subplots(2, 2, figsize=(15, 8))
 for r, (tgt, title) in enumerate([("tickets", "Tickets"), ("revenue_usd", "Revenue (USD)")]):
  if tgt not in abt.columns:
   continue
  abt.groupby("month_num")[tgt].mean().plot(kind="bar", ax=axes[r][0], color="#4f81bd")
  axes[r][0].set_title(f"{title}: average per channel by calendar month (seasonality)"); axes[r][0].set_xlabel("month")
  abt.groupby("channel")[tgt].mean().sort_values().plot(kind="barh", ax=axes[r][1], color="#4f81bd")
  axes[r][1].set_title(f"{title}: average per month by channel")
 fig.tight_layout(); _p = os.path.join(OUT_DIR, "obj1_seasonality_and_channels.png"); fig.savefig(_p, dpi=130, bbox_inches="tight")
 plt.close(fig); _show_png(_p)
else:
 print("(seasonality / channel chart skipped: the Channel_Demand ABT table is not in memory or the aurelia_abt cache)")
allfvt = pd.concat(fvt.values(), ignore_index=True)
allfvt.to_csv(os.path.join(OUT_DIR, "obj1_feature_vs_target.csv"), index=False)
for task, d in fvt.items():
 print(f"\n=== {task} (model: {models[task]['best_name']}) | top drivers ===")
 for r in d.head(6).itertuples():
  print("  ", r.reading)
try:
 from IPython.display import display
 display(allfvt.groupby("task").head(10)[["task", "rank", "feature", "perm_importance_rmse", "importance_share_pct", "pearson_corr", "spearman_corr"]])
except Exception:
 pass
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(allfvt):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] +
   [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor()
  cur.execute("IF OBJECT_ID('dbo.bi_obj1_feature_importance') IS NOT NULL DROP TABLE dbo.bi_obj1_feature_importance")
  cur.execute("""CREATE TABLE dbo.bi_obj1_feature_importance(task NVARCHAR(40), feature NVARCHAR(120), importance_rank INT, perm_importance_rmse FLOAT,
                       importance_share_pct FLOAT, native_importance FLOAT, pearson_corr FLOAT, spearman_corr FLOAT, reading NVARCHAR(400))""")
  f = lambda v: None if pd.isna(v) else float(v)
  rows = [(r.task, r.feature, int(r.rank), f(r.perm_importance_rmse), f(r.importance_share_pct), f(r.native_importance),
    f(r.pearson_corr), f(r.spearman_corr), r.reading[:400]) for r in allfvt.itertuples()]
  cur.fast_executemany = True
  cur.executemany("INSERT INTO dbo.bi_obj1_feature_importance VALUES (?,?,?,?,?,?,?,?,?)", rows)
  conn.commit(); conn.close()
  print(f"Wrote {len(rows)} rows to dbo.bi_obj1_feature_importance (for Power BI)")
 except Exception as e:
  print("(could not write dbo.bi_obj1_feature_importance:", str(e)[:150], ")")
```

#### Objective 2: operational safety and profit margin

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ2 = {"Flight_Delay": "classification", "Flight_Incident": "classification", "Flight_Margin": "regression"}
LABEL = {"Flight_Delay": "late arrival (15+ min)", "Flight_Incident": "safety incident", "Flight_Margin": "net profit margin"}
TOP_N, MAX_PERM_ROWS, N_REPEATS = 15, 20000, 5
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_insights")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ2):
 scaled = {t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ2):
 models = {}
 for t in TASKS_OBJ2:
  b = joblib.load(os.path.join(MODEL_DIR, f"{t}_best.joblib"))
  models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"])
if "tasks" not in globals():
 tasks = {t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ2 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def native_importance(model, feats):
 est = getattr(model, "regressor_", model)
 if hasattr(est, "feature_importances_"):
  return pd.Series(est.feature_importances_, index=feats)
 if hasattr(est, "coef_"):
  return pd.Series(np.abs(np.ravel(est.coef_)), index=feats)
 return pd.Series(np.nan, index=feats)
def reading(feature, spear, share, kind, label):
 if spear != spear:
  return f"{feature}: {share:.0f}% of the model's reliance"
 way = "higher" if spear > 0 else "lower"
 word = "risk" if kind == "classification" else "margin"
 strength = "strongly" if abs(spear) >= 0.5 else "moderately" if abs(spear) >= 0.25 else "weakly"
 return f"{feature}: {share:.0f}% of the model's reliance; as it rises, {label} is {strength} {way} (rank corr {spear:+.2f})"
fvt2, flag_rows, summaries = {}, [], []
for task, kind in TASKS_OBJ2.items():
 if task not in scaled or task not in models:
  print(f"{task}: missing, skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte = s["X_test"][feats], s["y_test"]
 raw = tasks[task]["X"] if task in tasks else None
 yall = tasks[task]["y"] if task in tasks else pd.concat([s["y_train"], s["y_test"]])
 if raw is not None:
  raw = raw.loc[yall.index]
  pear = raw.apply(lambda c: c.corr(yall) if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
  spear = raw.apply(lambda c: c.corr(yall, method="spearman") if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
 else:
  pear = spear = pd.Series(np.nan, index=feats)
 if len(Xte) > MAX_PERM_ROWS:
  ix = np.random.default_rng(SEED).choice(len(Xte), MAX_PERM_ROWS, replace=False)
  Xp, yp = Xte.iloc[ix], yte.iloc[ix]
 else:
  Xp, yp = Xte, yte
 scoring = "average_precision" if kind == "classification" else "neg_root_mean_squared_error"
 pi = permutation_importance(m["best_model"], Xp, yp, scoring=scoring, n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
 d = pd.DataFrame({"task": task, "feature": feats, "perm_importance": pi.importances_mean, "perm_importance_sd": pi.importances_std,
     "native_importance": native_importance(m["best_model"], feats).values,
     "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
 pos = d["perm_importance"].clip(lower=0)
 d["importance_share_pct"] = (100 * pos / pos.sum()).round(2) if pos.sum() > 0 else 0.0
 d = d.sort_values("perm_importance", ascending=False).reset_index(drop=True)
 d["rank"] = np.arange(1, len(d) + 1)
 d["measure"] = "PR-AUC drop when shuffled" if kind == "classification" else "RMSE increase when shuffled"
 d["reading"] = [reading(r.feature, r.spearman_corr, r.importance_share_pct, kind, LABEL[task]) for r in d.itertuples()]
 fvt2[task] = d
 top = d.head(TOP_N)
 fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * TOP_N + 2))
 ax[0].barh(top["feature"][::-1], top["perm_importance"][::-1], xerr=top["perm_importance_sd"][::-1], color="#4f81bd")
 ax[0].set_title(f"{task}: {'score drop' if kind == 'classification' else 'error rise'} when the feature is shuffled (test flights)")
 c = d.dropna(subset=["spearman_corr"]).assign(a=lambda x: x["spearman_corr"].abs()).sort_values("a", ascending=False).head(TOP_N)
 ax[1].barh(c["feature"][::-1], c["spearman_corr"][::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in c["spearman_corr"][::-1]])
 ax[1].axvline(0, color="k", lw=.8); ax[1].set_title(f"{task}: rank correlation with {LABEL[task]} (raw units)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj2_{task}_importance.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 if raw is not None:
  cols = [c for c in d["feature"] if c in raw.columns][:6]
  fig, axes = plt.subplots(2, 3, figsize=(16, 8))
  for a, col in zip(axes.ravel(), cols):
   x = raw[col]; ok = x.notna()
   df_ = pd.DataFrame({"x": x[ok], "y": yall[ok]})
   if df_["x"].nunique() <= 6:
    g = df_.groupby("x")["y"].agg(["mean", "size"]); labels = g.index.astype(str)
   else:
    df_["b"] = pd.qcut(df_["x"], 8, duplicates="drop")
    g = df_.groupby("b")["y"].agg(["mean", "size"]); labels = [f"{iv.mid:,.2f}" for iv in g.index]
   a.bar(range(len(g)), g["mean"].values, color="#4f81bd"); a.set_xticks(range(len(g))); a.set_xticklabels(labels, rotation=45, fontsize=8)
   a.axhline(yall.mean(), color="#c0504d", ls="--", lw=1)
   a.set_title(col, fontsize=10); a.set_ylabel(f"{'rate' if kind == 'classification' else 'average'}: {LABEL[task]}")
  fig.suptitle(f"{task}: {LABEL[task]} across the range of the six most relied-on features (dashed = overall)")
  fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj2_{task}_by_feature_band.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
  for col in raw.columns:
   v = raw[col].dropna().unique()
   if len(v) <= 2 and set(np.round(v, 6)).issubset({0.0, 1.0}) and (col.startswith(("is_", "has_")) or "flag" in col):
    on, off = yall[raw[col] == 1], yall[raw[col] == 0]
    if len(on) >= 30 and len(off) >= 30:
     flag_rows.append(dict(task=task, flag=col, flights_on=len(on), share_on_pct=round(100 * len(on) / (len(on) + len(off)), 1),
          outcome_on=float(on.mean()), outcome_off=float(off.mean()),
          lift=float(on.mean() / off.mean()) if kind == "classification" and off.mean() > 0 else np.nan,
          difference=float(on.mean() - off.mean())))
fe = pd.DataFrame(flag_rows)
if len(fe):
 fe["strength"] = fe.groupby("task")["difference"].transform(lambda x: x.abs())
 fe = fe.sort_values(["task", "strength"], ascending=[True, False]).drop(columns="strength").reset_index(drop=True)
 flag_effects = fe
 ts = [t for t in TASKS_OBJ2 if t in set(fe["task"])]
 fig, axes = plt.subplots(1, len(ts), figsize=(6.5 * len(ts), 5.2), squeeze=False)
 for a, t in zip(axes[0], ts):
  x = fe[fe["task"] == t].head(10)[::-1]
  a.barh(x["flag"], x["difference"] * (100 if TASKS_OBJ2[t] == "classification" else 100), color=["#c0504d" if v > 0 else "#4f81bd" for v in x["difference"]])
  a.axvline(0, color="k", lw=.8)
  a.set_xlabel("percentage points " + ("more likely" if TASKS_OBJ2[t] == "classification" else "margin difference") + " when the flag is ON")
  a.set_title(f"{t}: effect of each flag ({LABEL[t]})", fontsize=10)
 fig.tight_layout(); p = os.path.join(OUT_DIR, "obj2_flag_effects.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
else:
 flag_effects = pd.DataFrame(columns=["task", "flag", "flights_on", "share_on_pct", "outcome_on", "outcome_off", "lift", "difference"])
 print("(no 0/1 buffer or condition flags found in the raw features)")
allf = pd.concat(fvt2.values(), ignore_index=True)
allf.to_csv(os.path.join(OUT_DIR, "obj2_feature_vs_target.csv"), index=False)
flag_effects.to_csv(os.path.join(OUT_DIR, "obj2_flag_effects.csv"), index=False)
for task, d in fvt2.items():
 print(f"\n=== {task} (model: {models[task]['best_name']}) | top drivers ===")
 for r in d.head(6).itertuples():
  print("  ", r.reading)
if len(flag_effects):
 print("\n=== Buffer and condition flags: outcome when ON vs OFF (all completed flights) ===")
 try:
  from IPython.display import display
  display(flag_effects.groupby("task").head(8))
 except Exception:
  print(flag_effects.groupby("task").head(8).to_string(index=False))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(allf):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if pd.isna(v) else float(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_feature_importance') IS NOT NULL DROP TABLE dbo.bi_obj2_feature_importance")
  cur.execute("""CREATE TABLE dbo.bi_obj2_feature_importance(task NVARCHAR(40), feature NVARCHAR(120), importance_rank INT, perm_importance FLOAT, measure NVARCHAR(40),
                       importance_share_pct FLOAT, native_importance FLOAT, pearson_corr FLOAT, spearman_corr FLOAT, reading NVARCHAR(400))""")
  cur.executemany("INSERT INTO dbo.bi_obj2_feature_importance VALUES (?,?,?,?,?,?,?,?,?,?)",
      [(r.task, r.feature, int(r.rank), f(r.perm_importance), r.measure, f(r.importance_share_pct), f(r.native_importance), f(r.pearson_corr), f(r.spearman_corr), r.reading[:400]) for r in allf.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_flag_effects') IS NOT NULL DROP TABLE dbo.bi_obj2_flag_effects")
  cur.execute("CREATE TABLE dbo.bi_obj2_flag_effects(task NVARCHAR(40), flag NVARCHAR(120), flights_on INT, share_on_pct FLOAT, outcome_on FLOAT, outcome_off FLOAT, lift FLOAT, difference FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj2_flag_effects VALUES (?,?,?,?,?,?,?,?)",
      [(r.task, r.flag, int(r.flights_on), f(r.share_on_pct), f(r.outcome_on), f(r.outcome_off), f(r.lift), f(r.difference)) for r in flag_effects.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj2_feature_importance and dbo.bi_obj2_flag_effects (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj2_* tables:", str(e)[:150], ")")
```

#### Objective 3: booking and account fraud

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ3 = ["Booking_Fraud", "Redemption_Fraud"]
LABEL = "fraud"
TOP_N, MAX_PERM_ROWS, N_REPEATS = 15, 30000, 5
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_insights")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ3):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ3 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ3):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ3:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"])
if "tasks" not in globals() or not any(t in tasks for t in TASKS_OBJ3):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ3 if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def native_importance(model, feats):
 est = getattr(model, "regressor_", model)
 if hasattr(est, "feature_importances_"):
  return pd.Series(est.feature_importances_, index=feats)
 if hasattr(est, "coef_"):
  return pd.Series(np.abs(np.ravel(est.coef_)), index=feats)
 return pd.Series(np.nan, index=feats)
def family(col):
 c = col.lower().replace("missingindicator_", "")
 if any(k in c for k in ("login", "password", "email_change", "mfa", "new_devices", "ato_", "email_verified", "phone_verified")):
  return "Account takeover and verification"
 if "device" in c:
  return "Device"
 if any(k in c for k in ("pay", "3ds", "card", "ip_", "billing", "currency", "channel")):
  return "Payment and channel"
 if any(k in c for k in ("fare", "ancillary", "promo", "points", "redeem", "value", "balance", "destination", "type")):
  return "Price, basket and redemption"
 if any(k in c for k in ("hour", "night", "dow", "lead", "age", "prior", "days", "short")):
  return "Timing and history"
 if any(k in c for k in ("tier", "corporate", "loyalty")):
  return "Customer profile"
 return "Other"
def reading(feature, spear, share):
 if spear != spear:
  return f"{feature}: {share:.0f}% of the model's reliance"
 way = "higher" if spear > 0 else "lower"
 strength = "strongly" if abs(spear) >= 0.3 else "moderately" if abs(spear) >= 0.1 else "weakly"
 return f"{feature}: {share:.0f}% of the model's reliance; as it rises, fraud is {strength} {way} (rank corr {spear:+.2f})"
fvt3, flag_rows, fam_rows = {}, [], []
for task in TASKS_OBJ3:
 if task not in scaled or task not in models:
  print(f"{task}: missing (run steps 11 and 12 for objective 3 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte = s["X_test"][feats], s["y_test"].astype(int)
 raw = tasks[task]["X"] if task in tasks else None
 yall = tasks[task]["y"].astype(int) if task in tasks else pd.concat([s["y_train"], s["y_test"]]).astype(int)
 if raw is not None:
  raw = raw.loc[yall.index]
  pear = raw.apply(lambda c: c.corr(yall) if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
  spear = raw.apply(lambda c: c.corr(yall, method="spearman") if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
 else:
  pear = spear = pd.Series(np.nan, index=feats)
 if len(Xte) > MAX_PERM_ROWS:
  ix = np.sort(np.random.default_rng(SEED).choice(len(Xte), MAX_PERM_ROWS, replace=False))
  Xp, yp = Xte.iloc[ix], yte.iloc[ix]
 else:
  Xp, yp = Xte, yte
 pi = permutation_importance(m["best_model"], Xp, yp, scoring="average_precision", n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
 d = pd.DataFrame({"task": task, "feature": feats, "perm_importance": pi.importances_mean, "perm_importance_sd": pi.importances_std,
     "native_importance": native_importance(m["best_model"], feats).values,
     "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
 pos = d["perm_importance"].clip(lower=0)
 d["importance_share_pct"] = (100 * pos / pos.sum()).round(2) if pos.sum() > 0 else 0.0
 d = d.sort_values("perm_importance", ascending=False).reset_index(drop=True)
 d["rank"] = np.arange(1, len(d) + 1)
 d["family"] = d["feature"].map(family)
 d["measure"] = "PR-AUC drop when shuffled"
 d["reading"] = [reading(r.feature, r.spearman_corr, r.importance_share_pct) for r in d.itertuples()]
 fvt3[task] = d
 fam = d.groupby("family")["importance_share_pct"].sum().sort_values(ascending=False)
 fam_rows += [dict(task=task, family=k, importance_share_pct=float(v)) for k, v in fam.items()]
 top = d.head(TOP_N)
 fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * TOP_N + 2))
 ax[0].barh(top["feature"][::-1], top["perm_importance"][::-1], xerr=top["perm_importance_sd"][::-1], color="#4f81bd")
 ax[0].set_title(f"{task}: PR-AUC drop when the feature is shuffled (test rows)")
 c = d.dropna(subset=["spearman_corr"]).assign(a=lambda x: x["spearman_corr"].abs()).sort_values("a", ascending=False).head(TOP_N)
 ax[1].barh(c["feature"][::-1], c["spearman_corr"][::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in c["spearman_corr"][::-1]])
 ax[1].axvline(0, color="k", lw=.8); ax[1].set_title(f"{task}: rank correlation with fraud (raw units)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj3_{task}_importance.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 fig, a = plt.subplots(figsize=(8, 3.6))
 a.barh(fam.index[::-1], fam.values[::-1], color="#4f81bd"); a.set_xlabel("share of the model's reliance (%)")
 a.set_title(f"{task}: which kinds of signal the model relies on")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj3_{task}_families.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 if raw is not None:
  cols = [c for c in d["feature"] if c in raw.columns][:6]
  if cols:
   fig, axes = plt.subplots(2, 3, figsize=(16, 8))
   for a, col in zip(axes.ravel(), cols):
    x = raw[col]; ok = x.notna()
    df_ = pd.DataFrame({"x": x[ok], "y": yall[ok]})
    if df_["x"].nunique() <= 6:
     g = df_.groupby("x")["y"].agg(["mean", "size"]); labels = g.index.astype(str)
    else:
     df_["b"] = pd.qcut(df_["x"], 8, duplicates="drop")
     g = df_.groupby("b")["y"].agg(["mean", "size"]); labels = [f"{iv.mid:,.2f}" for iv in g.index]
    a.bar(range(len(g)), 100 * g["mean"].values, color="#4f81bd"); a.set_xticks(range(len(g))); a.set_xticklabels(labels, rotation=45, fontsize=8)
    a.axhline(100 * yall.mean(), color="#c0504d", ls="--", lw=1)
    a.set_title(col, fontsize=10); a.set_ylabel("fraud rate (%)")
   fig.suptitle(f"{task}: fraud rate across the range of the six most relied-on features (dashed = overall {100 * yall.mean():.1f}%)")
   fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj3_{task}_by_feature_band.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
  for col in raw.columns:
   v = raw[col].dropna().unique()
   if len(v) <= 2 and set(np.round(v, 6)).issubset({0.0, 1.0}):
    on, off = yall[raw[col] == 1], yall[raw[col] == 0]
    if len(on) >= 30 and len(off) >= 30:
     flag_rows.append(dict(task=task, flag=col, rows_on=len(on), share_on_pct=round(100 * len(on) / (len(on) + len(off)), 1),
          fraud_rate_on=float(on.mean()), fraud_rate_off=float(off.mean()),
          lift=float(on.mean() / off.mean()) if off.mean() > 0 else np.nan,
          difference=float(on.mean() - off.mean())))
fe = pd.DataFrame(flag_rows)
if len(fe):
 fe["strength"] = fe.groupby("task")["difference"].transform(lambda x: x.abs())
 flag_effects3 = fe.sort_values(["task", "strength"], ascending=[True, False]).drop(columns="strength").reset_index(drop=True)
 ts = [t for t in TASKS_OBJ3 if t in set(flag_effects3["task"])]
 fig, axes = plt.subplots(1, len(ts), figsize=(6.5 * len(ts), 5.2), squeeze=False)
 for a, t in zip(axes[0], ts):
  x = flag_effects3[flag_effects3["task"] == t].head(10)[::-1]
  a.barh(x["flag"], 100 * x["difference"], color=["#c0504d" if v > 0 else "#4f81bd" for v in x["difference"]])
  a.axvline(0, color="k", lw=.8); a.set_xlabel("percentage points more fraud when the flag is ON")
  a.set_title(f"{t}: effect of each signal flag", fontsize=10)
 fig.tight_layout(); p = os.path.join(OUT_DIR, "obj3_flag_effects.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
else:
 flag_effects3 = pd.DataFrame(columns=["task", "flag", "rows_on", "share_on_pct", "fraud_rate_on", "fraud_rate_off", "lift", "difference"])
 print("(no 0/1 signal flags found in the raw features)")
family3 = pd.DataFrame(fam_rows)
allf = pd.concat(fvt3.values(), ignore_index=True) if fvt3 else pd.DataFrame()
if len(allf):
 allf.to_csv(os.path.join(OUT_DIR, "obj3_feature_vs_target.csv"), index=False)
 flag_effects3.to_csv(os.path.join(OUT_DIR, "obj3_flag_effects.csv"), index=False)
 family3.to_csv(os.path.join(OUT_DIR, "obj3_families.csv"), index=False)
for task, d in fvt3.items():
 print(f"\n=== {task} (model: {models[task]['best_name']}) | top drivers ===")
 for r in d.head(6).itertuples():
  print("  ", r.reading)
 print("   by family:", "; ".join(f"{r.family} {r.importance_share_pct:.0f}%" for r in family3[family3["task"] == task].head(4).itertuples()))
if len(flag_effects3):
 print("\n=== Signal flags: fraud rate when ON vs OFF (all labelled rows) ===")
 try:
  from IPython.display import display
  display(flag_effects3.groupby("task").head(8))
 except Exception:
  print(flag_effects3.groupby("task").head(8).to_string(index=False))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(allf):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if pd.isna(v) else float(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_feature_importance') IS NOT NULL DROP TABLE dbo.bi_obj3_feature_importance")
  cur.execute("""CREATE TABLE dbo.bi_obj3_feature_importance(task NVARCHAR(40), feature NVARCHAR(120), importance_rank INT, family NVARCHAR(60), perm_importance FLOAT,
                       importance_share_pct FLOAT, native_importance FLOAT, pearson_corr FLOAT, spearman_corr FLOAT, reading NVARCHAR(400))""")
  cur.executemany("INSERT INTO dbo.bi_obj3_feature_importance VALUES (?,?,?,?,?,?,?,?,?,?)",
      [(r.task, r.feature, int(r.rank), r.family, f(r.perm_importance), f(r.importance_share_pct), f(r.native_importance),
      f(r.pearson_corr), f(r.spearman_corr), r.reading[:400]) for r in allf.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_flag_effects') IS NOT NULL DROP TABLE dbo.bi_obj3_flag_effects")
  cur.execute("CREATE TABLE dbo.bi_obj3_flag_effects(task NVARCHAR(40), flag NVARCHAR(120), rows_on INT, share_on_pct FLOAT, fraud_rate_on FLOAT, fraud_rate_off FLOAT, lift FLOAT, difference FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj3_flag_effects VALUES (?,?,?,?,?,?,?,?)",
      [(r.task, r.flag, int(r.rows_on), f(r.share_on_pct), f(r.fraud_rate_on), f(r.fraud_rate_off), f(r.lift), f(r.difference)) for r in flag_effects3.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj3_feature_importance and dbo.bi_obj3_flag_effects (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj3_* tables:", str(e)[:150], ")")
```

#### Objective 4: churn and satisfaction

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ4 = {"Customer_Churn": "classification", "Customer_Satisfaction": "regression"}
LABEL = {"Customer_Churn": "churn", "Customer_Satisfaction": "satisfaction score"}
TOP_N, MAX_PERM_ROWS, N_REPEATS = 15, 30000, 5
PROFILE_COLS = ["recency_days", "n_bookings_12m", "bookings_per_year", "total_spend_usd", "avg_fare_usd", "ancillary_share", "pct_web", "pct_app",
    "pct_ota", "pct_corporate", "pct_business_first", "avg_lead_days", "tenure_days", "tier_rank", "disruption_rate", "n_delayed_15",
    "avg_overall_satisfaction", "n_tickets", "age_years"]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models"))
OUT_DIR = os.path.join(_BASE, "aurelia_insights")
os.makedirs(OUT_DIR, exist_ok=True)
ALL = list(TASKS_OBJ4) + ["Customer_Segmentation"]
if "scaled" not in globals() or not any(t in scaled for t in ALL):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in ALL if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in ALL):
 models = dict(models) if "models" in globals() else {}
 for t in ALL:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"], k=b.get("k"))
if "tasks" not in globals() or not any(t in tasks for t in ALL):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in ALL if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def native_importance(model, feats):
 est = getattr(model, "regressor_", model)
 if hasattr(est, "feature_importances_"):
  return pd.Series(est.feature_importances_, index=feats)
 if hasattr(est, "coef_"):
  return pd.Series(np.abs(np.ravel(est.coef_)), index=feats)
 return pd.Series(np.nan, index=feats)
def family(task, col):
 c = col.lower().replace("missingindicator_", "")
 if task == "Customer_Churn":
  if any(k in c for k in ("delay", "cancel", "divert", "disruption", "incident", "safety_concern", "safety_ticket")):
   return "Disruption and safety exposure"
  if any(k in c for k in ("overall_satisfaction", "nps", "seat_comfort", "food", "entertainment", "crew", "cleanliness", "punctuality", "n_surveys")):
   return "Inflight experience"
  if any(k in c for k in ("ticket", "resolution", "csat")):
   return "Service contacts"
  if any(k in c for k in ("recency", "n_bookings", "bookings_", "first_booking", "n_distinct", "lead_days")):
   return "Activity and recency"
  if any(k in c for k in ("spend", "fare", "ancillary")):
   return "Spend and value"
  if any(k in c for k in ("pct_", "channel", "cabin")):
   return "Channel and cabin mix"
  return "Profile"
 if any(k in c for k in ("seat_comfort", "food", "entertainment", "crew_service", "cleanliness", "punctuality_rating")):
  return "Passenger sub-ratings"
 if any(k in c for k in ("delay", "disrupt", "incident", "weather", "load_factor", "flight_status", "status", "safety")):
  return "Flight operations and safety"
 if any(k in c for k in ("aircraft", "route", "distance", "dep_hour", "dep_dow")):
  return "Aircraft and route"
 if any(k in c for k in ("fare", "channel", "tier", "tenure", "age", "ticket", "survey")):
  return "Customer and booking"
 return "Other"
def humanise(c):
 return c.replace("_", " ").replace("n ", "number of ", 1) if c.startswith("n_") else c.replace("_", " ")
def reading(task, feature, spear, share):
 if spear != spear:
  return f"{feature}: {share:.0f}% of the model's reliance"
 way = "higher" if spear > 0 else "lower"
 strength = "strongly" if abs(spear) >= 0.3 else "moderately" if abs(spear) >= 0.1 else "weakly"
 return f"{feature}: {share:.0f}% of the model's reliance; as it rises, {LABEL[task]} is {strength} {way} (rank corr {spear:+.2f})"
fvt4, flag_rows, fam_rows = {}, [], []
for task, kind in TASKS_OBJ4.items():
 if task not in scaled or task not in models:
  print(f"{task}: missing (run steps 11 and 12 for objective 4 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte = s["X_test"][feats], s["y_test"]
 yte = yte.astype(int) if kind == "classification" else yte.astype(float)
 raw = tasks[task]["X"] if task in tasks else None
 yall = tasks[task]["y"] if task in tasks else pd.concat([s["y_train"], s["y_test"]])
 yall = yall.astype(int) if kind == "classification" else yall.astype(float)
 if raw is not None:
  raw = raw.loc[yall.index]
  pear = raw.apply(lambda c: c.corr(yall) if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
  spear = raw.apply(lambda c: c.corr(yall, method="spearman") if c.notna().sum() > 30 and c.nunique() > 1 else np.nan)
 else:
  pear = spear = pd.Series(np.nan, index=feats)
 if len(Xte) > MAX_PERM_ROWS:
  ix = np.sort(np.random.default_rng(SEED).choice(len(Xte), MAX_PERM_ROWS, replace=False))
  Xp, yp = Xte.iloc[ix], yte.iloc[ix]
 else:
  Xp, yp = Xte, yte
 scoring = "average_precision" if kind == "classification" else "neg_root_mean_squared_error"
 pi = permutation_importance(m["best_model"], Xp, yp, scoring=scoring, n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
 d = pd.DataFrame({"task": task, "feature": feats, "perm_importance": pi.importances_mean, "perm_importance_sd": pi.importances_std,
     "native_importance": native_importance(m["best_model"], feats).values,
     "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
 pos = d["perm_importance"].clip(lower=0)
 d["importance_share_pct"] = (100 * pos / pos.sum()).round(2) if pos.sum() > 0 else 0.0
 d = d.sort_values("perm_importance", ascending=False).reset_index(drop=True)
 d["rank"] = np.arange(1, len(d) + 1)
 d["family"] = [family(task, f) for f in d["feature"]]
 d["measure"] = "PR-AUC drop when shuffled" if kind == "classification" else "RMSE increase when shuffled"
 d["reading"] = [reading(task, r.feature, r.spearman_corr, r.importance_share_pct) for r in d.itertuples()]
 fvt4[task] = d
 fam = d.groupby("family")["importance_share_pct"].sum().sort_values(ascending=False)
 fam_rows += [dict(task=task, family=k, importance_share_pct=float(v)) for k, v in fam.items()]
 top = d.head(TOP_N)
 fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * TOP_N + 2))
 ax[0].barh(top["feature"][::-1], top["perm_importance"][::-1], xerr=top["perm_importance_sd"][::-1], color="#4f81bd")
 ax[0].set_title(f"{task}: {'PR-AUC drop' if kind == 'classification' else 'RMSE rise'} when the feature is shuffled (test rows)")
 c = d.dropna(subset=["spearman_corr"]).assign(a=lambda x: x["spearman_corr"].abs()).sort_values("a", ascending=False).head(TOP_N)
 ax[1].barh(c["feature"][::-1], c["spearman_corr"][::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in c["spearman_corr"][::-1]])
 ax[1].axvline(0, color="k", lw=.8); ax[1].set_title(f"{task}: rank correlation with {LABEL[task]} (raw units)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj4_{task}_importance.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 fig, a = plt.subplots(figsize=(8, 3.6))
 a.barh(fam.index[::-1], fam.values[::-1], color="#4f81bd"); a.set_xlabel("share of the model's reliance (%)")
 a.set_title(f"{task}: which kinds of signal the model relies on")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj4_{task}_families.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 if raw is not None:
  cols = [c for c in d["feature"] if c in raw.columns][:6]
  if cols:
   fig, axes = plt.subplots(2, 3, figsize=(16, 8))
   for a, col in zip(axes.ravel(), cols):
    x = raw[col]; ok = x.notna()
    df_ = pd.DataFrame({"x": x[ok], "y": yall[ok]})
    if df_["x"].nunique() <= 6:
     g = df_.groupby("x")["y"].agg(["mean", "size"]); labels = g.index.astype(str)
    else:
     df_["b"] = pd.qcut(df_["x"], 8, duplicates="drop")
     g = df_.groupby("b")["y"].agg(["mean", "size"]); labels = [f"{iv.mid:,.2f}" for iv in g.index]
    vals = 100 * g["mean"].values if kind == "classification" else g["mean"].values
    a.bar(range(len(g)), vals, color="#4f81bd"); a.set_xticks(range(len(g))); a.set_xticklabels(labels, rotation=45, fontsize=8)
    a.axhline(100 * yall.mean() if kind == "classification" else yall.mean(), color="#c0504d", ls="--", lw=1)
    a.set_title(col, fontsize=10); a.set_ylabel("churn rate (%)" if kind == "classification" else "average satisfaction score")
   fig.suptitle(f"{task}: {LABEL[task]} across the range of the six most relied-on features (dashed = overall)")
   fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj4_{task}_by_feature_band.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
  for col in raw.columns:
   v = raw[col].dropna().unique()
   if len(v) <= 2 and set(np.round(v, 6)).issubset({0.0, 1.0}):
    on, off = yall[raw[col] == 1], yall[raw[col] == 0]
    if len(on) >= 30 and len(off) >= 30:
     flag_rows.append(dict(task=task, flag=col, rows_on=len(on), share_on_pct=round(100 * len(on) / (len(on) + len(off)), 1),
          outcome_on=float(on.mean()), outcome_off=float(off.mean()),
          lift=float(on.mean() / off.mean()) if kind == "classification" and off.mean() > 0 else np.nan,
          difference=float(on.mean() - off.mean())))
fe = pd.DataFrame(flag_rows)
if len(fe):
 fe["strength"] = fe.groupby("task")["difference"].transform(lambda x: x.abs() / (x.abs().max() or 1))
 flag_effects4 = fe.sort_values(["task", "strength"], ascending=[True, False]).drop(columns="strength").reset_index(drop=True)
 ts = [t for t in TASKS_OBJ4 if t in set(flag_effects4["task"])]
 fig, axes = plt.subplots(1, len(ts), figsize=(6.5 * len(ts), 5.2), squeeze=False)
 for a, t in zip(axes[0], ts):
  x = flag_effects4[flag_effects4["task"] == t].head(10)[::-1]
  if TASKS_OBJ4[t] == "classification":
   a.barh(x["flag"], 100 * x["difference"], color=["#c0504d" if v > 0 else "#4f81bd" for v in x["difference"]])
   a.set_xlabel("percentage points more churn when the flag is ON")
  else:
   a.barh(x["flag"], x["difference"], color=["#4f81bd" if v > 0 else "#c0504d" for v in x["difference"]])
   a.set_xlabel("difference in average satisfaction score when the flag is ON")
  a.axvline(0, color="k", lw=.8); a.set_title(f"{t}: effect of each condition flag", fontsize=10)
 fig.tight_layout(); p = os.path.join(OUT_DIR, "obj4_flag_effects.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
else:
 flag_effects4 = pd.DataFrame(columns=["task", "flag", "rows_on", "share_on_pct", "outcome_on", "outcome_off", "lift", "difference"])
 print("(no 0/1 condition flags found in the raw features)")
family4 = pd.DataFrame(fam_rows)
segment_summary4, segment_profile4 = pd.DataFrame(), pd.DataFrame()
task = "Customer_Segmentation"
if task in scaled and task in models and task in tasks:
 s, m = scaled[task], models[task]
 Zall = pd.concat([s["X_train"], s["X_test"]])[m["features"]]
 seg = pd.Series(m["best_model"].predict(Zall), index=Zall.index, name="segment")
 raw = tasks[task]["X"].loc[Zall.index]
 churn = tasks["Customer_Churn"]["y"].reindex(Zall.index) if "Customer_Churn" in tasks else pd.Series(np.nan, index=Zall.index)
 sat_c = raw["avg_overall_satisfaction"] if "avg_overall_satisfaction" in raw.columns else pd.Series(np.nan, index=Zall.index)
 pc = [c for c in PROFILE_COLS if c in raw.columns]
 prof = raw[pc].groupby(seg).mean()
 overall, spread = raw[pc].mean(), raw[pc].std().replace(0, np.nan)
 z = (prof - overall) / spread
 traits = {}
 for g_ in z.index:
  t = z.loc[g_].dropna().reindex(z.loc[g_].abs().sort_values(ascending=False).index).head(3)
  traits[g_] = ", ".join(f"{'high' if v > 0 else 'low'} {humanise(k)}" for k, v in t.items() if abs(v) >= 0.25) or "close to the average on every behaviour"
 segment_summary4 = pd.DataFrame({"segment": z.index, "customers": seg.value_counts().sort_index().values,
         "share_pct": (100 * seg.value_counts(normalize=True).sort_index()).round(1).values,
         "churn_rate": churn.groupby(seg).mean().reindex(z.index).values,
         "avg_satisfaction": sat_c.groupby(seg).mean().reindex(z.index).values,
         "defining_traits": [traits[g_] for g_ in z.index]})
 long = prof.stack().rename("segment_mean").reset_index()
 long.columns = ["segment", "metric", "segment_mean"]
 long["overall_mean"] = long["metric"].map(overall)
 long["z_vs_overall"] = [float(z.loc[r.segment, r.metric]) if r.metric in z.columns else np.nan for r in long.itertuples()]
 segment_profile4 = long
 fig, ax = plt.subplots(1, 2, figsize=(17, 0.45 * len(pc) + 3), gridspec_kw={"width_ratios": [3, 1.3]})
 im = ax[0].imshow(z.T.values, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
 ax[0].set_xticks(range(len(z))); ax[0].set_xticklabels([f"group {g_}\n({segment_summary4.loc[segment_summary4['segment'] == g_, 'share_pct'].iloc[0]:.0f}%)" for g_ in z.index])
 ax[0].set_yticks(range(len(pc))); ax[0].set_yticklabels(pc)
 for i in range(z.shape[1]):
  for j in range(z.shape[0]):
   v = z.iloc[j, i]
   if v == v:
    ax[0].text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
 ax[0].set_title("How each group differs from the average customer (in standard deviations; red = higher, blue = lower)")
 fig.colorbar(im, ax=ax[0], fraction=0.03)
 cr = segment_summary4["churn_rate"]
 ax[1].bar(segment_summary4["segment"].astype(str), 100 * cr, color="#c0504d")
 ax[1].axhline(100 * churn.mean() if churn.notna().any() else 0, color="k", ls="--", lw=1)
 ax[1].set_xlabel("group"); ax[1].set_ylabel("churn rate (%)"); ax[1].set_title("Churn rate by group (dashed = overall)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, "obj4_segment_profile.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
allf = pd.concat(fvt4.values(), ignore_index=True) if fvt4 else pd.DataFrame()
if len(allf):
 allf.to_csv(os.path.join(OUT_DIR, "obj4_feature_vs_target.csv"), index=False)
 flag_effects4.to_csv(os.path.join(OUT_DIR, "obj4_flag_effects.csv"), index=False)
 family4.to_csv(os.path.join(OUT_DIR, "obj4_families.csv"), index=False)
if len(segment_summary4):
 segment_summary4.to_csv(os.path.join(OUT_DIR, "obj4_segment_summary.csv"), index=False)
 segment_profile4.to_csv(os.path.join(OUT_DIR, "obj4_segment_profile.csv"), index=False)
for t_, d in fvt4.items():
 print(f"\n=== {t_} (model: {models[t_]['best_name']}) | top drivers ===")
 for r in d.head(6).itertuples():
  print("  ", r.reading)
 print("   by family:", "; ".join(f"{r.family} {r.importance_share_pct:.0f}%" for r in family4[family4["task"] == t_].head(4).itertuples()))
if len(flag_effects4):
 print("\n=== Condition flags: outcome when ON vs OFF (all rows) ===")
 try:
  from IPython.display import display
  display(flag_effects4.groupby("task").head(8))
 except Exception:
  print(flag_effects4.groupby("task").head(8).to_string(index=False))
if len(segment_summary4):
 print(f"\n=== Customer groups ({models['Customer_Segmentation']['best_name']}) ===")
 for r in segment_summary4.itertuples():
  print(f"   group {r.segment}: {r.customers:,} customers ({r.share_pct:.0f}%) | churn {100 * r.churn_rate:.0f}% | satisfaction {r.avg_satisfaction:.1f} | {r.defining_traits}"
   if r.churn_rate == r.churn_rate and r.avg_satisfaction == r.avg_satisfaction else
   f"   group {r.segment}: {r.customers:,} customers ({r.share_pct:.0f}%) | {r.defining_traits}")
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and (len(allf) or len(segment_summary4)):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if v is None or pd.isna(v) else float(v)
  if len(allf):
   cur.execute("IF OBJECT_ID('dbo.bi_obj4_feature_importance') IS NOT NULL DROP TABLE dbo.bi_obj4_feature_importance")
   cur.execute("""CREATE TABLE dbo.bi_obj4_feature_importance(task NVARCHAR(40), feature NVARCHAR(120), importance_rank INT, family NVARCHAR(60), perm_importance FLOAT,
                           measure NVARCHAR(40), importance_share_pct FLOAT, native_importance FLOAT, pearson_corr FLOAT, spearman_corr FLOAT, reading NVARCHAR(400))""")
   cur.executemany("INSERT INTO dbo.bi_obj4_feature_importance VALUES (?,?,?,?,?,?,?,?,?,?,?)",
       [(r.task, r.feature, int(r.rank), r.family, f(r.perm_importance), r.measure, f(r.importance_share_pct), f(r.native_importance),
       f(r.pearson_corr), f(r.spearman_corr), r.reading[:400]) for r in allf.itertuples()])
   cur.execute("IF OBJECT_ID('dbo.bi_obj4_flag_effects') IS NOT NULL DROP TABLE dbo.bi_obj4_flag_effects")
   cur.execute("CREATE TABLE dbo.bi_obj4_flag_effects(task NVARCHAR(40), flag NVARCHAR(120), rows_on INT, share_on_pct FLOAT, outcome_on FLOAT, outcome_off FLOAT, lift FLOAT, difference FLOAT)")
   if len(flag_effects4):
    cur.executemany("INSERT INTO dbo.bi_obj4_flag_effects VALUES (?,?,?,?,?,?,?,?)",
        [(r.task, r.flag, int(r.rows_on), f(r.share_on_pct), f(r.outcome_on), f(r.outcome_off), f(r.lift), f(r.difference)) for r in flag_effects4.itertuples()])
  if len(segment_summary4):
   cur.execute("IF OBJECT_ID('dbo.bi_obj4_segment_summary') IS NOT NULL DROP TABLE dbo.bi_obj4_segment_summary")
   cur.execute("CREATE TABLE dbo.bi_obj4_segment_summary(segment INT, customers INT, share_pct FLOAT, churn_rate FLOAT, avg_satisfaction FLOAT, defining_traits NVARCHAR(300))")
   cur.executemany("INSERT INTO dbo.bi_obj4_segment_summary VALUES (?,?,?,?,?,?)",
       [(int(r.segment), int(r.customers), f(r.share_pct), f(r.churn_rate), f(r.avg_satisfaction), r.defining_traits[:300]) for r in segment_summary4.itertuples()])
   cur.execute("IF OBJECT_ID('dbo.bi_obj4_segment_profile') IS NOT NULL DROP TABLE dbo.bi_obj4_segment_profile")
   cur.execute("CREATE TABLE dbo.bi_obj4_segment_profile(segment INT, metric NVARCHAR(80), segment_mean FLOAT, overall_mean FLOAT, z_vs_overall FLOAT)")
   cur.executemany("INSERT INTO dbo.bi_obj4_segment_profile VALUES (?,?,?,?,?)",
       [(int(r.segment), r.metric, f(r.segment_mean), f(r.overall_mean), f(r.z_vs_overall)) for r in segment_profile4.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj4_feature_importance, dbo.bi_obj4_flag_effects, dbo.bi_obj4_segment_summary, dbo.bi_obj4_segment_profile (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj4_* tables:", str(e)[:150], ")")
```

#### Objective 5: route expansion

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.simplefilter("ignore")
try:
 from joblib.externals.loky import get_reusable_executor
 get_reusable_executor().shutdown(wait=True)
except Exception:
 pass
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ5 = ["Route_Margin", "Route_Incident"]
LABEL = {"Route_Margin": "net profit margin", "Route_Incident": "incident rate"}
TOP_N, N_REPEATS, N_BANDS = 12, 30, 4
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
SCALED_DIR, XY_DIR, MODEL_DIR, PRED_DIR = (os.path.join(_BASE, d) for d in ("aurelia_scaled", "aurelia_xy", "aurelia_models", "aurelia_predictions"))
OUT_DIR = os.path.join(_BASE, "aurelia_insights")
os.makedirs(OUT_DIR, exist_ok=True)
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ5):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ5 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ5):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ5:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"])
if "tasks" not in globals() or not any(t in tasks for t in TASKS_OBJ5):
 tasks = {**(tasks if "tasks" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(XY_DIR, f"{t}.pkl")) for t in TASKS_OBJ5 + ["Route_Candidates_Score"] if os.path.exists(os.path.join(XY_DIR, f"{t}.pkl"))}}
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def native_importance(model, feats):
 est = getattr(model, "regressor_", model)
 if hasattr(est, "feature_importances_"):
  return pd.Series(est.feature_importances_, index=feats)
 if hasattr(est, "coef_"):
  return pd.Series(np.abs(np.ravel(est.coef_)), index=feats)
 return pd.Series(np.nan, index=feats)
def family(col):
 c = col.lower().replace("missingindicator_", "")
 if any(k in c for k in ("search", "visitor", "quoted_fare", "demand")):
  return "Demand (searches and fares)"
 if c.startswith("dest_") and any(k in c for k in ("population", "gdp", "tourism", "business")):
  return "Destination market"
 if c.startswith("origin_") and any(k in c for k in ("population", "gdp", "tourism", "business")):
  return "Origin market"
 if any(k in c for k in ("safety", "weather")):
  return "Safety and weather"
 if any(k in c for k in ("distance", "runway", "hub")):
  return "Distance and infrastructure"
 return "Other"
def reading(task, feature, spear, share):
 if spear != spear:
  return f"{feature}: {share:.0f}% of the model's reliance"
 way = "higher" if spear > 0 else "lower"
 strength = "strongly" if abs(spear) >= 0.4 else "moderately" if abs(spear) >= 0.2 else "weakly"
 return f"{feature}: {share:.0f}% of the model's reliance; as it rises, {LABEL[task]} is {strength} {way} (rank corr {spear:+.2f})"
fvt5, flag_rows, fam_rows = {}, [], []
for task in TASKS_OBJ5:
 if task not in scaled or task not in models:
  print(f"{task}: missing (run steps 11 and 12 for objective 5 first), skipped"); continue
 s, m = scaled[task], models[task]
 feats = m.get("features", s["X_test"].columns.tolist())
 Xte, yte = s["X_test"][feats], s["y_test"].astype(float)
 raw = tasks[task]["X"] if task in tasks else None
 yall = (tasks[task]["y"] if task in tasks else pd.concat([s["y_train"], s["y_test"]])).astype(float)
 if raw is not None:
  raw = raw.loc[yall.index]
  pear = raw.apply(lambda c: c.corr(yall) if c.notna().sum() > 15 and c.nunique() > 1 else np.nan)
  spear = raw.apply(lambda c: c.corr(yall, method="spearman") if c.notna().sum() > 15 and c.nunique() > 1 else np.nan)
 else:
  pear = spear = pd.Series(np.nan, index=feats)
 try:
  m["best_model"].set_params(n_jobs=1)
 except Exception:
  pass
 pi = permutation_importance(m["best_model"], Xte, yte, scoring="neg_root_mean_squared_error", n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
 d = pd.DataFrame({"task": task, "feature": feats, "perm_importance": pi.importances_mean, "perm_importance_sd": pi.importances_std,
     "native_importance": native_importance(m["best_model"], feats).values,
     "pearson_corr": pear.reindex(feats).values, "spearman_corr": spear.reindex(feats).values})
 pos = d["perm_importance"].clip(lower=0)
 d["importance_share_pct"] = (100 * pos / pos.sum()).round(2) if pos.sum() > 0 else 0.0
 d = d.sort_values("perm_importance", ascending=False).reset_index(drop=True)
 d["rank"] = np.arange(1, len(d) + 1)
 d["family"] = d["feature"].map(family)
 d["measure"] = "RMSE increase when shuffled"
 d["reading"] = [reading(task, r.feature, r.spearman_corr, r.importance_share_pct) for r in d.itertuples()]
 fvt5[task] = d
 fam = d.groupby("family")["importance_share_pct"].sum().sort_values(ascending=False)
 fam_rows += [dict(task=task, family=k, importance_share_pct=float(v)) for k, v in fam.items()]
 top = d.head(TOP_N)
 fig, ax = plt.subplots(1, 2, figsize=(15, 0.42 * TOP_N + 2))
 ax[0].barh(top["feature"][::-1], top["perm_importance"][::-1], xerr=top["perm_importance_sd"][::-1], color="#4f81bd")
 ax[0].set_title(f"{task}: RMSE rise when the feature is shuffled ({len(Xte)} test routes)")
 c = d.dropna(subset=["spearman_corr"]).assign(a=lambda x: x["spearman_corr"].abs()).sort_values("a", ascending=False).head(TOP_N)
 ax[1].barh(c["feature"][::-1], c["spearman_corr"][::-1], color=["#c0504d" if v < 0 else "#4f81bd" for v in c["spearman_corr"][::-1]])
 ax[1].axvline(0, color="k", lw=.8); ax[1].set_title(f"{task}: rank correlation with {LABEL[task]} (all {len(yall)} routes)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj5_{task}_importance.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 fig, a = plt.subplots(figsize=(8, 3.4))
 a.barh(fam.index[::-1], fam.values[::-1], color="#4f81bd"); a.set_xlabel("share of the model's reliance (%)")
 a.set_title(f"{task}: which kinds of signal the model relies on")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj5_{task}_families.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 if raw is not None:
  cols = [c for c in d["feature"] if c in raw.columns][:6]
  if cols:
   fig, axes = plt.subplots(2, 3, figsize=(16, 8))
   for a, col in zip(axes.ravel(), cols):
    x = raw[col]; ok = x.notna()
    df_ = pd.DataFrame({"x": x[ok], "y": yall[ok]})
    if df_["x"].nunique() <= 4:
     g = df_.groupby("x")["y"].agg(["mean", "size"]); labels = g.index.astype(str)
    else:
     df_["b"] = pd.qcut(df_["x"], N_BANDS, duplicates="drop")
     g = df_.groupby("b")["y"].agg(["mean", "size"]); labels = [f"{iv.left:,.2f} to {iv.right:,.2f}" for iv in g.index]
    a.bar(range(len(g)), g["mean"].values, color="#4f81bd"); a.set_xticks(range(len(g))); a.set_xticklabels(labels, rotation=30, fontsize=7)
    a.axhline(yall.mean(), color="#c0504d", ls="--", lw=1); a.set_title(col, fontsize=10); a.set_ylabel(f"average {LABEL[task]}")
   fig.suptitle(f"{task}: average {LABEL[task]} across the range of the six most relied-on features (dashed = overall average)")
   fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj5_{task}_by_feature_band.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
  for col in raw.columns:
   v = raw[col].dropna().unique()
   if len(v) <= 2 and set(np.round(v, 6)).issubset({0.0, 1.0}):
    on, off = yall[raw[col] == 1], yall[raw[col] == 0]
    if len(on) >= 5 and len(off) >= 5:
     flag_rows.append(dict(task=task, flag=col, routes_on=len(on), share_on_pct=round(100 * len(on) / (len(on) + len(off)), 1),
          mean_on=float(on.mean()), mean_off=float(off.mean()), difference=float(on.mean() - off.mean())))
flag_effects5 = pd.DataFrame(flag_rows, columns=["task", "flag", "routes_on", "share_on_pct", "mean_on", "mean_off", "difference"])
family5 = pd.DataFrame(fam_rows)
margin_vs_incident = np.nan
if all(t in tasks for t in TASKS_OBJ5):
 j = pd.concat([tasks["Route_Margin"]["y"].rename("m"), tasks["Route_Incident"]["y"].rename("i")], axis=1).dropna()
 if len(j) > 10:
  margin_vs_incident = float(j["m"].corr(j["i"], method="spearman"))
tier_profile5 = pd.DataFrame()
exp_path = os.path.join(PRED_DIR, "obj5_expansion_ranking.csv")
exp = expansion if "expansion" in globals() and isinstance(expansion, pd.DataFrame) and len(expansion) else (pd.read_csv(exp_path) if os.path.exists(exp_path) else pd.DataFrame())
if len(exp) and "tier" in exp.columns:
 num = [c for c in exp.columns if pd.api.types.is_numeric_dtype(exp[c]) and c not in ("rank", "expansion_score", "rank_within_destination", "extrapolation_warning", "features_outside_training_range")
  and not c.endswith(("_low", "_high", "_model_min", "_model_max")) and exp[c].nunique() > 1]
 mu, sd = exp[num].mean(), exp[num].std().replace(0, np.nan)
 tp = exp.groupby("tier")[num].mean()
 z = (tp - mu) / sd
 tier_profile5 = z.stack().rename("z_vs_candidate_average").reset_index()
 tier_profile5.columns = ["tier", "metric", "z_vs_candidate_average"]
 tier_profile5["tier_mean"] = [float(tp.loc[r.tier, r.metric]) for r in tier_profile5.itertuples()]
 tier_profile5["candidate_mean"] = tier_profile5["metric"].map(mu)
 if "Launch first" in z.index:
  zz = z.loc[["Launch first", "Next wave", "Watch"] if all(t in z.index for t in ("Launch first", "Next wave", "Watch")) else list(z.index)].T
  fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(num) + 2))
  im = ax.imshow(zz.values, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
  ax.set_xticks(range(zz.shape[1])); ax.set_xticklabels(zz.columns); ax.set_yticks(range(len(zz))); ax.set_yticklabels(zz.index)
  for i in range(zz.shape[0]):
   for j in range(zz.shape[1]):
    v = zz.iloc[i, j]
    if v == v:
     ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8)
  ax.set_title("How each expansion tier differs from the average candidate (standard deviations)")
  fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout()
  p = os.path.join(OUT_DIR, "obj5_tier_profile.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
allf = pd.concat(fvt5.values(), ignore_index=True) if fvt5 else pd.DataFrame()
if len(allf):
 allf.to_csv(os.path.join(OUT_DIR, "obj5_feature_vs_target.csv"), index=False)
 flag_effects5.to_csv(os.path.join(OUT_DIR, "obj5_flag_effects.csv"), index=False)
 family5.to_csv(os.path.join(OUT_DIR, "obj5_families.csv"), index=False)
if len(tier_profile5):
 tier_profile5.to_csv(os.path.join(OUT_DIR, "obj5_tier_profile.csv"), index=False)
for t_, d in fvt5.items():
 print(f"\n=== {t_} (model: {models[t_]['best_name']}) | top drivers (permutation on {len(scaled[t_]['X_test'])} test routes, so read only the big gaps) ===")
 for r in d.head(6).itertuples():
  print("  ", r.reading)
 print("   by family:", "; ".join(f"{r.family} {r.importance_share_pct:.0f}%" for r in family5[family5["task"] == t_].head(4).itertuples()))
if len(flag_effects5):
 print("\n=== Yes/no flags: average outcome when ON vs OFF (all routes) ===")
 try:
  from IPython.display import display
  display(flag_effects5)
 except Exception:
  print(flag_effects5.to_string(index=False))
if margin_vs_incident == margin_vs_incident:
 way = "more profitable routes also have MORE incidents" if margin_vs_incident > 0.2 else "more profitable routes have FEWER incidents" if margin_vs_incident < -0.2 else "profit and incident rate are largely unrelated across routes"
 print(f"\nDoes profit cost safety? Rank correlation between margin and incident rate: {margin_vs_incident:+.2f} ({way}).")
if len(tier_profile5) and "Launch first" in set(tier_profile5["tier"]):
 t = tier_profile5[tier_profile5["tier"] == "Launch first"].assign(a=lambda x: x["z_vs_candidate_average"].abs()).sort_values("a", ascending=False).head(4)
 print("\nWhat sets the 'Launch first' destinations apart: " + "; ".join(f"{'higher' if r.z_vs_candidate_average > 0 else 'lower'} {r.metric.replace('_', ' ')} ({r.z_vs_candidate_average:+.1f} sd)" for r in t.itertuples()))
elif not len(tier_profile5):
 print("\n(expansion ranking not found: run step 12 first to see what sets the top destinations apart)")
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and (len(allf) or len(tier_profile5)):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if v is None or pd.isna(v) else float(v)
  if len(allf):
   cur.execute("IF OBJECT_ID('dbo.bi_obj5_feature_importance') IS NOT NULL DROP TABLE dbo.bi_obj5_feature_importance")
   cur.execute("""CREATE TABLE dbo.bi_obj5_feature_importance(task NVARCHAR(40), feature NVARCHAR(120), importance_rank INT, family NVARCHAR(60), perm_importance FLOAT,
                           importance_share_pct FLOAT, native_importance FLOAT, pearson_corr FLOAT, spearman_corr FLOAT, reading NVARCHAR(400))""")
   cur.executemany("INSERT INTO dbo.bi_obj5_feature_importance VALUES (?,?,?,?,?,?,?,?,?,?)",
       [(r.task, r.feature, int(r.rank), r.family, f(r.perm_importance), f(r.importance_share_pct), f(r.native_importance), f(r.pearson_corr),
       f(r.spearman_corr), r.reading[:400]) for r in allf.itertuples()])
   cur.execute("IF OBJECT_ID('dbo.bi_obj5_flag_effects') IS NOT NULL DROP TABLE dbo.bi_obj5_flag_effects")
   cur.execute("CREATE TABLE dbo.bi_obj5_flag_effects(task NVARCHAR(40), flag NVARCHAR(120), routes_on INT, share_on_pct FLOAT, mean_on FLOAT, mean_off FLOAT, difference FLOAT)")
   if len(flag_effects5):
    cur.executemany("INSERT INTO dbo.bi_obj5_flag_effects VALUES (?,?,?,?,?,?,?)",
        [(r.task, r.flag, int(r.routes_on), f(r.share_on_pct), f(r.mean_on), f(r.mean_off), f(r.difference)) for r in flag_effects5.itertuples()])
  if len(tier_profile5):
   cur.execute("IF OBJECT_ID('dbo.bi_obj5_expansion_profile') IS NOT NULL DROP TABLE dbo.bi_obj5_expansion_profile")
   cur.execute("CREATE TABLE dbo.bi_obj5_expansion_profile(tier NVARCHAR(20), metric NVARCHAR(80), tier_mean FLOAT, candidate_mean FLOAT, z_vs_candidate_average FLOAT)")
   cur.executemany("INSERT INTO dbo.bi_obj5_expansion_profile VALUES (?,?,?,?,?)",
       [(r.tier, r.metric, f(r.tier_mean), f(r.candidate_mean), f(r.z_vs_candidate_average)) for r in tier_profile5.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj5_feature_importance, dbo.bi_obj5_flag_effects, dbo.bi_obj5_expansion_profile (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj5_* tables:", str(e)[:150], ")")
```

---

## 17. Evaluate Model

Scripts: `python/14_evaluate_model_obj1..5_*.py`. Every model is scored on the test data and compared with its baseline.

**Results on the test set**

| Task | Metrics | Result |
|---|---|---|
| Demand_Tickets | WAPE, bias | WAPE **11.6%**, bias 2.3%. No better than the baseline (about 11%), so it adds little over the simple forecast |
| Demand_Revenue | WAPE | WAPE **62.6%** against 75% for the baseline. Better, but revenue is hard to forecast by channel |
| Flight_Delay | ROC AUC, PR AUC | Logistic Regression: ROC AUC 0.56, PR AUC 0.60 against 0.46 and 0.52 for the route-history baseline |
| Flight_Incident | ROC AUC, PR AUC | Random Forest: PR AUC 0.11 against 0.07 for the baseline. Rare events, modest signal |
| Booking_Fraud | PR AUC, recall at 5% review | Top 5% reviewed catches **87%** of fraud, with 57% precision |
| Redemption_Fraud | PR AUC, recall at 5% review | Top 5% reviewed catches **97%** of fraud, with 76.9% precision |
| Customer_Churn | ROC AUC, PR AUC, lift | XGBoost: ROC AUC 0.686, PR AUC 0.457 against 0.424 for the days-since-last-booking baseline |
| Customer_Satisfaction | RMSE, MAE, R² | XGBoost: RMSE **0.906** against 1.489 for the baseline, R² **0.63**, bias 0.004 |
| Customer_Segmentation | Silhouette, Davies-Bouldin, churn spread | Gaussian Mixture, 3 groups: silhouette 0.332, churn from 15.6% to 42.2% |

**Churn checks:** PR AUC beats the baseline by 8% and the high-risk band churns at 1.9x the average. But ROC AUC (0.686) and recall in the top 20% (33%) miss my own bars of 0.70 and 40%. Churn is a **ranking aid, not an automatic decision**.

### Charts

<img width="2323" height="634" alt="obj1_Demand_Tickets_evaluation" src="https://github.com/user-attachments/assets/04fc4157-3593-4f2f-a89a-66ac962e456c" />
</p>

<img width="1336" height="611" alt="obj1_Demand_Tickets_model_comparison" src="https://github.com/user-attachments/assets/5753ad91-01d8-4f6f-8bbe-57c2708da9ff" />
</p>

<img width="2326" height="634" alt="obj1_Demand_Revenue_evaluation" src="https://github.com/user-attachments/assets/3c11c1dd-0997-463a-a9b0-0849ba3ecd17" />
</p>

<img width="1806" height="1280" alt="obj2_Flight_Delay_evaluation" src="https://github.com/user-attachments/assets/fe53361a-30c5-4e1d-ba69-74ac8c0bd0fe" />
</p>

<img width="1806" height="1280" alt="obj2_Flight_Incident_evaluation" src="https://github.com/user-attachments/assets/e311cb60-3479-4ba4-a6aa-83f742a50473" />
</p>

<img width="2325" height="643" alt="obj2_Flight_Margin_evaluation" src="https://github.com/user-attachments/assets/1163427b-5ab4-4bb5-a757-97110d284a0e" />
</p>

<img width="1804" height="1280" alt="obj3_Booking_Fraud_evaluation" src="https://github.com/user-attachments/assets/1ef865c3-88fa-46a9-b51b-9ca75f62f54e" />
</p>

<img width="1804" height="1280" alt="obj3_Redemption_Fraud_evaluation" src="https://github.com/user-attachments/assets/8fbe2110-0864-4a53-971b-dad85c1a39c1" />
</p>

<img width="1804" height="1280" alt="obj4_Customer_Churn_evaluation" src="https://github.com/user-attachments/assets/bbe51c1d-16e3-4202-88f0-b5cb44f69e8a" />
</p>

<img width="2980" height="643" alt="obj4_Customer_Satisfaction_evaluation" src="https://github.com/user-attachments/assets/a3f4aa62-83bc-4955-b1f3-7b24b602e0cd" />
</p>

<img width="1675" height="618" alt="obj4_Customer_Segmentation_evaluation" src="https://github.com/user-attachments/assets/aee0b1ff-19ad-4d71-a4cc-21a539404bff" />
</p>

<img width="2870" height="643" alt="obj5_Route_Margin_evaluation" src="https://github.com/user-attachments/assets/98c13543-2ab7-4b7c-9618-64291a026c3d" />
</p>

<img width="2846" height="643" alt="obj5_Route_Incident_evaluation" src="https://github.com/user-attachments/assets/945b6cd1-4c8e-4459-a4b1-f256218afd06" />
</p>

<img width="1283" height="948" alt="obj5_expansion_stability" src="https://github.com/user-attachments/assets/34272186-9776-4e05-b78f-cbb83cf3d2da" />
</p>

### Code: evaluate model (Python)

#### Objective 1: sales and channel demand

```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI    = True
IMPROVE_MIN = 0.10
WAPE_MAX    = 0.20
BIAS_MAX    = 0.05
GAP_MAX     = 1.50
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ1 = ["Demand_Tickets", "Demand_Revenue"]
UNIT = {"Demand_Tickets": "tickets", "Demand_Revenue": "USD"}
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
PRED_DIR, MODEL_DIR = os.path.join(_BASE, "aurelia_predictions"), os.path.join(_BASE, "aurelia_models")
OUT_DIR = os.path.join(_BASE, "aurelia_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
if "preds" not in globals() or not any(t in preds for t in TASKS_OBJ1):
 preds = {t: pd.read_csv(os.path.join(PRED_DIR, f"obj1_{t}_test_predictions.csv"), parse_dates=["month_start"]) for t in TASKS_OBJ1
   if os.path.exists(os.path.join(PRED_DIR, f"obj1_{t}_test_predictions.csv"))}
if not preds:
 raise RuntimeError("No predictions found. Run step 12 first.")
cv_path = os.path.join(MODEL_DIR, "obj1_cv_results.csv")
cv_all = pd.concat([m["cv_table"] for m in models.values()]) if "models" in globals() and all("cv_table" in m for m in models.values()) \
 else (pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame())
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def score(y, p):
 y, p = np.asarray(y, float), np.asarray(p, float)
 e = p - y
 nz = y != 0
 ss_tot = ((y - y.mean()) ** 2).sum()
 return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
    wape=float(np.abs(e).sum() / np.abs(y).sum()) if np.abs(y).sum() else np.nan,
    smape=float(np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p) + 1e-9))),
    mape=float(np.mean(np.abs(e[nz] / y[nz]))) if nz.any() else np.nan,
    r2=float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan,
    bias=float(e.mean()), bias_pct=float(e.mean() / y.mean()) if y.mean() else np.nan, n=int(len(y)))
rows, ch_rows, mo_rows, verdicts = [], [], [], []
for task, d in preds.items():
 d = d.copy()
 pred_cols = {"Winner: " + str(d["model"].iloc[0]): "predicted"}
 for c in d.columns:
  if c.startswith("pred_") and c[5:].replace("_", " ").lower() != str(d["model"].iloc[0]).lower():
   pred_cols[c[5:].replace("_", " ").title()] = c
 if "baseline_last_month" in d: pred_cols["Baseline: last month"] = "baseline_last_month"
 if "baseline_same_month_ly" in d: pred_cols["Baseline: same month last year"] = "baseline_same_month_ly"
 common = d.dropna(subset=list(pred_cols.values()) + ["actual"])
 base = common if len(common) >= 10 else d
 print(f"\n=== {task} ({UNIT[task]}): {len(d)} test rows, {len(base)} rows compared on the same footing ===")
 for label, col in pred_cols.items():
  sub = base.dropna(subset=[col, "actual"])
  sc = score(sub["actual"], sub[col])
  rows.append(dict(task=task, model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **sc))
 m = pd.DataFrame([r for r in rows if r["task"] == task]).sort_values("rmse").reset_index(drop=True)
 w = d.assign(err=d["predicted"] - d["actual"], abs_err=(d["predicted"] - d["actual"]).abs())
 ch = w.groupby("channel").agg(actual=("actual", "sum"), predicted=("predicted", "sum"), abs_err=("abs_err", "sum"), bias=("err", "mean"), rows=("actual", "size")).reset_index()
 ch["wape"] = ch["abs_err"] / ch["actual"]; ch["bias_pct_of_actual"] = (ch["predicted"] - ch["actual"]) / ch["actual"]
 ch.insert(0, "task", task); ch_rows.append(ch)
 mo = w.groupby("month_start").agg(actual=("actual", "sum"), predicted=("predicted", "sum"), abs_err=("abs_err", "sum")).reset_index()
 mo["total_error_pct"] = (mo["predicted"] - mo["actual"]) / mo["actual"]; mo["wape"] = mo["abs_err"] / mo["actual"]
 mo.insert(0, "task", task); mo_rows.append(mo)
 win = m[m["kind"] == "winner"].iloc[0]
 bases = m[m["kind"] == "baseline"]
 best_base = bases["rmse"].min() if len(bases) else np.nan
 improve = 1 - win["rmse"] / best_base if best_base == best_base else np.nan
 cvr = cv_all.loc[(cv_all.get("task") == task) & (cv_all.get("kind") == "model"), "cv_rmse"].min() if len(cv_all) and "task" in cv_all else np.nan
 gap = win["rmse"] / cvr if cvr == cvr and cvr > 0 else np.nan
 checks = [("Beats best baseline on RMSE by >= %d%%" % (IMPROVE_MIN * 100), improve, improve >= IMPROVE_MIN if improve == improve else None, f"{improve:.0%}" if improve == improve else "no baseline"),
   ("WAPE <= %d%%" % (WAPE_MAX * 100), win["wape"], win["wape"] <= WAPE_MAX, f"{win['wape']:.1%}"),
   ("Average bias within %d%% of mean actual" % (BIAS_MAX * 100), win["bias_pct"], abs(win["bias_pct"]) <= BIAS_MAX, f"{win['bias_pct']:+.1%}"),
   (f"Test RMSE <= {GAP_MAX}x cross-validated RMSE", gap, gap <= GAP_MAX if gap == gap else None, f"{gap:.2f}x" if gap == gap else "n/a")]
 for name, val, ok, shown in checks:
  verdicts.append(dict(task=task, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(1, 3, figsize=(18, 5))
 ax[0].scatter(d["actual"], d["predicted"], s=18, alpha=.6, color="#4f81bd")
 lim = [min(d["actual"].min(), d["predicted"].min()), max(d["actual"].max(), d["predicted"].max())]
 ax[0].plot(lim, lim, color="#c0504d", ls="--"); ax[0].set_xlabel("actual"); ax[0].set_ylabel("predicted"); ax[0].set_title(f"{task}: predicted vs actual (dashed = perfect)")
 ax[1].bar(mo["month_start"].dt.strftime("%Y-%m"), 100 * mo["total_error_pct"], color=["#c0504d" if v > 0 else "#4f81bd" for v in mo["total_error_pct"]])
 ax[1].axhline(0, color="k", lw=.8); ax[1].set_title("Total forecast error by month (%, + = over-forecast)"); ax[1].tick_params(axis="x", rotation=45)
 cs = ch.sort_values("wape")
 ax[2].barh(cs["channel"], 100 * cs["wape"], color="#4f81bd"); ax[2].set_title("Forecast error by channel (WAPE %)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj1_{task}_evaluation.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 fig, ax = plt.subplots(figsize=(10, 0.55 * len(m) + 1.5))
 mm = m.sort_values("rmse", ascending=False)
 ax.barh(mm["model"], mm["rmse"], color=["#c0504d" if k == "baseline" else ("#2e7d32" if k == "winner" else "#4f81bd") for k in mm["kind"]])
 ax.set_title(f"{task}: test RMSE by model (green = winner, red = simple baselines; shorter is better)")
 fig.tight_layout(); p = os.path.join(OUT_DIR, f"obj1_{task}_model_comparison.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(p)
 fmt = m.copy()
 for c in ("wape", "smape", "mape", "bias_pct"):
  fmt[c] = (100 * fmt[c]).round(1)
 for c in ("rmse", "mae", "bias"):
  fmt[c] = fmt[c].round(2)
 fmt["r2"] = fmt["r2"].round(3)
 fmt = fmt.rename(columns={"wape": "wape_%", "smape": "smape_%", "mape": "mape_%", "bias_pct": "bias_%"})
 print(fmt[["model", "kind", "rmse", "mae", "wape_%", "smape_%", "r2", "bias", "bias_%", "n"]].to_string(index=False))
metrics = pd.DataFrame(rows)
by_channel, by_month, verdict = pd.concat(ch_rows, ignore_index=True), pd.concat(mo_rows, ignore_index=True), pd.DataFrame(verdicts)
metrics.to_csv(os.path.join(OUT_DIR, "obj1_model_metrics.csv"), index=False)
by_channel.to_csv(os.path.join(OUT_DIR, "obj1_error_by_channel.csv"), index=False)
by_month.to_csv(os.path.join(OUT_DIR, "obj1_error_by_month.csv"), index=False)
verdict.to_csv(os.path.join(OUT_DIR, "obj1_verdict.csv"), index=False)
print("\n=== VERDICT ===")
try:
 from IPython.display import display
 display(verdict)
except Exception:
 print(verdict.to_string(index=False))
for task in preds:
 v = verdict[verdict["task"] == task]
 n_fail = int((v["passed"] == "FAIL").sum())
 print(f"{task}: " + ("passes every check, ready to use for planning." if n_fail == 0 else f"{n_fail} check(s) failed, see the table; improve features or model before relying on it."))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI:
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if pd.isna(v) else float(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj1_model_metrics') IS NOT NULL DROP TABLE dbo.bi_obj1_model_metrics")
  cur.execute("CREATE TABLE dbo.bi_obj1_model_metrics(task NVARCHAR(40), model NVARCHAR(80), kind NVARCHAR(12), rmse FLOAT, mae FLOAT, wape FLOAT, smape FLOAT, mape FLOAT, r2 FLOAT, bias FLOAT, bias_pct FLOAT, n_rows INT)")
  cur.executemany("INSERT INTO dbo.bi_obj1_model_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
      [(r.task, r.model, r.kind, f(r.rmse), f(r.mae), f(r.wape), f(r.smape), f(r.mape), f(r.r2), f(r.bias), f(r.bias_pct), int(r.n)) for r in metrics.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj1_error_by_channel') IS NOT NULL DROP TABLE dbo.bi_obj1_error_by_channel")
  cur.execute("CREATE TABLE dbo.bi_obj1_error_by_channel(task NVARCHAR(40), channel NVARCHAR(60), actual FLOAT, predicted FLOAT, abs_err FLOAT, bias FLOAT, rows_n INT, wape FLOAT, bias_pct_of_actual FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj1_error_by_channel VALUES (?,?,?,?,?,?,?,?,?)",
      [(r.task, str(r.channel), f(r.actual), f(r.predicted), f(r.abs_err), f(r.bias), int(r.rows), f(r.wape), f(r.bias_pct_of_actual)) for r in by_channel.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj1_error_by_month') IS NOT NULL DROP TABLE dbo.bi_obj1_error_by_month")
  cur.execute("CREATE TABLE dbo.bi_obj1_error_by_month(task NVARCHAR(40), month_start DATE, actual FLOAT, predicted FLOAT, abs_err FLOAT, total_error_pct FLOAT, wape FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj1_error_by_month VALUES (?,?,?,?,?,?,?)",
      [(r.task, pd.Timestamp(r.month_start).date(), f(r.actual), f(r.predicted), f(r.abs_err), f(r.total_error_pct), f(r.wape)) for r in by_month.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj1_model_metrics, dbo.bi_obj1_error_by_channel, dbo.bi_obj1_error_by_month (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj1_* tables:", str(e)[:150], ")")
```

#### Objective 2: operational safety and profit margin

```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, roc_curve,
       mean_squared_error, mean_absolute_error)
warnings.filterwarnings("ignore")
WRITE_BI = True
MIN_ROC_AUC, MIN_LIFT, MIN_BEAT_BASELINE, MIN_CV_KEEP, MIN_BAND_RATIO = 0.70, 2.0, 0.05, 0.80, 2.0
MIN_RMSE_GAIN, MIN_R2, MAX_BIAS_SD, MAX_CV_GAP = 0.10, 0.20, 0.10, 1.50
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ2 = {"Flight_Delay": "classification", "Flight_Incident": "classification", "Flight_Margin": "regression"}
SHARES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
PRED_DIR, MODEL_DIR = os.path.join(_BASE, "aurelia_predictions"), os.path.join(_BASE, "aurelia_models")
OUT_DIR = os.path.join(_BASE, "aurelia_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
if "preds" not in globals() or not any(t in preds for t in TASKS_OBJ2):
 preds = {t: pd.read_csv(os.path.join(PRED_DIR, f"obj2_{t}_test_predictions.csv")) for t in TASKS_OBJ2
   if os.path.exists(os.path.join(PRED_DIR, f"obj2_{t}_test_predictions.csv"))}
if not any(t in preds for t in TASKS_OBJ2):
 raise RuntimeError("No objective 2 predictions found. Run step 12 first.")
cv_path = os.path.join(MODEL_DIR, "obj2_cv_results.csv")
if "models" in globals() and all("cv_table" in models[t] for t in TASKS_OBJ2 if t in models):
 cv_all = pd.concat([models[t]["cv_table"] for t in TASKS_OBJ2 if t in models])
else:
 cv_all = pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame()
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def clf_scores(y, p):
 y, p = np.asarray(y, int), np.asarray(p, float)
 cls = (p >= 0.5).astype(int)
 tp, fp, fn = int(((cls == 1) & (y == 1)).sum()), int(((cls == 1) & (y == 0)).sum()), int(((cls == 0) & (y == 1)).sum())
 prec, rec = (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan)
 base = y.mean()
 ap = average_precision_score(y, p)
 return dict(base_rate=float(base), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(ap), lift=float(ap / base) if base else np.nan,
    brier=float(brier_score_loss(y, np.clip(p, 0, 1))), precision_05=prec, recall_05=rec,
    f1_05=float(2 * prec * rec / (prec + rec)) if prec == prec and rec == rec and (prec + rec) > 0 else np.nan,
    flagged_05_pct=float(100 * cls.mean()), n=int(len(y)), positives=int(y.sum()))
def reg_scores(y, p):
 y, p = np.asarray(y, float), np.asarray(p, float)
 e = p - y
 ss = ((y - y.mean()) ** 2).sum()
 return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan,
    bias=float(e.mean()), within_5pp=float(np.mean(np.abs(e) <= 0.05)), n=int(len(y)))
rows, op_rows, band_rows, verdicts = [], [], [], []
for task, kind in TASKS_OBJ2.items():
 if task not in preds:
  continue
 d = preds[task].copy()
 winner = str(d["model"].iloc[0])
 cols = {f"Winner: {winner}": "predicted"}
 for c in d.columns:
  if c.startswith("pred_"):
   cols[c[5:].replace("_", " ").title()] = c
 if "baseline_route_history" in d: cols["Baseline: route history"] = "baseline_route_history"
 if "baseline_train_mean" in d: cols["Baseline: train mean"] = "baseline_train_mean"
 base = d.dropna(subset=list(cols.values()) + ["actual"])
 base = base if len(base) >= 50 else d
 print(f"\n=== {task} ({kind}): {len(d):,} test flights, {len(base):,} compared on the same footing ===")
 task_rows = []
 for label, col in cols.items():
  sub = base.dropna(subset=[col, "actual"])
  if kind == "classification" and sub["actual"].nunique() < 2:
   continue
  sc = clf_scores(sub["actual"], sub[col]) if kind == "classification" else reg_scores(sub["actual"], sub[col])
  r = dict(task=task, model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **sc)
  task_rows.append(r); rows.append(r)
 m = pd.DataFrame(task_rows)
 if m.empty:
  print("   only one class in the test flights, cannot score this task"); continue
 win = m[m["kind"] == "winner"].iloc[0]
 cv_task = cv_all[(cv_all.get("task") == task) & (cv_all.get("kind") == "model")] if len(cv_all) and "task" in cv_all else pd.DataFrame()
 if kind == "classification":
  y, p = d["actual"].astype(int).values, d["predicted"].values
  order = np.argsort(-p); pos = y.sum()
  for sh in SHARES:
   k = max(1, int(round(sh * len(y)))); thr = p[order][k - 1]; tp = int(y[order][:k].sum())
   op_rows.append(dict(task=task, flag_share_pct=100 * sh, threshold=float(thr), flights_flagged=k, events_caught=tp, events_total=int(pos),
        precision=tp / k, recall=tp / pos if pos else np.nan, lift=(tp / k) / y.mean() if y.mean() else np.nan, false_alarms=k - tp))
  ops = pd.DataFrame([o for o in op_rows if o["task"] == task])
  bt = d.groupby("risk_band").agg(flights=("actual", "size"), events=("actual", "sum"), event_rate=("actual", "mean")).reindex(["High", "Medium", "Low"]).reset_index()
  bt["share_of_all_events_pct"] = 100 * bt["events"] / max(pos, 1); bt.insert(0, "task", task); band_rows.append(bt)
  hi_ratio = float(bt.loc[bt["risk_band"] == "High", "event_rate"].iloc[0] / y.mean()) if y.mean() else np.nan
  rb = m[m["kind"] == "baseline"]
  beat = (win["pr_auc"] / rb["pr_auc"].max() - 1) if len(rb) else np.nan
  cvp = cv_task["cv_primary"].max() if len(cv_task) else np.nan
  keep = win["pr_auc"] / cvp if cvp == cvp and cvp > 0 else np.nan
  checks = [(f"ROC-AUC >= {MIN_ROC_AUC}", f"{win['roc_auc']:.3f}", win["roc_auc"] >= MIN_ROC_AUC),
    (f"PR-AUC at least {MIN_LIFT:.0f}x the base rate", f"{win['lift']:.1f}x", win["lift"] >= MIN_LIFT),
    (f"Beats route-history baseline PR-AUC by >= {MIN_BEAT_BASELINE:.0%}", f"{beat:+.0%}" if beat == beat else "no baseline", None if beat != beat else beat >= MIN_BEAT_BASELINE),
    (f"Test PR-AUC keeps >= {MIN_CV_KEEP:.0%} of cross-validated PR-AUC", f"{keep:.0%}" if keep == keep else "n/a", None if keep != keep else keep >= MIN_CV_KEEP),
    (f"High-risk band event rate >= {MIN_BAND_RATIO:.0f}x overall", f"{hi_ratio:.1f}x", hi_ratio >= MIN_BAND_RATIO)]
  fig, ax = plt.subplots(2, 2, figsize=(14, 10))
  for label, col in cols.items():
   sub = base.dropna(subset=[col, "actual"])
   pr, rc, _ = precision_recall_curve(sub["actual"], sub[col]); fpr, tpr, _ = roc_curve(sub["actual"], sub[col])
   lw, st = (2.6, "-") if label.startswith("Winner") else (1.2, "--" if label.startswith("Baseline") else ":")
   ax[0][0].plot(rc, pr, lw=lw, ls=st, label=label); ax[0][1].plot(fpr, tpr, lw=lw, ls=st, label=label)
  ax[0][0].axhline(y.mean(), color="grey", ls=":"); ax[0][0].set_xlabel("recall"); ax[0][0].set_ylabel("precision"); ax[0][0].set_title("Precision-recall (dotted grey = base rate)"); ax[0][0].legend(fontsize=7)
  ax[0][1].plot([0, 1], [0, 1], color="grey", ls=":"); ax[0][1].set_xlabel("false positive rate"); ax[0][1].set_ylabel("true positive rate"); ax[0][1].set_title("ROC curve")
  cal = pd.DataFrame({"p": p, "y": y}); cal["b"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False)
  cg = cal.groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
  ax[1][0].plot(cg["p"], cg["y"], marker="o"); ax[1][0].plot([0, max(cg["p"].max(), cg["y"].max())] * 1, [0, max(cg["p"].max(), cg["y"].max())], color="#c0504d", ls="--")
  ax[1][0].set_xlabel("predicted probability (decile average)"); ax[1][0].set_ylabel("actual event rate"); ax[1][0].set_title("Calibration (on the dashed line = probabilities are honest)")
  ax[1][1].bar(bt["risk_band"], 100 * bt["event_rate"], color=["#c0504d", "#e6a23c", "#4f81bd"]); ax[1][1].axhline(100 * y.mean(), color="k", ls="--", lw=1)
  for i, r in enumerate(bt.itertuples()):
   ax[1][1].text(i, 100 * r.event_rate, f"{100 * r.event_rate:.1f}%\n({r.share_of_all_events_pct:.0f}% of all events)", ha="center", va="bottom", fontsize=9)
  ax[1][1].set_ylabel("actual event rate (%)"); ax[1][1].set_title("Real event rate inside each risk band (dashed = overall)")
  fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
  pth = os.path.join(OUT_DIR, f"obj2_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
  shown = m[["model", "kind", "roc_auc", "pr_auc", "lift", "brier", "precision_05", "recall_05", "f1_05", "n"]].round(3)
  print(shown.sort_values("pr_auc", ascending=False).to_string(index=False))
  print("\n   Operating points (flag the highest-risk flights):")
  print(ops[["flag_share_pct", "flights_flagged", "events_caught", "events_total", "precision", "recall", "lift", "false_alarms"]].round(3).to_string(index=False))
 else:
  y, p = d["actual"].values, d["predicted"].values
  rb = m[m["kind"] == "baseline"]
  gain = 1 - win["rmse"] / rb["rmse"].min() if len(rb) else np.nan
  cvr = cv_task["cv_primary"].min() if len(cv_task) else np.nan
  gap = win["rmse"] / cvr if cvr == cvr and cvr > 0 else np.nan
  sd = float(np.std(y))
  loss_true, loss_pred = (y < 0), (p < 0)
  tp = int((loss_true & loss_pred).sum())
  lp, lr = (tp / loss_pred.sum() if loss_pred.sum() else np.nan), (tp / loss_true.sum() if loss_true.sum() else np.nan)
  band = d.assign(err=d["predicted"] - d["actual"]).groupby("risk_band").agg(flights=("actual", "size"), actual_margin=("actual", "mean"), predicted_margin=("predicted", "mean"),
                     loss_rate=("actual", lambda s: float((s < 0).mean()))).reindex(["High", "Medium", "Low"]).reset_index()
  band.insert(0, "task", task); band_rows.append(band)
  checks = [(f"RMSE at least {MIN_RMSE_GAIN:.0%} below the train-average baseline", f"{gain:.0%}" if gain == gain else "no baseline", None if gain != gain else gain >= MIN_RMSE_GAIN),
    (f"R2 >= {MIN_R2}", f"{win['r2']:.3f}", win["r2"] >= MIN_R2),
    (f"|bias| <= {MAX_BIAS_SD:.0%} of the spread of actual margins", f"{abs(win['bias']) / sd:.1%}" if sd else "n/a", abs(win["bias"]) <= MAX_BIAS_SD * sd if sd else None),
    (f"Test RMSE <= {MAX_CV_GAP}x cross-validated RMSE", f"{gap:.2f}x" if gap == gap else "n/a", None if gap != gap else gap <= MAX_CV_GAP)]
  fig, ax = plt.subplots(1, 3, figsize=(18, 5))
  ax[0].scatter(y, p, s=6, alpha=.35, color="#4f81bd"); lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax[0].plot(lim, lim, color="#c0504d", ls="--")
  ax[0].set_xlabel("actual margin"); ax[0].set_ylabel("predicted margin"); ax[0].set_title("Predicted vs actual (dashed = perfect)")
  ax[1].hist(p - y, bins=50, color="#4f81bd"); ax[1].axvline(0, color="k", lw=1); ax[1].set_title("Errors (predicted - actual margin)")
  mm = m.sort_values("rmse", ascending=False)
  ax[2].barh(mm["model"], mm["rmse"], color=["#c0504d" if k == "baseline" else ("#2e7d32" if k == "winner" else "#4f81bd") for k in mm["kind"]]); ax[2].set_title("Test RMSE by model (shorter is better)")
  fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
  pth = os.path.join(OUT_DIR, f"obj2_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
  print(m[["model", "kind", "rmse", "mae", "r2", "bias", "within_5pp", "n"]].round(4).sort_values("rmse").to_string(index=False))
  print(f"\n   Loss-making flights: model flags {int(loss_pred.sum())}, catches {tp} of {int(loss_true.sum())} real losses "
   f"(precision {lp:.0%}, recall {lr:.0%})" if lp == lp and lr == lr else "\n   Loss-making flights: too few to score")
  print(band.round(3).to_string(index=False))
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=winner, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
metrics2 = pd.DataFrame(rows)
op_points = pd.DataFrame(op_rows)
band_table = pd.concat(band_rows, ignore_index=True) if band_rows else pd.DataFrame()
verdict2 = pd.DataFrame(verdicts)
metrics2.to_csv(os.path.join(OUT_DIR, "obj2_model_metrics.csv"), index=False)
op_points.to_csv(os.path.join(OUT_DIR, "obj2_operating_points.csv"), index=False)
band_table.to_csv(os.path.join(OUT_DIR, "obj2_risk_bands.csv"), index=False)
verdict2.to_csv(os.path.join(OUT_DIR, "obj2_verdict.csv"), index=False)
print("\n=== VERDICT ===")
try:
 from IPython.display import display
 display(verdict2)
except Exception:
 print(verdict2.to_string(index=False))
for t in TASKS_OBJ2:
 v = verdict2[verdict2["task"] == t]
 if len(v):
  nf = int((v["passed"] == "FAIL").sum())
  print(f"{t}: " + ("passes every check." if nf == 0 else f"{nf} check(s) failed. Use it as a ranking / screening aid, not an automatic decision, and say so in the README."))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(metrics2):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_model_metrics') IS NOT NULL DROP TABLE dbo.bi_obj2_model_metrics")
  cur.execute("""CREATE TABLE dbo.bi_obj2_model_metrics(task NVARCHAR(40), model NVARCHAR(80), kind NVARCHAR(12), n_rows INT, base_rate FLOAT, roc_auc FLOAT, pr_auc FLOAT, lift FLOAT,
                       brier FLOAT, precision_05 FLOAT, recall_05 FLOAT, f1_05 FLOAT, rmse FLOAT, mae FLOAT, r2 FLOAT, bias FLOAT, within_5pp FLOAT)""")
  g = lambda r, k: f(getattr(r, k, np.nan))
  cur.executemany("INSERT INTO dbo.bi_obj2_model_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
      [(r.task, r.model, r.kind, int(r.n), g(r, "base_rate"), g(r, "roc_auc"), g(r, "pr_auc"), g(r, "lift"), g(r, "brier"), g(r, "precision_05"), g(r, "recall_05"),
      g(r, "f1_05"), g(r, "rmse"), g(r, "mae"), g(r, "r2"), g(r, "bias"), g(r, "within_5pp")) for r in metrics2.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_operating_points') IS NOT NULL DROP TABLE dbo.bi_obj2_operating_points")
  cur.execute("CREATE TABLE dbo.bi_obj2_operating_points(task NVARCHAR(40), flag_share_pct FLOAT, threshold FLOAT, flights_flagged INT, events_caught INT, events_total INT, precision_ FLOAT, recall FLOAT, lift FLOAT, false_alarms INT)")
  if len(op_points):
   cur.executemany("INSERT INTO dbo.bi_obj2_operating_points VALUES (?,?,?,?,?,?,?,?,?,?)",
       [(r.task, f(r.flag_share_pct), f(r.threshold), int(r.flights_flagged), int(r.events_caught), int(r.events_total), f(r.precision), f(r.recall), f(r.lift), int(r.false_alarms)) for r in op_points.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj2_risk_bands') IS NOT NULL DROP TABLE dbo.bi_obj2_risk_bands")
  cur.execute("CREATE TABLE dbo.bi_obj2_risk_bands(task NVARCHAR(40), risk_band NVARCHAR(10), flights INT, event_rate FLOAT, share_of_all_events_pct FLOAT, actual_margin FLOAT, predicted_margin FLOAT, loss_rate FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj2_risk_bands VALUES (?,?,?,?,?,?,?,?)",
      [(r.task, r.risk_band, int(r.flights), g(r, "event_rate"), g(r, "share_of_all_events_pct"), g(r, "actual_margin"), g(r, "predicted_margin"), g(r, "loss_rate")) for r in band_table.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj2_model_metrics, dbo.bi_obj2_operating_points, dbo.bi_obj2_risk_bands (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj2_* tables:", str(e)[:150], ")")
```

#### Objective 3: booking and account fraud

```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, roc_curve
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ3 = ["Booking_Fraud", "Redemption_Fraud"]
MIN_ROC_AUC, MIN_LIFT, MIN_BEAT_LEGACY, MIN_CV_KEEP, MIN_BAND_RATIO, MIN_RECALL_AT_5 = 0.80, 3.0, 0.05, 0.80, 5.0, 0.40
REVIEW_SHARE = 0.05
LOSS_PER_MISSED_FRAUD_USD = {"Booking_Fraud": 450.0, "Redemption_Fraud": 250.0}
COST_PER_REVIEW_USD = 6.0
SHARES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
PRED_DIR, MODEL_DIR = os.path.join(_BASE, "aurelia_predictions"), os.path.join(_BASE, "aurelia_models")
OUT_DIR = os.path.join(_BASE, "aurelia_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
if "preds" not in globals() or not any(t in preds for t in TASKS_OBJ3):
 preds = {**(preds if "preds" in globals() else {}),
   **{t: pd.read_csv(os.path.join(PRED_DIR, f"obj3_{t}_test_predictions.csv")) for t in TASKS_OBJ3
    if os.path.exists(os.path.join(PRED_DIR, f"obj3_{t}_test_predictions.csv"))}}
if not any(t in preds for t in TASKS_OBJ3):
 raise RuntimeError("No objective 3 predictions found. Run step 12 first.")
cv_path = os.path.join(MODEL_DIR, "obj3_cv_results.csv")
if "models" in globals() and all("cv_table" in models[t] for t in TASKS_OBJ3 if t in models) and any(t in models for t in TASKS_OBJ3):
 cv_all = pd.concat([models[t]["cv_table"] for t in TASKS_OBJ3 if t in models])
else:
 cv_all = pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame()
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def recall_at(y, p, share):
 k = max(1, int(round(share * len(y))))
 top = np.argsort(-np.asarray(p), kind="stable")[:k]
 return float(np.asarray(y)[top].sum() / np.asarray(y).sum()) if np.asarray(y).sum() else np.nan
def scores(y, p):
 y, p = np.asarray(y, int), np.asarray(p, float)
 cls = (p >= 0.5).astype(int)
 tp, fp, fn = int(((cls == 1) & (y == 1)).sum()), int(((cls == 1) & (y == 0)).sum()), int(((cls == 0) & (y == 1)).sum())
 prec, rec = (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan)
 base = y.mean()
 ap = average_precision_score(y, p)
 k = max(1, int(round(REVIEW_SHARE * len(y))))
 top = np.argsort(-p, kind="stable")[:k]
 return dict(base_rate=float(base), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(ap), lift=float(ap / base) if base else np.nan,
    recall_at_5pct=recall_at(y, p, REVIEW_SHARE), precision_at_5pct=float(y[top].mean()),
    brier=float(brier_score_loss(y, np.clip(p, 0, 1))), precision_05=prec, recall_05=rec,
    f1_05=float(2 * prec * rec / (prec + rec)) if prec == prec and rec == rec and (prec + rec) > 0 else np.nan,
    n=int(len(y)), fraud_cases=int(y.sum()))
rows, op_rows, band_rows, verdicts = [], [], [], []
for task in TASKS_OBJ3:
 if task not in preds:
  continue
 d = preds[task].copy()
 winner = str(d["model"].iloc[0])
 cols = {f"Winner: {winner}": "predicted"}
 for c in d.columns:
  if c.startswith("pred_"):
   cols[c[5:].replace("_", " ").title()] = c
 if "legacy_score" in d:
  cols["Baseline: legacy rule engine"] = "legacy_score"
 same = d.dropna(subset=list(cols.values()) + ["actual"])
 same = same if len(same) >= 50 else d
 y_all, p_all = d["actual"].astype(int).values, d["predicted"].values
 if len(np.unique(y_all)) < 2:
  print(f"\n{task}: only one class in the test rows, cannot score"); continue
 print(f"\n=== {task}: {len(d):,} test rows, {int(y_all.sum()):,} fraud cases ({100 * y_all.mean():.2f}%), {len(same):,} compared on the same footing ===")
 task_rows = []
 for label, col in cols.items():
  sub = same.dropna(subset=[col, "actual"])
  if sub["actual"].nunique() < 2:
   continue
  r = dict(task=task, model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **scores(sub["actual"], sub[col]))
  task_rows.append(r); rows.append(r)
 m = pd.DataFrame(task_rows)
 win = m[m["kind"] == "winner"].iloc[0]
 leg = m[m["kind"] == "baseline"]
 pos, order = int(y_all.sum()), np.argsort(-p_all, kind="stable")
 loss = LOSS_PER_MISSED_FRAUD_USD[task]
 for sh in SHARES:
  k = max(1, int(round(sh * len(y_all)))); tp = int(y_all[order][:k].sum())
  op_rows.append(dict(task=task, review_share_pct=100 * sh, threshold=float(p_all[order][k - 1]), cases_reviewed=k, fraud_caught=tp, fraud_total=pos,
       precision=tp / k, recall=tp / pos, lift=(tp / k) / y_all.mean(), false_alarms=k - tp,
       net_benefit_usd=tp * loss - k * COST_PER_REVIEW_USD))
 ops = pd.DataFrame([o for o in op_rows if o["task"] == task])
 grid = [(sh, int(y_all[order][:max(1, int(round(sh * len(y_all))))].sum()) * loss - max(1, int(round(sh * len(y_all)))) * COST_PER_REVIEW_USD) for sh in np.arange(0.01, 0.31, 0.01)]
 best_sh, best_nb = max(grid, key=lambda g: g[1])
 bt = d.groupby("risk_band").agg(cases=("actual", "size"), fraud_cases=("actual", "sum"), fraud_rate=("actual", "mean")).reindex(["High", "Medium", "Low"]).reset_index()
 bt["share_of_all_fraud_pct"] = 100 * bt["fraud_cases"] / max(pos, 1); bt.insert(0, "task", task); band_rows.append(bt)
 hi_ratio = float(bt.loc[bt["risk_band"] == "High", "fraud_rate"].iloc[0] / y_all.mean())
 beat = (win["pr_auc"] / leg["pr_auc"].max() - 1) if len(leg) else np.nan
 cvt = cv_all[(cv_all["task"] == task) & (cv_all["model"] == winner)] if len(cv_all) and "task" in cv_all and "model" in cv_all else pd.DataFrame()
 cvp = float(cvt["cv_primary"].iloc[0]) if len(cvt) else np.nan
 keep = win["pr_auc"] / cvp if cvp == cvp and cvp > 0 else np.nan
 checks = [(f"ROC-AUC >= {MIN_ROC_AUC}", f"{win['roc_auc']:.3f}", win["roc_auc"] >= MIN_ROC_AUC),
   (f"PR-AUC at least {MIN_LIFT:.0f}x the fraud rate", f"{win['lift']:.1f}x", win["lift"] >= MIN_LIFT),
   (f"Recall at 5% review >= {MIN_RECALL_AT_5:.0%}", f"{win['recall_at_5pct']:.0%}", win["recall_at_5pct"] >= MIN_RECALL_AT_5),
   (f"Beats the legacy rule engine's PR-AUC by >= {MIN_BEAT_LEGACY:.0%}", f"{beat:+.0%}" if beat == beat else "no legacy score", None if beat != beat else beat >= MIN_BEAT_LEGACY),
   (f"Test PR-AUC keeps >= {MIN_CV_KEEP:.0%} of cross-validated PR-AUC", f"{keep:.0%}" if keep == keep else "n/a", None if keep != keep else keep >= MIN_CV_KEEP),
   (f"High-risk band fraud rate >= {MIN_BAND_RATIO:.0f}x overall", f"{hi_ratio:.1f}x", hi_ratio >= MIN_BAND_RATIO)]
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=winner, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(2, 2, figsize=(14, 10))
 for label, col in cols.items():
  sub = same.dropna(subset=[col, "actual"])
  if sub["actual"].nunique() < 2:
   continue
  pr, rc, _ = precision_recall_curve(sub["actual"], sub[col]); fpr, tpr, _ = roc_curve(sub["actual"], sub[col])
  lw, st = (2.6, "-") if label.startswith("Winner") else (1.4, "--") if label.startswith("Baseline") else (1.0, ":")
  o = np.argsort(-sub[col].values, kind="stable"); cum = np.cumsum(sub["actual"].values[o]) / sub["actual"].sum()
  ax[0][0].plot(rc, pr, lw=lw, ls=st, label=label); ax[0][1].plot(fpr, tpr, lw=lw, ls=st, label=label)
  ax[1][0].plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum * 100, lw=lw, ls=st, label=label)
 ax[0][0].axhline(y_all.mean(), color="grey", ls=":"); ax[0][0].set_xlabel("recall"); ax[0][0].set_ylabel("precision"); ax[0][0].set_title("Precision-recall (dotted grey = fraud rate)"); ax[0][0].legend(fontsize=7)
 ax[0][1].plot([0, 1], [0, 1], color="grey", ls=":"); ax[0][1].set_xlabel("false positive rate"); ax[0][1].set_ylabel("true positive rate"); ax[0][1].set_title("ROC curve")
 ax[1][0].plot([0, 100], [0, 100], color="grey", ls=":", label="Random review"); ax[1][0].axvline(100 * REVIEW_SHARE, color="k", lw=.8, ls="--")
 ax[1][0].set_xlim(0, 40); ax[1][0].set_ylim(0, 100); ax[1][0].set_xlabel("% of cases reviewed (highest risk first)"); ax[1][0].set_ylabel("% of all fraud found")
 ax[1][0].set_title("Gains: fraud found vs cases reviewed (dashed line = 5% review)"); ax[1][0].legend(fontsize=7)
 ax[1][1].bar(bt["risk_band"], 100 * bt["fraud_rate"], color=["#c0504d", "#e6a23c", "#4f81bd"]); ax[1][1].axhline(100 * y_all.mean(), color="k", ls="--", lw=1)
 for i, r in enumerate(bt.itertuples()):
  ax[1][1].text(i, 100 * r.fraud_rate, f"{100 * r.fraud_rate:.1f}%\n({r.share_of_all_fraud_pct:.0f}% of all fraud)", ha="center", va="bottom", fontsize=9)
 ax[1][1].set_ylabel("actual fraud rate (%)"); ax[1][1].set_title("Real fraud rate inside each risk band (dashed = overall)")
 fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
 pth = os.path.join(OUT_DIR, f"obj3_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
 print(m[["model", "kind", "pr_auc", "lift", "roc_auc", "recall_at_5pct", "precision_at_5pct", "brier", "precision_05", "recall_05", "n"]].round(3)
  .sort_values("pr_auc", ascending=False).to_string(index=False))
 print("\n   Review table (review the highest-scored cases first):")
 print(ops[["review_share_pct", "cases_reviewed", "fraud_caught", "fraud_total", "precision", "recall", "lift", "false_alarms", "net_benefit_usd"]].round(3).to_string(index=False))
 print(f"   Illustrative net benefit is highest when about {100 * best_sh:.0f}% of cases are reviewed (assumed ${loss:,.0f} per missed fraud, ${COST_PER_REVIEW_USD:,.0f} per review: EDIT THESE).")
metrics3 = pd.DataFrame(rows)
op_points3 = pd.DataFrame(op_rows)
band_table3 = pd.concat(band_rows, ignore_index=True) if band_rows else pd.DataFrame()
verdict3 = pd.DataFrame(verdicts)
metrics3.to_csv(os.path.join(OUT_DIR, "obj3_model_metrics.csv"), index=False)
op_points3.to_csv(os.path.join(OUT_DIR, "obj3_operating_points.csv"), index=False)
band_table3.to_csv(os.path.join(OUT_DIR, "obj3_risk_bands.csv"), index=False)
verdict3.to_csv(os.path.join(OUT_DIR, "obj3_verdict.csv"), index=False)
print("\n=== VERDICT ===")
try:
 from IPython.display import display
 display(verdict3)
except Exception:
 print(verdict3.to_string(index=False))
for t in TASKS_OBJ3:
 v = verdict3[verdict3["task"] == t]
 if len(v):
  nf = int((v["passed"] == "FAIL").sum())
  print(f"{t}: " + ("passes every check." if nf == 0 else f"{nf} check(s) failed. Use it as a ranking / review-queue aid, not an automatic block, and say so in the README."))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(metrics3):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_model_metrics') IS NOT NULL DROP TABLE dbo.bi_obj3_model_metrics")
  cur.execute("""CREATE TABLE dbo.bi_obj3_model_metrics(task NVARCHAR(40), model NVARCHAR(80), kind NVARCHAR(12), n_rows INT, fraud_cases INT, fraud_rate FLOAT, roc_auc FLOAT,
                       pr_auc FLOAT, lift FLOAT, recall_at_5pct FLOAT, precision_at_5pct FLOAT, brier FLOAT, precision_05 FLOAT, recall_05 FLOAT, f1_05 FLOAT)""")
  cur.executemany("INSERT INTO dbo.bi_obj3_model_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
      [(r.task, r.model, r.kind, int(r.n), int(r.fraud_cases), f(r.base_rate), f(r.roc_auc), f(r.pr_auc), f(r.lift), f(r.recall_at_5pct), f(r.precision_at_5pct),
      f(r.brier), f(r.precision_05), f(r.recall_05), f(r.f1_05)) for r in metrics3.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_operating_points') IS NOT NULL DROP TABLE dbo.bi_obj3_operating_points")
  cur.execute("""CREATE TABLE dbo.bi_obj3_operating_points(task NVARCHAR(40), review_share_pct FLOAT, threshold FLOAT, cases_reviewed INT, fraud_caught INT, fraud_total INT,
                       precision_ FLOAT, recall FLOAT, lift FLOAT, false_alarms INT, net_benefit_usd_illustrative FLOAT)""")
  cur.executemany("INSERT INTO dbo.bi_obj3_operating_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
      [(r.task, f(r.review_share_pct), f(r.threshold), int(r.cases_reviewed), int(r.fraud_caught), int(r.fraud_total), f(r.precision), f(r.recall), f(r.lift),
      int(r.false_alarms), f(r.net_benefit_usd)) for r in op_points3.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj3_risk_bands') IS NOT NULL DROP TABLE dbo.bi_obj3_risk_bands")
  cur.execute("CREATE TABLE dbo.bi_obj3_risk_bands(task NVARCHAR(40), risk_band NVARCHAR(10), cases INT, fraud_cases INT, fraud_rate FLOAT, share_of_all_fraud_pct FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj3_risk_bands VALUES (?,?,?,?,?,?)",
      [(r.task, r.risk_band, int(r.cases), int(r.fraud_cases), f(r.fraud_rate), f(r.share_of_all_fraud_pct)) for r in band_table3.itertuples()])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj3_model_metrics, dbo.bi_obj3_operating_points, dbo.bi_obj3_risk_bands (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj3_* tables:", str(e)[:150], ")")
```

#### Objective 4: churn and satisfaction

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, roc_curve, mean_squared_error,
       mean_absolute_error, silhouette_score, davies_bouldin_score, calinski_harabasz_score)
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
MIN_ROC_AUC, MIN_LIFT, MIN_RECALL_TOP20, MIN_BEAT_SIGNAL, MIN_CV_KEEP, MIN_BAND_RATIO = 0.70, 1.5, 0.40, 0.05, 0.80, 1.8
MIN_RMSE_GAIN, MIN_R2, MAX_BIAS_SD, MAX_CV_GAP = 0.10, 0.20, 0.10, 1.50
MIN_SIL, MAX_DB, MIN_ARI, MIN_SIL_KEEP, MAX_SIZE_SHIFT_PTS, MIN_CHURN_SPREAD = 0.10, 2.5, 0.60, 0.80, 5.0, 1.5
VALUE_PER_RETAINED_CUSTOMER_USD, SAVE_RATE, COST_PER_OFFER_USD = 600.0, 0.20, 8.0
OUTREACH_SHARE = 0.20
SHARES = [0.05, 0.10, 0.20, 0.30, 0.40]
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
PRED_DIR, MODEL_DIR, SCALED_DIR, XY_DIR = (os.path.join(_BASE, d) for d in ("aurelia_predictions", "aurelia_models", "aurelia_scaled", "aurelia_xy"))
OUT_DIR = os.path.join(_BASE, "aurelia_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
ALL = ["Customer_Churn", "Customer_Satisfaction", "Customer_Segmentation"]
if "preds" not in globals() or not any(t in preds for t in ALL):
 preds = {**(preds if "preds" in globals() else {}),
   **{t: pd.read_csv(os.path.join(PRED_DIR, f"obj4_{t}_test_predictions.csv")) for t in ALL if os.path.exists(os.path.join(PRED_DIR, f"obj4_{t}_test_predictions.csv"))}}
if not any(t in preds for t in ALL):
 raise RuntimeError("No objective 4 predictions found. Run step 12 first.")
if "scaled" not in globals() or "Customer_Segmentation" not in scaled:
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in ALL if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or "Customer_Segmentation" not in models:
 models = dict(models) if "models" in globals() else {}
 for t in ALL:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth) and t not in models:
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"], k=b.get("k"))
cv_path = os.path.join(MODEL_DIR, "obj4_cv_results.csv")
cv_all = pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame()
if "tasks" not in globals() or "Customer_Churn" not in tasks:
 pth = os.path.join(XY_DIR, "Customer_Churn.pkl")
 tasks = {**(tasks if "tasks" in globals() else {}), **({"Customer_Churn": pd.read_pickle(pth)} if os.path.exists(pth) else {})}
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def recall_at(y, p, share):
 y, p = np.asarray(y), np.asarray(p)
 k = max(1, int(round(share * len(y))))
 top = np.argsort(-p, kind="stable")[:k]
 return float(y[top].sum() / y.sum()) if y.sum() else np.nan
def clf_scores(y, p):
 y, p = np.asarray(y, int), np.asarray(p, float)
 cls = (p >= 0.5).astype(int)
 tp, fp, fn = int(((cls == 1) & (y == 1)).sum()), int(((cls == 1) & (y == 0)).sum()), int(((cls == 0) & (y == 1)).sum())
 prec, rec = (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan)
 base, ap = y.mean(), average_precision_score(y, p)
 k = max(1, int(round(OUTREACH_SHARE * len(y)))); top = np.argsort(-p, kind="stable")[:k]
 return dict(base_rate=float(base), roc_auc=float(roc_auc_score(y, p)), pr_auc=float(ap), lift=float(ap / base) if base else np.nan,
    recall_top20=recall_at(y, p, OUTREACH_SHARE), precision_top20=float(y[top].mean()), brier=float(brier_score_loss(y, np.clip(p, 0, 1))),
    precision_05=prec, recall_05=rec, n=int(len(y)), positives=int(y.sum()))
def reg_scores(y, p):
 y, p = np.asarray(y, float), np.asarray(p, float)
 e = p - y
 ss = ((y - y.mean()) ** 2).sum()
 return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan,
    bias=float(e.mean()), within_1pt=float(np.mean(np.abs(e) <= 1)), within_2pt=float(np.mean(np.abs(e) <= 2)), n=int(len(y)))
rows, op_rows, band_rows, verdicts = [], [], [], []
task = "Customer_Churn"
if task in preds:
 d = preds[task].copy()
 winner = str(d["model"].iloc[0])
 cols = {f"Winner: {winner}": "predicted"}
 for c in d.columns:
  if c.startswith("pred_"):
   cols[c[5:].replace("_", " ").title()] = c
 if "baseline_recency_days" in d:
  cols["Baseline: days since last booking"] = "baseline_recency_days"
 same = d.dropna(subset=list(cols.values()) + ["actual"])
 same = same if len(same) >= 50 else d
 y, p = d["actual"].astype(int).values, d["predicted"].values
 print(f"\n=== {task}: {len(d):,} test customers, {int(y.sum()):,} churned ({100 * y.mean():.1f}%), {len(same):,} compared on the same footing ===")
 task_rows = []
 for label, col in cols.items():
  sub = same.dropna(subset=[col, "actual"])
  if sub["actual"].nunique() < 2:
   continue
  r = dict(task=task, model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **clf_scores(sub["actual"], sub[col]))
  task_rows.append(r); rows.append(r)
 m = pd.DataFrame(task_rows)
 win, base_rows = m[m["kind"] == "winner"].iloc[0], m[m["kind"] == "baseline"]
 pos, order = int(y.sum()), np.argsort(-p, kind="stable")
 for sh in SHARES:
  k = max(1, int(round(sh * len(y)))); tp = int(y[order][:k].sum())
  op_rows.append(dict(task=task, contact_share_pct=100 * sh, threshold=float(p[order][k - 1]), customers_contacted=k, churners_reached=tp, churners_total=pos,
       precision=tp / k, recall=tp / pos, lift=(tp / k) / y.mean(), wasted_offers=k - tp,
       net_benefit_usd=tp * SAVE_RATE * VALUE_PER_RETAINED_CUSTOMER_USD - k * COST_PER_OFFER_USD))
 ops = pd.DataFrame([o for o in op_rows if o["task"] == task])
 grid = [(sh, int(y[order][:max(1, int(round(sh * len(y))))].sum()) * SAVE_RATE * VALUE_PER_RETAINED_CUSTOMER_USD - max(1, int(round(sh * len(y)))) * COST_PER_OFFER_USD)
   for sh in np.arange(0.02, 0.61, 0.02)]
 best_sh, best_nb = max(grid, key=lambda g: g[1])
 bt = d.groupby("risk_band").agg(rows=("actual", "size"), outcome_events=("actual", "sum"), outcome_rate=("actual", "mean"), avg_predicted=("predicted", "mean")).reindex(["High", "Medium", "Low"]).reset_index()
 bt["share_of_all_events_pct"] = 100 * bt["outcome_events"] / max(pos, 1); bt.insert(0, "task", task); band_rows.append(bt)
 hi_ratio = float(bt.loc[bt["risk_band"] == "High", "outcome_rate"].iloc[0] / y.mean())
 beat = (win["pr_auc"] / base_rows["pr_auc"].max() - 1) if len(base_rows) else np.nan
 cvt = cv_all[(cv_all["task"] == task) & (cv_all["model"] == winner)] if len(cv_all) else pd.DataFrame()
 cvp = float(cvt["cv_primary"].iloc[0]) if len(cvt) else np.nan
 keep = win["pr_auc"] / cvp if cvp == cvp and cvp > 0 else np.nan
 checks = [(f"ROC-AUC >= {MIN_ROC_AUC}", f"{win['roc_auc']:.3f}", win["roc_auc"] >= MIN_ROC_AUC),
   (f"PR-AUC at least {MIN_LIFT}x the churn rate", f"{win['lift']:.2f}x", win["lift"] >= MIN_LIFT),
   (f"Recall in the top 20% >= {MIN_RECALL_TOP20:.0%}", f"{win['recall_top20']:.0%}", win["recall_top20"] >= MIN_RECALL_TOP20),
   (f"Beats 'days since last booking' PR-AUC by >= {MIN_BEAT_SIGNAL:.0%}", f"{beat:+.0%}" if beat == beat else "no baseline", None if beat != beat else beat >= MIN_BEAT_SIGNAL),
   (f"Test PR-AUC keeps >= {MIN_CV_KEEP:.0%} of cross-validated PR-AUC", f"{keep:.0%}" if keep == keep else "n/a", None if keep != keep else keep >= MIN_CV_KEEP),
   (f"High-risk band churn rate >= {MIN_BAND_RATIO}x overall", f"{hi_ratio:.1f}x", hi_ratio >= MIN_BAND_RATIO)]
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=winner, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(2, 2, figsize=(14, 10))
 for label, col in cols.items():
  sub = same.dropna(subset=[col, "actual"])
  if sub["actual"].nunique() < 2:
   continue
  pr, rc, _ = precision_recall_curve(sub["actual"], sub[col]); fpr, tpr, _ = roc_curve(sub["actual"], sub[col])
  lw, st = (2.6, "-") if label.startswith("Winner") else (1.4, "--") if label.startswith("Baseline") else (1.0, ":")
  o = np.argsort(-sub[col].values, kind="stable"); cum = np.cumsum(sub["actual"].values[o]) / sub["actual"].sum()
  ax[0][0].plot(rc, pr, lw=lw, ls=st, label=label); ax[0][1].plot(fpr, tpr, lw=lw, ls=st, label=label)
  ax[1][0].plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum * 100, lw=lw, ls=st, label=label)
 ax[0][0].axhline(y.mean(), color="grey", ls=":"); ax[0][0].set_xlabel("recall"); ax[0][0].set_ylabel("precision"); ax[0][0].set_title("Precision-recall (dotted grey = churn rate)"); ax[0][0].legend(fontsize=7)
 ax[0][1].plot([0, 1], [0, 1], color="grey", ls=":"); ax[0][1].set_xlabel("false positive rate"); ax[0][1].set_ylabel("true positive rate"); ax[0][1].set_title("ROC curve")
 ax[1][0].plot([0, 100], [0, 100], color="grey", ls=":", label="Random offers"); ax[1][0].axvline(100 * OUTREACH_SHARE, color="k", lw=.8, ls="--")
 ax[1][0].set_xlabel("% of customers contacted (riskiest first)"); ax[1][0].set_ylabel("% of all churners reached"); ax[1][0].set_title("Gains: churners reached vs customers contacted (dashed = top 20%)"); ax[1][0].legend(fontsize=7)
 ax[1][1].bar(bt["risk_band"], 100 * bt["outcome_rate"], color=["#c0504d", "#e6a23c", "#4f81bd"]); ax[1][1].axhline(100 * y.mean(), color="k", ls="--", lw=1)
 for i, r in enumerate(bt.itertuples()):
  ax[1][1].text(i, 100 * r.outcome_rate, f"{100 * r.outcome_rate:.0f}%\n({r.share_of_all_events_pct:.0f}% of churners)", ha="center", va="bottom", fontsize=9)
 ax[1][1].set_ylabel("actual churn rate (%)"); ax[1][1].set_title("Real churn rate inside each risk band (dashed = overall)")
 fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
 pth = os.path.join(OUT_DIR, f"obj4_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
 print(m[["model", "kind", "pr_auc", "lift", "roc_auc", "recall_top20", "precision_top20", "brier", "precision_05", "recall_05", "n"]].round(3).sort_values("pr_auc", ascending=False).to_string(index=False))
 print("\n   Contact table (offer to the riskiest customers first):")
 print(ops[["contact_share_pct", "customers_contacted", "churners_reached", "churners_total", "precision", "recall", "lift", "wasted_offers", "net_benefit_usd"]].round(3).to_string(index=False))
 print(f"   Illustrative net benefit peaks near {100 * best_sh:.0f}% contacted (assumed ${VALUE_PER_RETAINED_CUSTOMER_USD:,.0f} per customer, {SAVE_RATE:.0%} save rate, ${COST_PER_OFFER_USD:,.0f} per offer: EDIT THESE).")
task = "Customer_Satisfaction"
if task in preds:
 d = preds[task].copy()
 winner = str(d["model"].iloc[0])
 cols = {f"Winner: {winner}": "predicted"}
 for c in d.columns:
  if c.startswith("pred_"):
   cols[c[5:].replace("_", " ").title()] = c
 if "baseline_train_mean" in d:
  cols["Baseline: train average"] = "baseline_train_mean"
 y, p = d["actual"].astype(float).values, d["predicted"].values
 print(f"\n=== {task}: {len(d):,} test surveys, actual average {y.mean():.2f} (spread {y.std():.2f}) ===")
 task_rows = []
 for label, col in cols.items():
  sub = d.dropna(subset=[col, "actual"])
  r = dict(task=task, model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **reg_scores(sub["actual"], sub[col]))
  task_rows.append(r); rows.append(r)
 m = pd.DataFrame(task_rows)
 win, rb = m[m["kind"] == "winner"].iloc[0], m[m["kind"] == "baseline"]
 unhappy_cut = float(np.quantile(y, 0.25))
 d["unhappy"] = (d["actual"] <= unhappy_cut).astype(int)
 bt = d.groupby("risk_band").agg(rows=("actual", "size"), avg_actual=("actual", "mean"), avg_predicted=("predicted", "mean"), outcome_rate=("unhappy", "mean"),
         outcome_events=("unhappy", "sum")).reindex(["High", "Medium", "Low"]).reset_index()
 bt["share_of_all_events_pct"] = 100 * bt["outcome_events"] / max(int(d["unhappy"].sum()), 1); bt.insert(0, "task", task); band_rows.append(bt)
 gain = 1 - win["rmse"] / rb["rmse"].min() if len(rb) else np.nan
 cvt = cv_all[(cv_all["task"] == task) & (cv_all["model"] == winner)] if len(cv_all) else pd.DataFrame()
 cvr = float(cvt["cv_primary"].iloc[0]) if len(cvt) else np.nan
 gap = win["rmse"] / cvr if cvr == cvr and cvr > 0 else np.nan
 sd = float(np.std(y))
 checks = [(f"RMSE at least {MIN_RMSE_GAIN:.0%} below the train-average baseline", f"{gain:.0%}" if gain == gain else "no baseline", None if gain != gain else gain >= MIN_RMSE_GAIN),
   (f"R2 >= {MIN_R2}", f"{win['r2']:.3f}", win["r2"] >= MIN_R2),
   (f"|bias| <= {MAX_BIAS_SD:.0%} of the spread of actual scores", f"{abs(win['bias']) / sd:.1%}" if sd else "n/a", abs(win["bias"]) <= MAX_BIAS_SD * sd if sd else None),
   (f"Test RMSE <= {MAX_CV_GAP}x cross-validated RMSE", f"{gap:.2f}x" if gap == gap else "n/a", None if gap != gap else gap <= MAX_CV_GAP)]
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=winner, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(1, 4, figsize=(22, 5))
 ax[0].scatter(y + np.random.default_rng(1).normal(0, .08, len(y)), p, s=5, alpha=.25, color="#4f81bd"); ax[0].plot([1, 10], [1, 10], color="#c0504d", ls="--")
 ax[0].set_xlabel("actual score"); ax[0].set_ylabel("predicted score"); ax[0].set_title("Predicted vs actual (dashed = perfect)")
 ax[1].hist(p - y, bins=50, color="#4f81bd"); ax[1].axvline(0, color="k", lw=1); ax[1].set_title("Errors (predicted - actual score)")
 mm = m.sort_values("rmse", ascending=False)
 ax[2].barh(mm["model"], mm["rmse"], color=["#c0504d" if k == "baseline" else ("#2e7d32" if k == "winner" else "#4f81bd") for k in mm["kind"]]); ax[2].set_title("Test RMSE by model (shorter is better)")
 ax[3].bar(bt["risk_band"], bt["avg_actual"], color=["#c0504d", "#e6a23c", "#4f81bd"]); ax[3].axhline(y.mean(), color="k", ls="--", lw=1)
 for i, r in enumerate(bt.itertuples()):
  ax[3].text(i, r.avg_actual, f"{r.avg_actual:.2f}", ha="center", va="bottom", fontsize=9)
 ax[3].set_ylabel("actual average score"); ax[3].set_title("How the lowest-predicted passengers really scored (dashed = overall)")
 fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
 pth = os.path.join(OUT_DIR, f"obj4_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
 print(m[["model", "kind", "rmse", "mae", "r2", "bias", "within_1pt", "within_2pt", "n"]].round(3).sort_values("rmse").to_string(index=False))
 print(f"\n   'Unhappy' = a real score of {unhappy_cut:.1f} or lower (the bottom quarter of the test scores):")
 print(bt[["risk_band", "rows", "avg_actual", "avg_predicted", "outcome_rate", "share_of_all_events_pct"]].rename(columns={"outcome_rate": "unhappy_rate", "share_of_all_events_pct": "share_of_all_unhappy_pct"}).round(3).to_string(index=False))
segment_test = pd.DataFrame()
task = "Customer_Segmentation"
if task in scaled and task in models and task in preds:
 s, mm_ = scaled[task], models[task]
 feats = mm_["features"]
 Xte = s["X_test"][feats]
 lab = preds[task]["segment"].values
 rng = np.random.default_rng(42)
 ix = rng.choice(len(Xte), min(8000, len(Xte)), replace=False)
 sil, db, ch = float(silhouette_score(Xte.iloc[ix], lab[ix])), float(davies_bouldin_score(Xte, lab)), float(calinski_harabasz_score(Xte, lab))
 ks = mm_.get("k_scores")
 if ks is None and os.path.exists(os.path.join(MODEL_DIR, "obj4_segmentation_k_scores.csv")):
  ks = pd.read_csv(os.path.join(MODEL_DIR, "obj4_segmentation_k_scores.csv"))
 tr_sil = np.nan
 if ks is not None and len(ks):
  k_ = int(mm_.get("k") or len(np.unique(lab)))
  hit = ks[(ks["k"] == k_) & (ks["algorithm"].str.lower().str.startswith("k-means" if "K-Means" in mm_["best_name"] else "gauss"))]
  tr_sil = float(hit["silhouette"].iloc[0]) if len(hit) else np.nan
 ari = mm_.get("stability_ari", np.nan)
 if ari != ari:
  ari = np.nan
 tr_share = mm_["train_segments"].value_counts(normalize=True).sort_index() * 100 if "train_segments" in mm_ else pd.Series(dtype=float)
 te_share = pd.Series(lab).value_counts(normalize=True).sort_index() * 100
 churn = tasks["Customer_Churn"]["y"].reindex(Xte.index) if "Customer_Churn" in tasks else pd.Series(np.nan, index=Xte.index)
 ch_rate = churn.groupby(pd.Series(lab, index=Xte.index)).mean()
 segment_test = pd.DataFrame({"segment": te_share.index, "test_customers": pd.Series(lab).value_counts().sort_index().values, "share_test_pct": te_share.values,
        "share_train_pct": tr_share.reindex(te_share.index).values, "churn_rate": ch_rate.reindex(te_share.index).values})
 shift = float((segment_test["share_test_pct"] - segment_test["share_train_pct"]).abs().max()) if segment_test["share_train_pct"].notna().any() else np.nan
 spread = float(ch_rate.max() / ch_rate.min()) if ch_rate.notna().any() and ch_rate.min() > 0 else np.nan
 keep = sil / tr_sil if tr_sil == tr_sil and tr_sil > 0 else np.nan
 rows.append(dict(task=task, model=mm_["best_name"], kind="winner", n=int(len(Xte)), silhouette=sil, davies_bouldin=db, calinski_harabasz=ch))
 checks = [(f"Silhouette on test customers >= {MIN_SIL}", f"{sil:.3f}", sil >= MIN_SIL),
   (f"Davies-Bouldin <= {MAX_DB} (lower = tighter, better separated)", f"{db:.2f}", db <= MAX_DB),
   (f"Stability (ARI of two half-samples) >= {MIN_ARI}", f"{ari:.2f}" if ari == ari else "n/a", None if ari != ari else ari >= MIN_ARI),
   (f"Test silhouette keeps >= {MIN_SIL_KEEP:.0%} of train silhouette", f"{keep:.0%}" if keep == keep else "n/a", None if keep != keep else keep >= MIN_SIL_KEEP),
   (f"Group sizes move <= {MAX_SIZE_SHIFT_PTS:.0f} points train to test", f"{shift:.1f} pts" if shift == shift else "n/a", None if shift != shift else shift <= MAX_SIZE_SHIFT_PTS),
   (f"Groups differ in churn (highest / lowest >= {MIN_CHURN_SPREAD}x)", f"{spread:.1f}x" if spread == spread else "n/a", None if spread != spread else spread >= MIN_CHURN_SPREAD)]
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=mm_["best_name"], check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
 w = 0.38; xs = np.arange(len(segment_test))
 ax[0].bar(xs - w / 2, segment_test["share_train_pct"].fillna(0), w, label="train", color="#4f81bd"); ax[0].bar(xs + w / 2, segment_test["share_test_pct"], w, label="test", color="#c0504d")
 ax[0].set_xticks(xs); ax[0].set_xticklabels(segment_test["segment"].astype(str)); ax[0].set_xlabel("group"); ax[0].set_ylabel("% of customers"); ax[0].legend(); ax[0].set_title("Group sizes: train vs test")
 ax[1].bar(segment_test["segment"].astype(str), 100 * segment_test["churn_rate"], color="#c0504d")
 if churn.notna().any():
  ax[1].axhline(100 * churn.mean(), color="k", ls="--", lw=1)
 ax[1].set_xlabel("group"); ax[1].set_ylabel("churn rate (%)"); ax[1].set_title("Churn rate by group, test customers (dashed = overall)")
 fig.suptitle(f"{task}: {mm_['best_name']}", fontsize=14); fig.tight_layout()
 pth = os.path.join(OUT_DIR, f"obj4_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
 print(f"\n=== {task}: {len(Xte):,} test customers, {mm_['best_name']} ===")
 print(f"   silhouette {sil:.3f} (train {tr_sil:.3f}) | Davies-Bouldin {db:.2f} | Calinski-Harabasz {ch:,.0f} | stability ARI {ari:.2f}" if tr_sil == tr_sil and ari == ari
  else f"   silhouette {sil:.3f} | Davies-Bouldin {db:.2f} | Calinski-Harabasz {ch:,.0f}")
 print(segment_test.round(3).to_string(index=False))
metrics4 = pd.DataFrame(rows)
op_points4 = pd.DataFrame(op_rows)
band_table4 = pd.concat(band_rows, ignore_index=True) if band_rows else pd.DataFrame()
segment_test4 = segment_test
verdict4 = pd.DataFrame(verdicts)
metrics4.to_csv(os.path.join(OUT_DIR, "obj4_model_metrics.csv"), index=False)
op_points4.to_csv(os.path.join(OUT_DIR, "obj4_operating_points.csv"), index=False)
band_table4.to_csv(os.path.join(OUT_DIR, "obj4_risk_bands.csv"), index=False)
segment_test4.to_csv(os.path.join(OUT_DIR, "obj4_segment_test.csv"), index=False)
verdict4.to_csv(os.path.join(OUT_DIR, "obj4_verdict.csv"), index=False)
print("\n=== VERDICT ===")
try:
 from IPython.display import display
 display(verdict4)
except Exception:
 print(verdict4.to_string(index=False))
for t in ALL:
 v = verdict4[verdict4["task"] == t]
 if len(v):
  nf = int((v["passed"] == "FAIL").sum())
  print(f"{t}: " + ("passes every check." if nf == 0 else f"{nf} check(s) failed. Use it as a ranking / guidance aid, not an automatic decision, and say so in the README."))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(metrics4):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
  g = lambda r, k: f(getattr(r, k, np.nan))
  cur.execute("IF OBJECT_ID('dbo.bi_obj4_model_metrics') IS NOT NULL DROP TABLE dbo.bi_obj4_model_metrics")
  cur.execute("""CREATE TABLE dbo.bi_obj4_model_metrics(task NVARCHAR(40), model NVARCHAR(80), kind NVARCHAR(12), n_rows INT, base_rate FLOAT, roc_auc FLOAT, pr_auc FLOAT, lift FLOAT,
                       recall_top20 FLOAT, precision_top20 FLOAT, brier FLOAT, precision_05 FLOAT, recall_05 FLOAT, rmse FLOAT, mae FLOAT, r2 FLOAT, bias FLOAT, within_1pt FLOAT,
                       within_2pt FLOAT, silhouette FLOAT, davies_bouldin FLOAT, calinski_harabasz FLOAT)""")
  names = ["base_rate", "roc_auc", "pr_auc", "lift", "recall_top20", "precision_top20", "brier", "precision_05", "recall_05", "rmse", "mae", "r2", "bias", "within_1pt", "within_2pt",
    "silhouette", "davies_bouldin", "calinski_harabasz"]
  cur.executemany("INSERT INTO dbo.bi_obj4_model_metrics VALUES (" + ",".join(["?"] * (4 + len(names))) + ")",
      [(r.task, r.model, r.kind, int(r.n)) + tuple(g(r, k) for k in names) for r in metrics4.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj4_operating_points') IS NOT NULL DROP TABLE dbo.bi_obj4_operating_points")
  cur.execute("""CREATE TABLE dbo.bi_obj4_operating_points(task NVARCHAR(40), contact_share_pct FLOAT, threshold FLOAT, customers_contacted INT, churners_reached INT, churners_total INT,
                       precision_ FLOAT, recall FLOAT, lift FLOAT, wasted_offers INT, net_benefit_usd_illustrative FLOAT)""")
  if len(op_points4):
   cur.executemany("INSERT INTO dbo.bi_obj4_operating_points VALUES (?,?,?,?,?,?,?,?,?,?,?)",
       [(r.task, f(r.contact_share_pct), f(r.threshold), int(r.customers_contacted), int(r.churners_reached), int(r.churners_total), f(r.precision), f(r.recall),
       f(r.lift), int(r.wasted_offers), f(r.net_benefit_usd)) for r in op_points4.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj4_risk_bands') IS NOT NULL DROP TABLE dbo.bi_obj4_risk_bands")
  cur.execute("CREATE TABLE dbo.bi_obj4_risk_bands(task NVARCHAR(40), risk_band NVARCHAR(10), rows_in_band INT, outcome_rate FLOAT, share_of_all_events_pct FLOAT, avg_actual FLOAT, avg_predicted FLOAT)")
  cur.executemany("INSERT INTO dbo.bi_obj4_risk_bands VALUES (?,?,?,?,?,?,?)",
      [(r.task, r.risk_band, int(r.rows), g(r, "outcome_rate"), g(r, "share_of_all_events_pct"), g(r, "avg_actual"), g(r, "avg_predicted")) for r in band_table4.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj4_segment_test') IS NOT NULL DROP TABLE dbo.bi_obj4_segment_test")
  cur.execute("CREATE TABLE dbo.bi_obj4_segment_test(segment INT, test_customers INT, share_test_pct FLOAT, share_train_pct FLOAT, churn_rate FLOAT)")
  if len(segment_test4):
   cur.executemany("INSERT INTO dbo.bi_obj4_segment_test VALUES (?,?,?,?,?)",
       [(int(r.segment), int(r.test_customers), f(r.share_test_pct), f(r.share_train_pct), f(r.churn_rate)) for r in segment_test4.itertuples()])
  conn.commit(); conn.close()
  print(f"Wrote dbo.bi_obj4_model_metrics ({len(metrics4)} rows), dbo.bi_obj4_operating_points ({len(op_points4)}), dbo.bi_obj4_risk_bands ({len(band_table4)}), dbo.bi_obj4_segment_test ({len(segment_test4)}) for Power BI")
 except Exception as e:
  import traceback
  print("\n!!! THE bi_obj4_* TABLES WERE NOT SAVED TO SQL !!!")
  print("Reason:", str(e)[:400])
  traceback.print_exc()
elif WRITE_BI:
 print("\n!!! THE bi_obj4_* TABLES WERE NOT SAVED: no model metrics were produced above (metrics4 is empty). Check the messages earlier in this output. !!!")
```

#### Objective 5: route expansion

```python
import os, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import RepeatedKFold
warnings.filterwarnings("ignore")
WRITE_BI = True
SEED = 42
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
TASKS_OBJ5 = ["Route_Margin", "Route_Incident"]
N_BOOT, N_SPLITS, N_REPEATS = 1000, 5, 3
MIN_RMSE_GAIN, MIN_R2, MIN_RANK_CORR, MIN_HIT_RATE, MAX_CV_GAP, MAX_BIAS_SD, MIN_STABLE_SHARE = 0.10, 0.20, 0.50, 0.50, 1.50, 0.15, 0.60
TOP_SHARE = 0.25
WEIGHTINGS = [(0.50, 0.30, 0.20), (0.60, 0.20, 0.20), (0.40, 0.40, 0.20), (0.40, 0.30, 0.30), (0.34, 0.33, 0.33), (0.70, 0.15, 0.15), (0.30, 0.50, 0.20)]
TOP_K = 5
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
PRED_DIR, MODEL_DIR, SCALED_DIR = (os.path.join(_BASE, d) for d in ("aurelia_predictions", "aurelia_models", "aurelia_scaled"))
OUT_DIR = os.path.join(_BASE, "aurelia_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
if "preds" not in globals() or not any(t in preds for t in TASKS_OBJ5):
 preds = {**(preds if "preds" in globals() else {}),
   **{t: pd.read_csv(os.path.join(PRED_DIR, f"obj5_{t}_test_predictions.csv")) for t in TASKS_OBJ5 if os.path.exists(os.path.join(PRED_DIR, f"obj5_{t}_test_predictions.csv"))}}
if not any(t in preds for t in TASKS_OBJ5):
 raise RuntimeError("No objective 5 predictions found. Run step 12 first.")
if "scaled" not in globals() or not any(t in scaled for t in TASKS_OBJ5):
 scaled = {**(scaled if "scaled" in globals() else {}),
   **{t: pd.read_pickle(os.path.join(SCALED_DIR, f"{t}.pkl")) for t in TASKS_OBJ5 if os.path.exists(os.path.join(SCALED_DIR, f"{t}.pkl"))}}
if "models" not in globals() or not any(t in models for t in TASKS_OBJ5):
 models = dict(models) if "models" in globals() else {}
 for t in TASKS_OBJ5:
  pth = os.path.join(MODEL_DIR, f"{t}_best.joblib")
  if os.path.exists(pth):
   b = joblib.load(pth)
   models[t] = dict(best_name=b["name"], best_model=b["model"], features=b["features"], kind=b["kind"])
cv_path = os.path.join(MODEL_DIR, "obj5_cv_results.csv")
cv_all = pd.read_csv(cv_path) if os.path.exists(cv_path) else pd.DataFrame()
pairs_path = os.path.join(PRED_DIR, "obj5_expansion_pairs.csv")
pairs = preds["Route_Candidates_Score"] if "Route_Candidates_Score" in preds and isinstance(preds["Route_Candidates_Score"], pd.DataFrame) else (
 pd.read_csv(pairs_path) if os.path.exists(pairs_path) else pd.DataFrame())
def show_png(path):
 try:
  from IPython.display import display, Image
  display(Image(filename=path))
 except Exception:
  print("chart saved to", path)
def reg(y, p):
 y, p = np.asarray(y, float), np.asarray(p, float)
 e = p - y
 ss = ((y - y.mean()) ** 2).sum()
 rho = spearmanr(y, p)[0] if len(y) > 2 and np.std(p) > 0 else np.nan
 return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan, bias=float(e.mean()), rank_corr=float(rho), n=int(len(y)))
def top_hit(y, p, higher_is_better):
 """Of the truly best quarter of routes, what share does the model also place in its own top quarter?"""
 y, p = np.asarray(y, float), np.asarray(p, float)
 k = max(1, int(round(TOP_SHARE * len(y))))
 sgn = -1 if higher_is_better else 1
 true_top = set(np.argsort(sgn * y, kind="stable")[:k]); pred_top = set(np.argsort(sgn * p, kind="stable")[:k])
 return len(true_top & pred_top) / k
def boot(y, p, fn, key):
 rng = np.random.default_rng(SEED)
 vals = []
 for _ in range(N_BOOT):
  ix = rng.integers(0, len(y), len(y))
  if np.std(np.asarray(y)[ix]) == 0:
   continue
  vals.append(fn(np.asarray(y)[ix], np.asarray(p)[ix])[key])
 vals = np.array(vals, float)
 return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
def fit_w(est, X, y, w):
 try:
  return est.fit(X, y, sample_weight=w) if w is not None else est.fit(X, y)
 except TypeError:
  return est.fit(X, y)
rows, verdicts, oof_rows = [], [], []
for task in TASKS_OBJ5:
 if task not in preds or task not in models or task not in scaled:
  continue
 higher_better = task == "Route_Margin"
 d, m, s = preds[task].copy(), models[task], scaled[task]
 winner = str(d["model"].iloc[0])
 cols = {f"Winner: {winner}": "predicted"}
 for c in d.columns:
  if c.startswith("pred_"):
   cols[c[5:].replace("_", " ").title()] = c
 cols["Baseline: train average"] = "baseline_train_mean"
 y, p = d["actual"].astype(float).values, d["predicted"].values
 print(f"\n=== {task}: {len(d)} held-out test routes (target average {y.mean():.4f}, spread {y.std():.4f}) ===")
 t_rows = []
 for label, col in cols.items():
  r = dict(task=task, scope="test routes", model=label, kind="baseline" if label.startswith("Baseline") else ("winner" if label.startswith("Winner") else "model"), **reg(y, d[col].values))
  r["top_quarter_hit_rate"] = top_hit(y, d[col].values, higher_better) if r["kind"] != "baseline" else TOP_SHARE
  t_rows.append(r); rows.append(r)
 mt = pd.DataFrame(t_rows)
 win_t = mt[mt["kind"] == "winner"].iloc[0]
 rb_t = mt[mt["kind"] == "baseline"].iloc[0]
 lo_r, hi_r = boot(y, p, reg, "rmse"); lo_s, hi_s = boot(y, p, reg, "rank_corr"); lo_2, hi_2 = boot(y, p, reg, "r2")
 for k, (lo, hi) in {"rmse": (lo_r, hi_r), "rank_corr": (lo_s, hi_s), "r2": (lo_2, hi_2)}.items():
  win_t[f"{k}_ci_low"], win_t[f"{k}_ci_high"] = lo, hi
 for r in rows:
  if r["task"] == task and r["scope"] == "test routes" and r["kind"] == "winner":
   r.update({f"{k}_ci_low": win_t[f"{k}_ci_low"] for k in ("rmse", "rank_corr", "r2")}); r.update({f"{k}_ci_high": win_t[f"{k}_ci_high"] for k in ("rmse", "rank_corr", "r2")})
 feats = m["features"]
 Xa = pd.concat([s["X_train"][feats], s["X_test"][feats]])
 ya = pd.concat([s["y_train"], s["y_test"]]).astype(float)
 wa = None
 if s.get("w_train") is not None and s.get("w_test") is not None:
  wa = pd.concat([pd.Series(s["w_train"]), pd.Series(s["w_test"])]).reindex(Xa.index).astype(float).fillna(1.0).values
 oof, oof_n, base = pd.Series(0.0, index=Xa.index), pd.Series(0, index=Xa.index), pd.Series(0.0, index=Xa.index)
 for tr, va in RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(Xa):
  est = fit_w(clone(m["best_model"]), Xa.iloc[tr], ya.iloc[tr], None if wa is None else wa[tr])
  oof.iloc[va] += est.predict(Xa.iloc[va]); oof_n.iloc[va] += 1; base.iloc[va] += ya.iloc[tr].mean()
 oof, base = oof / oof_n, base / oof_n
 r_o = dict(task=task, scope="all routes, cross-validated", model=f"Winner: {winner}", kind="winner", **reg(ya, oof)); r_o["top_quarter_hit_rate"] = top_hit(ya, oof, higher_better)
 r_b = dict(task=task, scope="all routes, cross-validated", model="Baseline: train average", kind="baseline", **reg(ya, base)); r_b["top_quarter_hit_rate"] = TOP_SHARE
 for k, (lo, hi) in {"rmse": boot(ya.values, oof.values, reg, "rmse"), "rank_corr": boot(ya.values, oof.values, reg, "rank_corr"), "r2": boot(ya.values, oof.values, reg, "r2")}.items():
  r_o[f"{k}_ci_low"], r_o[f"{k}_ci_high"] = lo, hi
 rows += [r_o, r_b]
 oof_rows.append(pd.DataFrame({"task": task, "route_index": Xa.index, "actual": ya.values, "oof_predicted": oof.values, "is_test_route": Xa.index.isin(s["X_test"].index)}))
 cvt = cv_all[(cv_all["task"] == task) & (cv_all["model"] == winner)] if len(cv_all) else pd.DataFrame()
 cvr = float(cvt["cv_primary"].iloc[0]) if len(cvt) else np.nan
 gap = win_t["rmse"] / cvr if cvr == cvr and cvr > 0 else np.nan
 sd = float(np.std(ya))
 g_t, g_o = 1 - win_t["rmse"] / rb_t["rmse"], 1 - r_o["rmse"] / r_b["rmse"]
 checks = [(f"RMSE at least {MIN_RMSE_GAIN:.0%} below the train average (all routes, cross-validated)", f"{g_o:.0%}", g_o >= MIN_RMSE_GAIN),
   (f"RMSE at least {MIN_RMSE_GAIN:.0%} below the train average (test routes)", f"{g_t:.0%}", g_t >= MIN_RMSE_GAIN),
   (f"R2 >= {MIN_R2} (all routes, cross-validated)", f"{r_o['r2']:.3f}", r_o["r2"] >= MIN_R2),
   (f"Rank correlation >= {MIN_RANK_CORR} (all routes, cross-validated)", f"{r_o['rank_corr']:.2f}", r_o["rank_corr"] >= MIN_RANK_CORR),
   (f"Top-quarter hit rate >= {MIN_HIT_RATE:.0%} (random = 25%)", f"{r_o['top_quarter_hit_rate']:.0%}", r_o["top_quarter_hit_rate"] >= MIN_HIT_RATE),
   ("Test rank correlation clearly above zero (95% range does not include 0)", f"{win_t['rank_corr']:.2f} [{lo_s:.2f} to {hi_s:.2f}]", lo_s > 0),
   (f"|bias| <= {MAX_BIAS_SD:.0%} of the spread (test routes)", f"{abs(win_t['bias']) / sd:.1%}" if sd else "n/a", abs(win_t["bias"]) <= MAX_BIAS_SD * sd if sd else None),
   (f"Test RMSE <= {MAX_CV_GAP}x cross-validated RMSE", f"{gap:.2f}x" if gap == gap else "n/a", None if gap != gap else gap <= MAX_CV_GAP)]
 for name, shown, ok in checks:
  verdicts.append(dict(task=task, model=winner, check=name, result=shown, passed="n/a" if ok is None else ("PASS" if ok else "FAIL")))
 fig, ax = plt.subplots(1, 4, figsize=(22, 5))
 ist = Xa.index.isin(s["X_test"].index)
 ax[0].scatter(ya[~ist], oof[~ist], s=30, alpha=.7, color="#4f81bd", label="train routes"); ax[0].scatter(ya[ist], oof[ist], s=45, alpha=.9, color="#c0504d", label="test routes")
 lim = [min(ya.min(), oof.min()), max(ya.max(), oof.max())]; ax[0].plot(lim, lim, color="k", ls="--", lw=1); ax[0].legend(fontsize=8)
 ax[0].set_xlabel("actual"); ax[0].set_ylabel("predicted by a model that never saw the route"); ax[0].set_title(f"All {len(ya)} routes, cross-validated (R2 {r_o['r2']:.2f})")
 ax[1].hist(p - y, bins=12, color="#4f81bd"); ax[1].axvline(0, color="k", lw=1); ax[1].set_title("Errors on the test routes (predicted - actual)")
 mm = mt.sort_values("rmse", ascending=False)
 ax[2].barh(mm["model"], mm["rmse"], color=["#c0504d" if k == "baseline" else ("#2e7d32" if k == "winner" else "#4f81bd") for k in mm["kind"]]); ax[2].set_title("Test RMSE by model (shorter is better)")
 ax[3].bar(["Model", "Random guess"], [100 * r_o["top_quarter_hit_rate"], 100 * TOP_SHARE], color=["#2e7d32", "#9e9e9e"])
 for i, v in enumerate([r_o["top_quarter_hit_rate"], TOP_SHARE]):
  ax[3].text(i, 100 * v, f"{v:.0%}", ha="center", va="bottom")
 ax[3].set_ylabel("% of the best quarter of routes found"); ax[3].set_title("Does it find the " + ("most profitable" if higher_better else "safest") + " quarter of routes?")
 fig.suptitle(f"{task}: {winner}", fontsize=14); fig.tight_layout()
 pth = os.path.join(OUT_DIR, f"obj5_{task}_evaluation.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
 show = pd.DataFrame(t_rows)[["model", "kind", "rmse", "mae", "r2", "bias", "rank_corr", "top_quarter_hit_rate", "n"]].round(4).sort_values("rmse")
 print(show.to_string(index=False))
 print(f"   Test-route 95% ranges for the winner: RMSE {lo_r:.4f} to {hi_r:.4f} | R2 {lo_2:.2f} to {hi_2:.2f} | rank corr {lo_s:.2f} to {hi_s:.2f}   (wide = the test set is small)")
 print(f"   All {len(ya)} routes, cross-validated: RMSE {r_o['rmse']:.4f} vs {r_b['rmse']:.4f} for the train average | R2 {r_o['r2']:.2f} | rank corr {r_o['rank_corr']:.2f} | "
  f"top-quarter hit rate {r_o['top_quarter_hit_rate']:.0%} (random 25%)")
stability = pd.DataFrame()
if len(pairs) and {"score_profit", "score_demand", "score_safety"} <= set(pairs.columns):
 dkey = "destination" if "destination" in pairs.columns else "destination_iata"
 hubkey = "origin" if "origin" in pairs.columns else "best_hub"
 in_top = {}
 for w in WEIGHTINGS:
  sc = 100 * (w[0] * pairs["score_profit"] + w[1] * pairs["score_demand"] + w[2] * pairs["score_safety"])
  best = pairs.assign(_s=sc).sort_values("_s", ascending=False).drop_duplicates(dkey).reset_index(drop=True)
  for rk, dest in enumerate(best[dkey], start=1):
   in_top.setdefault(dest, []).append(rk <= TOP_K)
 base_rank = pairs.sort_values("expansion_score", ascending=False).drop_duplicates(dkey).reset_index(drop=True)
 base_rank.insert(0, "rank", np.arange(1, len(base_rank) + 1))
 base_rank["share_of_weightings_in_top5_pct"] = [100 * float(np.mean(in_top[dk])) for dk in base_rank[dkey]]
 names = [c for c in ("dest_city", "dest_country") if c in base_rank.columns]
 stability = base_rank[["rank", dkey, hubkey] + names + [c for c in ("pred_margin", "margin_low", "margin_high", "pred_incident_rate", "expansion_score", "features_outside_training_range")
              if c in base_rank.columns] + ["share_of_weightings_in_top5_pct"]].rename(columns={dkey: "destination_iata", hubkey: "best_hub"})
 top5 = stability.head(TOP_K)
 stable_n = int((top5["share_of_weightings_in_top5_pct"] >= 100 * MIN_STABLE_SHARE).sum())
 overlap = int(((stability["margin_low"].shift(-1) <= stability["margin_high"]) & stability["margin_low"].notna()).iloc[:-1].sum()) if "margin_low" in stability.columns and len(stability) > 1 else np.nan
 n_extra = int((stability["features_outside_training_range"] >= 3).sum()) if "features_outside_training_range" in stability.columns else np.nan
 print(f"\n=== Expansion ranking: {len(stability)} destinations, recomputed under {len(WEIGHTINGS)} different score weightings ===")
 print(stability.head(10).round(3).to_string(index=False))
 print(f"   {stable_n} of the top {TOP_K} stay in the top {TOP_K} under at least {MIN_STABLE_SHARE:.0%} of the weightings.")
 if overlap == overlap:
  print(f"   Margin bands overlap between neighbours for {overlap} of {len(stability) - 1} consecutive ranks: where bands overlap, the order is a coin flip.")
 if n_extra == n_extra and n_extra:
  print(f"   {n_extra} destination(s) have 3+ features outside the training range: treat their rank with extra care.")
 verdicts.append(dict(task="Expansion_Ranking", model="blended score", check=f"At least 3 of the top {TOP_K} stay in the top {TOP_K} in >= {MIN_STABLE_SHARE:.0%} of weightings",
      result=f"{stable_n} of {TOP_K}", passed="PASS" if stable_n >= 3 else "FAIL"))
 if overlap == overlap:
  verdicts.append(dict(task="Expansion_Ranking", model="blended score", check="Margin bands of neighbouring ranks mostly separate (overlap on <= half)",
       result=f"{overlap} of {len(stability) - 1} overlap", passed="PASS" if overlap <= 0.5 * (len(stability) - 1) else "FAIL"))
 fig, ax = plt.subplots(figsize=(10, 0.45 * min(12, len(stability)) + 2))
 t12 = stability.head(12)[::-1]
 lab = [f"{(r.dest_city if 'dest_city' in t12.columns and pd.notna(r.dest_city) else r.destination_iata)} ({r.destination_iata})" for r in t12.itertuples()]
 ax.barh(lab, t12["share_of_weightings_in_top5_pct"], color=["#2e7d32" if v >= 100 * MIN_STABLE_SHARE else "#e6a23c" for v in t12["share_of_weightings_in_top5_pct"]])
 ax.axvline(100 * MIN_STABLE_SHARE, color="k", ls="--", lw=1); ax.set_xlim(0, 105)
 ax.set_xlabel(f"% of the {len(WEIGHTINGS)} score weightings in which the destination is in the top {TOP_K}"); ax.set_title("How safe is each expansion pick? (green = stable, amber = depends on the weights)")
 fig.tight_layout(); pth = os.path.join(OUT_DIR, "obj5_expansion_stability.png"); fig.savefig(pth, dpi=130, bbox_inches="tight"); plt.close(fig); show_png(pth)
else:
 print("\n(expansion pairs not found: run step 12 first to check the expansion ranking)")
metrics5 = pd.DataFrame(rows)
oof5 = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
stability5 = stability
verdict5 = pd.DataFrame(verdicts)
metrics5.to_csv(os.path.join(OUT_DIR, "obj5_model_metrics.csv"), index=False)
oof5.to_csv(os.path.join(OUT_DIR, "obj5_cross_validated_predictions.csv"), index=False)
stability5.to_csv(os.path.join(OUT_DIR, "obj5_expansion_stability.csv"), index=False)
verdict5.to_csv(os.path.join(OUT_DIR, "obj5_verdict.csv"), index=False)
print("\n=== VERDICT ===")
try:
 from IPython.display import display
 display(verdict5)
except Exception:
 print(verdict5.to_string(index=False))
for t in TASKS_OBJ5 + ["Expansion_Ranking"]:
 v = verdict5[verdict5["task"] == t]
 if len(v):
  nf = int((v["passed"] == "FAIL").sum())
  print(f"{t}: " + ("passes every check." if nf == 0 else f"{nf} check(s) failed. With so few routes, use it to shortlist and rank for further study, not to commit capital, and say so in the README."))
print(f"\nSaved to {OUT_DIR}")
if WRITE_BI and len(metrics5):
 try:
  import pyodbc
  drv = ([x for x in pyodbc.drivers() if "ODBC Driver 18" in x] + [x for x in pyodbc.drivers() if "ODBC Driver 17" in x] + [x for x in pyodbc.drivers() if "SQL Server" in x])[0]
  extra = ";TrustServerCertificate=yes" if "ODBC Driver" in drv else ""
  conn = pyodbc.connect(f"DRIVER={{{drv}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes{extra}")
  cur = conn.cursor(); cur.fast_executemany = True
  f = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
  g = lambda r, k: f(getattr(r, k, np.nan))
  cur.execute("IF OBJECT_ID('dbo.bi_obj5_model_metrics') IS NOT NULL DROP TABLE dbo.bi_obj5_model_metrics")
  cur.execute("""CREATE TABLE dbo.bi_obj5_model_metrics(task NVARCHAR(40), scope NVARCHAR(40), model NVARCHAR(80), kind NVARCHAR(12), n_routes INT, rmse FLOAT, mae FLOAT, r2 FLOAT, bias FLOAT,
                       rank_corr FLOAT, top_quarter_hit_rate FLOAT, rmse_ci_low FLOAT, rmse_ci_high FLOAT, r2_ci_low FLOAT, r2_ci_high FLOAT, rank_corr_ci_low FLOAT, rank_corr_ci_high FLOAT)""")
  names = ["rmse", "mae", "r2", "bias", "rank_corr", "top_quarter_hit_rate", "rmse_ci_low", "rmse_ci_high", "r2_ci_low", "r2_ci_high", "rank_corr_ci_low", "rank_corr_ci_high"]
  cur.executemany("INSERT INTO dbo.bi_obj5_model_metrics VALUES (" + ",".join(["?"] * 17) + ")",
      [(r.task, r.scope, r.model, r.kind, int(r.n)) + tuple(g(r, k) for k in names) for r in metrics5.itertuples()])
  cur.execute("IF OBJECT_ID('dbo.bi_obj5_expansion_stability') IS NOT NULL DROP TABLE dbo.bi_obj5_expansion_stability")
  cur.execute("""CREATE TABLE dbo.bi_obj5_expansion_stability(rank_no INT, destination_iata NVARCHAR(20), best_hub NVARCHAR(20), dest_city NVARCHAR(100), dest_country NVARCHAR(100), pred_margin FLOAT,
                       margin_low FLOAT, margin_high FLOAT, pred_incident_rate FLOAT, expansion_score FLOAT, features_outside_training_range INT, share_of_weightings_in_top5_pct FLOAT)""")
  if len(stability5):
   t_ = lambda v: None if v is None or pd.isna(v) else str(v)
   cur.executemany("INSERT INTO dbo.bi_obj5_expansion_stability VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
       [(int(r["rank"]), t_(r.get("destination_iata")), t_(r.get("best_hub")), t_(r.get("dest_city")), t_(r.get("dest_country")), f(r.get("pred_margin")), f(r.get("margin_low")),
       f(r.get("margin_high")), f(r.get("pred_incident_rate")), f(r.get("expansion_score")),
       None if pd.isna(r.get("features_outside_training_range", np.nan)) else int(r["features_outside_training_range"]), f(r["share_of_weightings_in_top5_pct"]))
       for r in stability5.to_dict("records")])
  conn.commit(); conn.close()
  print("Wrote dbo.bi_obj5_model_metrics and dbo.bi_obj5_expansion_stability (for Power BI)")
 except Exception as e:
  print("(could not write the bi_obj5_* tables:", str(e)[:150], ")")
```

---

## 18. Business Analysis

Script: `python/15_business_analysis.py`. It turns predictions into decisions, using test-set predictions only. The results are written back to SQL Server as `bi_ba_*` tables for Power BI.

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

**Customer segments (23,251 customers)**

| Segment | Customers | Defining traits | Churn rate |
|---|---|---|---|
| 0 | 17,058 | Few bookings, few delays | about 32% |
| 1 | 4,411 | Many bookings, many delays, high tier | 14.8% |
| 2 | 1,782 | Business and first class, corporate, short tenure | 39.2% |

**Routes:** five destinations are ranked "launch first", with predicted margins of 16% to 18%.

### Charts

<img width="2080" height="1040" alt="business_analysis_overview" src="https://github.com/user-attachments/assets/43f0737f-4760-4b3d-839e-a92ca2ce6dd3" />
</p>

### Code: business analysis (Python)

```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
OUT_DIR = os.path.join(_BASE, "aurelia_business_analysis")
os.makedirs(OUT_DIR, exist_ok=True)
OBJECTIVES = {1: "Sales and Channel Demand Forecaster", 2: "Operational Safety and Profit Margin Predictor",
   3: "Booking and Account Fraud Detector", 4: "Churn and Satisfaction Predictor",
   5: "Customer and Route Expansion Engine"}
BAND_ACTION = {
 2: {"High": "Pre-departure review: spare aircraft or crew, tighter turnaround checks",
  "Medium": "Monitor on the day of operation", "Low": "Normal operations"},
 3: {"High": "Manual review before ticketing or redemption", "Medium": "Extra verification step (OTP, card check)",
  "Low": "Auto-approve"},
 4: {"High": "Retention offer plus personal outreach", "Medium": "Targeted email or loyalty nudge", "Low": "No action, keep engaged"},
}
SEGMENT_NOTE = "Review the defining traits and set one retention or upsell play per segment"
def connect():
 import pyodbc
 drivers = [d for d in pyodbc.drivers() if "SQL Server" in d]
 pref = next((d for d in ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server") if d in drivers), drivers[-1])
 return pyodbc.connect(f"DRIVER={{{pref}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes;TrustServerCertificate=yes;")
def read_table(conn, name):
 try:
  return pd.read_sql(f"SELECT * FROM dbo.{name}", conn)
 except Exception:
  return pd.DataFrame()
def write_table(conn, df, table):
 cur = conn.cursor()
 cur.execute(f"IF OBJECT_ID('dbo.{table}') IS NOT NULL DROP TABLE dbo.{table}")
 cols = []
 for c in df.columns:
  t = "FLOAT" if pd.api.types.is_float_dtype(df[c]) else ("BIGINT" if pd.api.types.is_integer_dtype(df[c]) else "NVARCHAR(600)")
  cols.append(f"[{c}] {t} NULL")
 cur.execute(f"CREATE TABLE dbo.{table} ({', '.join(cols)})")
 data = []
 for row in df.itertuples(index=False):
  data.append([None if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))) else
     (str(v)[:600] if isinstance(v, str) else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else str(v)[:600])))
     for v in row])
 cur.fast_executemany = True
 if data:
  cur.executemany(f"INSERT INTO dbo.{table} VALUES ({','.join('?' * len(df.columns))})", data)
 conn.commit()
def num(v):
 try:
  v = float(v)
  return None if np.isnan(v) else v
 except Exception:
  return None
def winner(m, task):
 s = m[m["task"] == task] if len(m) else m
 if not len(s):
  return None
 w = s[s["kind"] == "winner"]
 if not len(w):
  w = s[s["kind"] != "baseline"]
 return w.iloc[0] if len(w) else None
def best_baseline(m, task, col, higher_better):
 s = m[(m["task"] == task) & (m["kind"] == "baseline")] if len(m) else m
 s = s[s[col].notna()] if len(s) and col in s else s
 if not len(s):
  return None
 return float(s[col].max() if higher_better else s[col].min())
def pct(v, d=1):
 return "n/a" if v is None else f"{100 * v:.{d}f}%"
def fnum(v, d=2):
 return "n/a" if v is None else f"{v:,.{d}f}"
def add(rows, obj, task, kpi, value, unit, reading):
 rows.append(dict(objective_no=obj, objective=OBJECTIVES[obj], task=task, kpi=kpi, value=num(value), unit=unit, reading=reading))
def analyse(T):
 headline, actions, values, findings = [], [], [], []
 def find(obj, text):
  findings.append(dict(objective_no=obj, objective=OBJECTIVES[obj], finding_no=sum(f["objective_no"] == obj for f in findings) + 1, finding=text))
 def act(obj, task, gtype, gname, size, rate, rate_name, action):
  actions.append(dict(objective_no=obj, objective=OBJECTIVES[obj], task=task, group_type=gtype, group_name=str(gname),
       size=num(size), rate=num(rate), rate_name=rate_name, recommended_action=action))
 m, ch = T["bi_obj1_model_metrics"], T["bi_obj1_error_by_channel"]
 for task in (sorted(m["task"].unique()) if len(m) else []):
  w = winner(m, task)
  if w is None:
   continue
  base = best_baseline(m, task, "wape", False)
  add(headline, 1, task, "Forecast error (WAPE)", w["wape"], "ratio", f"{pct(num(w['wape']))} of demand is mis-forecast on average" + (f"; best simple rule is {pct(base)}" if base else ""))
  add(headline, 1, task, "Forecast bias", w["bias_pct"], "ratio", "Positive = over-forecast, negative = under-forecast")
  add(headline, 1, task, "R squared", w["r2"], "score", "Share of month-to-month movement the model explains")
  gain = (1 - w["wape"] / base) if base and base > 0 and num(w["wape"]) is not None else None
  find(1, f"{task.replace('_', ' ')}: the model is off by about {pct(num(w['wape']))} (WAPE)" + (f", {pct(gain, 0)} better than the best simple rule." if gain is not None and gain > 0 else ", not better than a simple rule, so use it as a second opinion only."))
  c = ch[ch["task"] == task] if len(ch) else ch
  if len(c):
   tot = c["actual"].sum()
   overall = c["abs_err"].sum() / tot if tot else np.nan
   for r in c.sort_values("actual", ascending=False).itertuples():
    share = r.actual / tot if tot else None
    careful = num(r.wape) is not None and not np.isnan(overall) and r.wape > 1.5 * overall
    act(1, task, "Channel", r.channel, r.actual, r.wape, "WAPE",
     ("Forecast is weaker here: plan with a buffer and review monthly" if careful else "Use the forecast for capacity, pricing and marketing budget") + f" (share of demand {pct(share)})")
   top = c.sort_values("actual", ascending=False).iloc[0]
   worst = c.sort_values("wape", ascending=False).iloc[0]
   find(1, f"{task.replace('_', ' ')}: {top['channel']} is the largest channel ({pct(top['actual'] / tot)} of test-period demand); {worst['channel']} is the hardest to forecast (WAPE {pct(num(worst['wape']))}).")
 m, rb, op = T["bi_obj2_model_metrics"], T["bi_obj2_risk_bands"], T["bi_obj2_operating_points"]
 for task in (sorted(m["task"].unique()) if len(m) else []):
  w = winner(m, task)
  if w is None:
   continue
  if num(w.get("pr_auc")) is not None:
   add(headline, 2, task, "PR-AUC", w["pr_auc"], "score", f"Event rate in test flights {pct(num(w['base_rate']))}")
   add(headline, 2, task, "Lift over random", w["lift"], "x", "PR-AUC divided by the event rate")
   o = op[op["task"] == task] if len(op) else op
   if len(o):
    pick = o.iloc[(o["flag_share_pct"] - 10).abs().argsort().iloc[0]]
    add(headline, 2, task, f"Events caught when flagging top {pick['flag_share_pct']:.0f}% of flights", pick["recall"], "ratio",
     f"{pct(num(pick['recall']), 0)} of real events sit in the flagged {pick['flag_share_pct']:.0f}% of flights")
    find(2, f"{task.replace('_', ' ')}: flagging the riskiest {pick['flag_share_pct']:.0f}% of flights catches {pct(num(pick['recall']), 0)} of events ({fnum(num(pick['lift']), 1)}x better than random).")
  elif num(w.get("rmse")) is not None:
   add(headline, 2, task, "Margin RMSE", w["rmse"], "margin points", "Typical size of the margin prediction error")
   add(headline, 2, task, "R squared", w["r2"], "score", "Share of margin variation explained")
   if num(w.get("within_5pp")) is not None:
    add(headline, 2, task, "Predictions within 5 points", w["within_5pp"], "ratio", "Share of flights where predicted margin is within 5 percentage points")
    find(2, f"{task.replace('_', ' ')}: {pct(num(w['within_5pp']), 0)} of flights are predicted within 5 margin points.")
  r = rb[rb["task"] == task] if len(rb) else rb
  for x in r.itertuples():
   rate = getattr(x, "event_rate", None)
   rate = rate if num(rate) is not None else getattr(x, "loss_rate", None)
   act(2, task, "Risk band", x.risk_band, x.flights, rate, "event or loss rate", BAND_ACTION[2].get(x.risk_band, ""))
  hi = r[r["risk_band"] == "High"] if len(r) else r
  if len(hi) and num(hi.iloc[0].get("share_of_all_events_pct")) is not None:
   find(2, f"{task.replace('_', ' ')}: the High band holds {fnum(num(hi.iloc[0]['share_of_all_events_pct']), 0)}% of all events in {int(hi.iloc[0]['flights'])} flights.")
 m, rb, op = T["bi_obj3_model_metrics"], T["bi_obj3_risk_bands"], T["bi_obj3_operating_points"]
 for task in (sorted(m["task"].unique()) if len(m) else []):
  w = winner(m, task)
  if w is None:
   continue
  add(headline, 3, task, "Fraud rate in test data", w["fraud_rate"], "ratio", f"{int(w['fraud_cases'])} fraud cases in {int(w['n_rows']):,} records")
  add(headline, 3, task, "PR-AUC", w["pr_auc"], "score", "Main ranking score for rare fraud")
  add(headline, 3, task, "Fraud caught when reviewing top 5%", w["recall_at_5pct"], "ratio", f"Precision at 5% review: {pct(num(w['precision_at_5pct']))}")
  find(3, f"{task.replace('_', ' ')}: reviewing the top 5% of records catches {pct(num(w['recall_at_5pct']), 0)} of fraud (base rate {pct(num(w['fraud_rate']))}).")
  for x in (rb[rb["task"] == task] if len(rb) else rb).itertuples():
   act(3, task, "Risk band", x.risk_band, x.cases, x.fraud_rate, "fraud rate", BAND_ACTION[3].get(x.risk_band, "") + f" ({fnum(num(x.share_of_all_fraud_pct), 0)}% of all fraud)")
  o = op[op["task"] == task] if len(op) else op
  if len(o):
   b = o.sort_values("net_benefit_usd_illustrative", ascending=False).iloc[0]
   values.append(dict(objective_no=3, task=task, scenario=f"Review top {b['review_share_pct']:.0f}% of records", people_or_cases=num(b["cases_reviewed"]),
       events_reached=num(b["fraud_caught"]), events_total=num(b["fraud_total"]), net_benefit_usd_illustrative=num(b["net_benefit_usd_illustrative"]),
       assumption="ILLUSTRATIVE: set in step 14 (fraud loss per missed case and cost per review). Replace with real figures."))
   find(3, f"{task.replace('_', ' ')}: under the placeholder costs in step 14, the best review share is about {b['review_share_pct']:.0f}% (illustrative net benefit ${num(b['net_benefit_usd_illustrative']):,.0f}). Treat as a planning shape, not savings.")
 m, rb, op, seg = T["bi_obj4_model_metrics"], T["bi_obj4_risk_bands"], T["bi_obj4_operating_points"], T["bi_obj4_segment_summary"]
 for task in (sorted(m["task"].unique()) if len(m) else []):
  w = winner(m, task)
  if w is None:
   continue
  if num(w.get("pr_auc")) is not None:
   add(headline, 4, task, "Churn base rate", w["base_rate"], "ratio", "Share of test customers who churned")
   add(headline, 4, task, "PR-AUC", w["pr_auc"], "score", f"Lift {fnum(num(w['lift']), 1)}x over random")
   add(headline, 4, task, "Churners reached in top 20% offer list", w["recall_top20"], "ratio", f"Precision {pct(num(w['precision_top20']))}")
   find(4, f"{task.replace('_', ' ')}: an offer list of the top 20% reaches {pct(num(w['recall_top20']), 0)} of churners.")
   o = op[op["task"] == task] if len(op) else op
   if len(o):
    b = o.sort_values("net_benefit_usd_illustrative", ascending=False).iloc[0]
    values.append(dict(objective_no=4, task=task, scenario=f"Offer to top {b['contact_share_pct']:.0f}% of customers", people_or_cases=num(b["customers_contacted"]),
        events_reached=num(b["churners_reached"]), events_total=num(b["churners_total"]), net_benefit_usd_illustrative=num(b["net_benefit_usd_illustrative"]),
        assumption="ILLUSTRATIVE: value per retained customer, save rate and offer cost are placeholders set in step 14. Replace with real figures."))
    find(4, f"{task.replace('_', ' ')}: best illustrative offer share is about {b['contact_share_pct']:.0f}% of customers (net ${num(b['net_benefit_usd_illustrative']):,.0f} under placeholder assumptions).")
  elif num(w.get("rmse")) is not None:
   add(headline, 4, task, "Satisfaction RMSE", w["rmse"], "points", "Typical error of the predicted satisfaction score")
   if num(w.get("within_1pt")) is not None:
    add(headline, 4, task, "Predictions within 1 point", w["within_1pt"], "ratio", "Share of customers predicted within one satisfaction point")
  r = rb[rb["task"] == task] if len(rb) else rb
  for x in r.itertuples():
   act(4, task, "Risk band", x.risk_band, x.rows_in_band, getattr(x, "outcome_rate", None), "outcome rate", BAND_ACTION[4].get(x.risk_band, ""))
 for x in (seg.itertuples() if len(seg) else []):
  act(4, "Customer_Segmentation", "Customer segment", f"Segment {x.segment}", x.customers, x.churn_rate, "churn rate",
   f"{x.defining_traits} | {SEGMENT_NOTE}")
 if len(seg):
  s = seg.sort_values("churn_rate", ascending=False)
  find(4, f"Segment {int(s.iloc[0]['segment'])} has the highest churn ({pct(num(s.iloc[0]['churn_rate']))}); segment {int(s.iloc[-1]['segment'])} the lowest ({pct(num(s.iloc[-1]['churn_rate']))}).")
 m, rk, st = T["bi_obj5_model_metrics"], T["bi_obj5_expansion_ranking"], T["bi_obj5_expansion_stability"]
 for task in (sorted(m["task"].unique()) if len(m) else []):
  mm = m[(m["task"] == task) & (m["kind"] != "baseline")]
  if "scope" in mm and len(mm[mm["scope"].str.contains("test", case=False, na=False)]):
   mm = mm[mm["scope"].str.contains("test", case=False, na=False)]
  w = mm[mm["kind"] == "winner"] if "kind" in mm else mm
  w = (w if len(w) else mm).iloc[0] if len(mm) else None
  if w is None:
   continue
  add(headline, 5, task, "R squared (test routes)", w["r2"], "score", f"{int(w['n_routes'])} test routes, so read as a range ({fnum(num(w['r2_ci_low']))} to {fnum(num(w['r2_ci_high']))})")
  add(headline, 5, task, "Rank correlation", w["rank_corr"], "score", "How well the model orders routes best to worst")
  if num(w.get("top_quarter_hit_rate")) is not None:
   add(headline, 5, task, "Top-quarter hit rate", w["top_quarter_hit_rate"], "ratio", "Share of the true best quarter of routes that the model also puts in its top quarter")
 if len(rk):
  rk = rk.sort_values("rank_no")
  for x in rk.itertuples():
   stab = None
   if len(st):
    s_ = st[st["destination_iata"] == x.destination_iata]
    stab = num(s_.iloc[0]["share_of_weightings_in_top5_pct"]) if len(s_) else None
   warn = " | Extrapolation warning: verify with a market study" if getattr(x, "extrapolation_warning", 0) else ""
   act(5, "Route_Expansion", f"Expansion tier: {x.tier}", f"{x.dest_city} ({x.destination_iata}) via {x.best_hub}", x.demand_searches, x.expansion_score, "expansion score",
    f"Predicted margin {fnum(num(x.pred_margin), 1)} (range {fnum(num(x.margin_low), 1)} to {fnum(num(x.margin_high), 1)})"
    + (f", in top 5 under {stab:.0f}% of weightings" if stab is not None else "") + warn)
  top = rk.head(5)
  find(5, "Launch-first candidates: " + ", ".join(f"{r.dest_city} ({r.destination_iata})" for r in top.itertuples()) + ".")
  if len(st):
   stable = st[st["share_of_weightings_in_top5_pct"] >= 60]
   find(5, f"{len(stable)} of the top candidates stay in the top 5 under at least 60% of the tested score weightings; the rest depend on how you weigh profit, demand and safety.")
  ext = int(rk["extrapolation_warning"].fillna(0).sum()) if "extrapolation_warning" in rk else 0
  if ext:
   find(5, f"{ext} candidate destinations sit outside the range the model learned from, so treat their margins as rough.")
 find(5, "Route data is small (about 92 routes), so expansion scores are a shortlist for analysts, not a final decision.")
 drv = []
 for n in range(1, 6):
  fi = T[f"bi_obj{n}_feature_importance"]
  for task in (sorted(fi["task"].unique()) if len(fi) else []):
   for r in fi[fi["task"] == task].sort_values("importance_rank").head(5).itertuples():
    drv.append(dict(objective_no=n, objective=OBJECTIVES[n], task=task, importance_rank=int(r.importance_rank), feature=r.feature,
        family=getattr(r, "family", None), importance_share_pct=num(r.importance_share_pct), reading=r.reading))
  if len(fi):
   t0 = fi.sort_values("importance_rank").iloc[0]
   find(n, f"Top driver ({t0['task'].replace('_', ' ')}): {t0['feature']}. {t0['reading']}")
 to = lambda rows, cols=None: pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
 out = {"bi_ba_headline": to(headline, ["objective_no", "objective", "task", "kpi", "value", "unit", "reading"]),
  "bi_ba_action_list": to(actions, ["objective_no", "objective", "task", "group_type", "group_name", "size", "rate", "rate_name", "recommended_action"]),
  "bi_ba_value_estimate": to(values, ["objective_no", "task", "scenario", "people_or_cases", "events_reached", "events_total", "net_benefit_usd_illustrative", "assumption"]),
  "bi_ba_drivers": to(drv, ["objective_no", "objective", "task", "importance_rank", "feature", "family", "importance_share_pct", "reading"]),
  "bi_ba_findings": to(findings, ["objective_no", "objective", "finding_no", "finding"])}
 for k in ("objective_no", "finding_no", "importance_rank"):
  for df in out.values():
   if k in df:
    df[k] = df[k].astype("int64")
 return out
def overview_chart(T, path):
 fig, ax = plt.subplots(2, 3, figsize=(16, 8))
 ax = ax.ravel()
 c = T["bi_obj1_error_by_channel"]
 if len(c):
  c = c[c["task"] == c["task"].iloc[0]].sort_values("actual", ascending=True)
  ax[0].barh(c["channel"], c["actual"], color="#1f3a5f"); ax[0].set_title("1  Demand by channel (test period)")
 for i, (n, key, col, t) in enumerate([(2, "bi_obj2_risk_bands", "event_rate", "2  Event rate by risk band"),
          (3, "bi_obj3_risk_bands", "fraud_rate", "3  Fraud rate by risk band"),
          (4, "bi_obj4_risk_bands", "outcome_rate", "4  Outcome rate by risk band")], start=1):
  d = T[key]
  if len(d) and col in d:
   d = d[d["task"] == d["task"].iloc[0]]
   order = [b for b in ("High", "Medium", "Low") if b in set(d["risk_band"])]
   d = d.set_index("risk_band").loc[order]
   ax[i].bar(d.index, d[col], color=["#b03a2e", "#d4a017", "#2e7d32"][:len(d)]); ax[i].set_title(t + f"\n({T[key]['task'].iloc[0]})", fontsize=10)
 r = T["bi_obj5_expansion_ranking"]
 if len(r):
  r = r.sort_values("rank_no").head(10).iloc[::-1]
  ax[4].barh(r["destination_iata"], r["expansion_score"], color="#1f3a5f"); ax[4].set_title("5  Top 10 expansion candidates")
 s = T["bi_obj4_segment_summary"]
 if len(s):
  ax[5].bar(s["segment"].astype(str), s["churn_rate"], color="#1f3a5f"); ax[5].set_title("4  Churn rate by customer segment")
 for a in ax:
  a.spines[["top", "right"]].set_visible(False)
 plt.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
def main():
 conn = connect()
 names = [f"bi_obj{n}_{s}" for n, ss in {1: ["model_metrics", "error_by_channel", "feature_importance"], 2: ["model_metrics", "risk_bands", "operating_points", "feature_importance"],
           3: ["model_metrics", "risk_bands", "operating_points", "feature_importance"],
           4: ["model_metrics", "risk_bands", "operating_points", "segment_summary", "feature_importance"],
           5: ["model_metrics", "expansion_ranking", "expansion_stability", "feature_importance"]}.items() for s in ss]
 T = {n: read_table(conn, n) for n in names}
 for n in range(1, 6):
  got = sum(len(v) > 0 for k, v in T.items() if k.startswith(f"bi_obj{n}_"))
  print(f"Objective {n}: {got} source tables found" + ("" if got else "   (run steps 12 to 14 for this objective, then re-run this step)"))
 res = analyse(T)
 for name, df in res.items():
  df.to_csv(os.path.join(OUT_DIR, name + ".csv"), index=False)
  print(f"{name}: {len(df)} rows")
 try:
  overview_chart(T, os.path.join(OUT_DIR, "business_analysis_overview.png"))
  from IPython.display import Image, display
  display(Image(os.path.join(OUT_DIR, "business_analysis_overview.png")))
 except Exception as e:
  print("(chart skipped:", e, ")")
 lines = ["# Aurelia Global Airways: business analysis", ""]
 for n, nm in OBJECTIVES.items():
  lines += [f"## Objective {n}: {nm}", ""]
  lines += [f"- {r.finding}" for r in res["bi_ba_findings"][res["bi_ba_findings"]["objective_no"] == n].itertuples()] or ["- No results yet."]
  lines.append("")
 lines += ["_Money figures are illustrative placeholders, not real savings. Probabilities rank risk; they are not calibrated._"]
 open(os.path.join(OUT_DIR, "business_analysis_summary.md"), "w", encoding="utf-8").write("\n".join(lines))
 print("\n".join(lines))
 if WRITE_BI:
  try:
   for name, df in res.items():
    write_table(conn, df, name)
   print("\nWrote 5 dbo.bi_ba_* tables to SQL Server for Power BI.")
  except Exception as e:
   print("Could not write bi_ba_* tables:", e)
 conn.close()
 print(f"\nFiles saved in {OUT_DIR}")
if __name__ == "__main__":
 main()
```

---

## 19. Machine Learning Objectives

Script: `python/16_ml_objectives.py`. One scorecard that puts each objective next to its result on unseen data. It writes `bi_ml_objectives` to SQL Server for Power BI. The rules were fixed before looking at results.

| Confidence | Rule | Priority | Decision |
|---|---|---|---|
| **Strong** | Beats the best baseline by 20% or more | High | **Go** |
| **Moderate** | Beats the baseline by 0 to 20% | Medium | **Pilot, then scale** |
| **Weak** | Does not beat the baseline | Low | **Pilot first, hold investment** |

Objective 5 is capped at Moderate because it rests on about 92 routes.

| # | Objective | ML task | Confidence | Decision |
|---|---|---|---|---|
| 1 | Sales and Channel Demand Forecaster | Regression | Moderate | Pilot, then scale |
| 2 | Operational Safety and Profit Margin Predictor | Classification + regression | Strong | **Go** |
| 3 | Booking and Account Fraud Detector | Classification | Strong | **Go** |
| 4 | Churn and Satisfaction Predictor | Classification + regression + clustering | Moderate | Pilot, then scale |
| 5 | Customer and Route Expansion Engine | Regression + clustering | Moderate | Pilot, then scale |

**Scorecard: 9 of 11 models beat their baseline. 2 Go, 3 Pilot.**

### Charts

<img width="2080" height="910" alt="ml_objectives_chart" src="https://github.com/user-attachments/assets/e6919641-bfd0-4aaf-9904-dddbc43f6cb6" />
</p>

### Code: machine learning objectives (Python)

```python
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
WRITE_BI = True
SERVER, DATABASE = r"localhost\SQLEXPRESS", "Aurelia_Airways"
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
OUT_DIR = os.path.join(_BASE, "aurelia_ml_objectives")
os.makedirs(OUT_DIR, exist_ok=True)
TASKS = {
 "Demand_Tickets":        (1, "Sales and Channel Demand Forecaster", "How many tickets will each sales channel sell next month?", "Regression", "Monthly tickets per channel", "Time split, month-based folds", "wape", False),
 "Demand_Revenue":        (1, "Sales and Channel Demand Forecaster", "How much revenue will each sales channel bring next month?", "Regression", "Monthly revenue (USD) per channel", "Time split, month-based folds", "wape", False),
 "Flight_Delay":          (2, "Operational Safety and Profit Margin Predictor", "Which flights are likely to be delayed?", "Classification", "Flight delayed (yes or no)", "Time split, expanding folds", "pr_auc", True),
 "Flight_Incident":       (2, "Operational Safety and Profit Margin Predictor", "Which flights carry a safety or operational incident risk?", "Classification", "Flight incident (yes or no)", "Time split, expanding folds", "pr_auc", True),
 "Flight_Margin":         (2, "Operational Safety and Profit Margin Predictor", "What profit margin will a flight earn?", "Regression", "Flight margin (%)", "Time split, expanding folds", "rmse", False),
 "Booking_Fraud":         (3, "Booking and Account Fraud Detector", "Which bookings should be reviewed for fraud?", "Classification", "Booking is fraud (yes or no)", "Time split, 3 expanding folds", "pr_auc", True),
 "Redemption_Fraud":      (3, "Booking and Account Fraud Detector", "Which loyalty redemptions should be reviewed for fraud?", "Classification", "Redemption is fraud (yes or no)", "Time split, 3 expanding folds", "pr_auc", True),
 "Customer_Churn":        (4, "Churn and Satisfaction Predictor", "Which customers are likely to churn?", "Classification", "Customer churned (yes or no)", "Stratified 5-fold", "pr_auc", True),
 "Customer_Satisfaction": (4, "Churn and Satisfaction Predictor", "What satisfaction score will a customer give?", "Regression", "Satisfaction score", "Grouped by customer, 5-fold", "rmse", False),
 "Customer_Segmentation": (4, "Churn and Satisfaction Predictor", "Which natural customer groups exist?", "Clustering", "None (unsupervised); groups found by KMeans or GMM", "k from 3 to 7, stability check", "silhouette", True),
 "Route_Margin":          (5, "Customer and Route Expansion Engine", "How profitable is a route?", "Regression", "Route margin", "Repeated 5-fold x 3 (small data)", "rmse", False),
 "Route_Incident":        (5, "Customer and Route Expansion Engine", "How safe is a route?", "Regression", "Route incident rate", "Repeated 5-fold x 3 (small data)", "rmse", False),
}
METRIC_LABEL = {"wape": "WAPE (error as share of demand, lower is better)", "pr_auc": "PR-AUC (higher is better)", "rmse": "RMSE (lower is better)",
    "silhouette": "Silhouette (higher is better)"}
EXTRA = {"Flight_Delay": ["lift"], "Flight_Incident": ["lift"], "Booking_Fraud": ["recall_at_5pct"], "Redemption_Fraud": ["recall_at_5pct"],
  "Customer_Churn": ["recall_top20"], "Customer_Satisfaction": ["within_1pt"], "Flight_Margin": ["within_5pp"], "Route_Margin": ["rank_corr"], "Route_Incident": ["rank_corr"],
  "Demand_Tickets": ["r2"], "Demand_Revenue": ["r2"], "Customer_Segmentation": ["davies_bouldin"]}
def connect():
 import pyodbc
 drivers = [d for d in pyodbc.drivers() if "SQL Server" in d]
 pref = next((d for d in ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server") if d in drivers), drivers[-1])
 return pyodbc.connect(f"DRIVER={{{pref}}};SERVER={SERVER};DATABASE={DATABASE};Trusted_Connection=yes;TrustServerCertificate=yes;")
def read_table(conn, name):
 try:
  return pd.read_sql(f"SELECT * FROM dbo.{name}", conn)
 except Exception:
  return pd.DataFrame()
def write_table(conn, df, table):
 cur = conn.cursor()
 cur.execute(f"IF OBJECT_ID('dbo.{table}') IS NOT NULL DROP TABLE dbo.{table}")
 cols = [f"[{c}] " + ("FLOAT" if pd.api.types.is_float_dtype(df[c]) else "BIGINT" if pd.api.types.is_integer_dtype(df[c]) else "NVARCHAR(500)") + " NULL" for c in df.columns]
 cur.execute(f"CREATE TABLE dbo.{table} ({', '.join(cols)})")
 data = [[None if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))) else (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else str(v)[:500]) for v in r]
   for r in df.itertuples(index=False)]
 cur.fast_executemany = True
 if data:
  cur.executemany(f"INSERT INTO dbo.{table} VALUES ({','.join('?' * len(df.columns))})", data)
 conn.commit()
def num(v):
 try:
  v = float(v)
  return None if np.isnan(v) else v
 except Exception:
  return None
def pick(m, task):
 """winner row and best baseline row for a task (test scope when a scope column exists)"""
 s = m[m["task"] == task] if len(m) else m
 if len(s) and "scope" in s and s["scope"].astype(str).str.contains("test", case=False).any():
  s = s[s["scope"].astype(str).str.contains("test", case=False)]
 if not len(s):
  return None, s
 w = s[s["kind"] == "winner"]
 if not len(w):
  w = s[s["kind"] != "baseline"]
 return (w.iloc[0] if len(w) else None), s[s["kind"] == "baseline"]
def build(M):
 rows = []
 for task, (n, obj, q, kind, target, split, metric, hib) in TASKS.items():
  w, base = pick(M[f"bi_obj{n}_model_metrics"], task)
  r = dict(objective_no=n, objective=obj, task=task, business_question=q, ml_type=kind, target=target, validation=split,
    winning_model=None, primary_metric=METRIC_LABEL[metric], model_score=None, best_baseline_score=None, improvement_pct=None, supporting_metrics=None, status="Not run yet")
  if w is not None and metric in w and num(w[metric]) is not None:
   sc = num(w[metric])
   bs = None
   if len(base) and metric in base and base[metric].notna().any():
    bs = float(base[metric].max() if hib else base[metric].min())
   imp = None
   if bs not in (None, 0) and sc is not None:
    imp = 100 * ((sc - bs) / abs(bs) if hib else (bs - sc) / abs(bs))
   r.update(winning_model=str(w["model"]), model_score=sc, best_baseline_score=bs, improvement_pct=imp,
     supporting_metrics="; ".join(f"{k}={num(w[k]):.3f}" for k in EXTRA.get(task, []) if k in w and num(w[k]) is not None) or None,
     status="Beats baseline" if imp is not None and imp > 0 else ("No baseline to compare" if bs is None else "Does not beat baseline"))
  elif kind == "Clustering" and w is not None:
   r.update(status="See segmentation metrics")
  rows.append(r)
 df = pd.DataFrame(rows)
 df["objective_no"] = df["objective_no"].astype("int64")
 return df
def make_chart(df, path):
 colors = {1: "#1f3a5f", 2: "#2e7d32", 3: "#b03a2e", 4: "#d4a017", 5: "#6a4c93"}
 fig, ax = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.5, 1]})
 d = df.iloc[::-1].reset_index(drop=True)
 vals = d["improvement_pct"].astype(float)
 ax[0].barh(d["task"], vals.fillna(0), color=[colors[n] for n in d["objective_no"]])
 for i, r in d.iterrows():
  v = vals[i]
  txt = f"{v:+.0f}%  ({r['winning_model']})" if pd.notna(v) else ("clustering: see silhouette" if r["ml_type"] == "Clustering" else "not run yet")
  ax[0].text(max(v, 0) if pd.notna(v) else 0, i, "  " + txt, va="center", fontsize=8)
 ax[0].axvline(0, color="black", lw=0.8)
 ax[0].set_xlabel("Improvement over the best baseline (%, higher is better)")
 ax[0].set_title("Does each model beat its baseline?")
 top = vals.max(skipna=True)
 low = vals.min(skipna=True)
 top = 10.0 if pd.isna(top) else max(float(top), 10.0)
 low = 0.0 if pd.isna(low) else min(float(low), 0.0)
 ax[0].set_xlim(low * 1.3, top * 1.6)
 from matplotlib.patches import Patch
 ax[0].legend(handles=[Patch(color=c, label=f"Objective {n}") for n, c in colors.items()], loc="lower right", fontsize=8)
 cnt = df.groupby(["objective_no", "ml_type"]).size().unstack(fill_value=0).reindex(columns=["Classification", "Regression", "Clustering"], fill_value=0)
 cnt.plot(kind="bar", stacked=True, ax=ax[1], color=["#b03a2e", "#1f3a5f", "#d4a017"], rot=0)
 ax[1].set_title("ML tasks per objective")
 ax[1].set_xlabel("Objective")
 ax[1].set_ylabel("Number of tasks")
 ax[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
 ax[1].set_ylim(0, cnt.sum(axis=1).max() + 1.5)
 ax[1].legend(title="", loc="upper left", ncol=3, fontsize=8, frameon=False)
 for a in ax:
  a.spines[["top", "right"]].set_visible(False)
 plt.tight_layout()
 fig.savefig(path, dpi=130)
 plt.close(fig)
def main():
 conn = connect()
 M = {f"bi_obj{n}_model_metrics": read_table(conn, f"bi_obj{n}_model_metrics") for n in range(1, 6)}
 df = build(M)
 df.to_csv(os.path.join(OUT_DIR, "ml_objectives.csv"), index=False)
 lines = ["# Aurelia Global Airways: ML objectives", "", "Only classification, regression and clustering are used.", ""]
 for n in range(1, 6):
  d = df[df["objective_no"] == n]
  lines += [f"## Objective {n}: {d.iloc[0]['objective']}", ""]
  for r in d.itertuples():
   res = (f"{r.winning_model}: {r.model_score:.3f}" + (f" vs baseline {r.best_baseline_score:.3f} ({r.improvement_pct:+.0f}%)" if r.improvement_pct is not None else "")) if r.model_score is not None else r.status
   lines.append(f"- **{r.task}** ({r.ml_type}): {r.business_question} Target: {r.target}. Result: {res}.")
  lines.append("")
 open(os.path.join(OUT_DIR, "ml_objectives.md"), "w", encoding="utf-8").write("\n".join(lines))
 show = df[["objective_no", "task", "ml_type", "winning_model", "primary_metric", "model_score", "best_baseline_score", "improvement_pct", "status"]].copy()
 show["primary_metric"] = show["primary_metric"].str.split(" ").str[0]
 print(show.round(3).to_string(index=False))
 try:
  png = os.path.join(OUT_DIR, "ml_objectives_chart.png")
  make_chart(df, png)
  from IPython.display import Image, display
  display(Image(png))
 except Exception as e:
  print("(chart skipped:", e, ")")
 if WRITE_BI:
  try:
   write_table(conn, df, "bi_ml_objectives")
   print("\nWrote dbo.bi_ml_objectives for Power BI.")
  except Exception as e:
   print("Could not write bi_ml_objectives:", e)
 conn.close()
 print(f"\nFiles saved in {OUT_DIR}")
if __name__ == "__main__":
 main()
```

---

## 20. Save Model, Scaler and Features

Script: `python/17_save_model_scaler_features.py`. Everything is written with **joblib**, into `aurelia_deploy/`.

| File | Contents |
|---|---|
| `models/<task>_model.joblib` | The champion model, its name, features, target and task kind |
| `scalers/<task>_scaler.joblib` | The preprocessor fitted on train, with input and output column lists |
| `features/<task>_features.json` | Feature names in the exact order the model expects |
| `encoding/` | The recipe that turns raw columns into model columns |
| `config.json`, `manifest.csv`, `requirements.txt` | Settings, file list and library versions |

The script finishes with a load-and-predict check on the saved files.

### Code: save model, scaler and features (Python)

```python
import os, json, shutil, warnings
from importlib import metadata
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
MODEL_DIR, SCALED_DIR, ENC_DIR = (os.path.join(_BASE, d) for d in ("aurelia_models", "aurelia_scaled", "aurelia_encoded"))
DEPLOY = os.path.join(_BASE, "aurelia_deploy")
CONFIG = {
 "risk_band_top_share": {"Flight_Delay": [0.10, 0.20], "Flight_Incident": [0.10, 0.20], "Booking_Fraud": [0.05, 0.15], "Redemption_Fraud": [0.05, 0.15],
       "Customer_Churn": [0.10, 0.20], "_note": "[High share, Medium share] of ranked scores; the rest is Low. Bands rank risk, probabilities are not calibrated."},
 "route_expansion_score_weights": {"profit": 0.5, "demand": 0.3, "safety": 0.2, "tiers": "Launch first = top 5, Next wave = next 5, Watch = rest"},
 "illustrative_money_assumptions_usd": {"fraud_loss_per_missed_booking": 450, "fraud_loss_per_missed_redemption": 250, "cost_per_fraud_review": 6,
          "value_per_retained_customer": 600, "save_rate": 0.20, "cost_per_retention_offer": 8,
          "_note": "PLACEHOLDERS, not real figures. Replace before showing any money number in the app."},
}
def main():
 if not os.path.isdir(MODEL_DIR):
  raise RuntimeError("aurelia_models folder not found. Run the step 11 files first.")
 for sub in ("models", "scalers", "features", "encoding"):
  os.makedirs(os.path.join(DEPLOY, sub), exist_ok=True)
 preps = {f[:-len("_prep.joblib")]: joblib.load(os.path.join(SCALED_DIR, f)) for f in sorted(os.listdir(SCALED_DIR)) if f.endswith("_prep.joblib")} if os.path.isdir(SCALED_DIR) else {}
 rows = []
 for f in sorted(os.listdir(MODEL_DIR)):
  if not f.endswith("_best.joblib"):
   continue
  task = f[:-len("_best.joblib")]
  r = dict(task=task, model_file=None, scaler_file=None, features_file=None, model_name=None, kind=None, n_model_features=None, check="")
  try:
   bundle = joblib.load(os.path.join(MODEL_DIR, f))
   feats = list(bundle["features"])
   prep = preps.get(task)
   prep_name = task
   if prep is None or not set(feats) <= set(prep["features_out"]):
    prep_name = next((k for k, v in preps.items() if set(feats) <= set(v["features_out"])), None)
    prep = preps.get(prep_name) if prep_name else None
   joblib.dump(bundle, os.path.join(DEPLOY, "models", f"{task}_model.joblib"))
   r.update(model_file=f"models/{task}_model.joblib", model_name=bundle.get("name"), kind=bundle.get("kind"), n_model_features=len(feats))
   spec = dict(task=task, model_name=bundle.get("name"), kind=bundle.get("kind"), target=bundle.get("target"), model_features=feats,
      scaler_from=prep_name, features_in=prep["features_in"] if prep else None, features_out=prep["features_out"] if prep else None)
   if prep is not None:
    joblib.dump(prep, os.path.join(DEPLOY, "scalers", f"{task}_scaler.joblib"))
    r["scaler_file"] = f"scalers/{task}_scaler.joblib" + ("" if prep_name == task else f" (recipe of {prep_name})")
   json.dump(spec, open(os.path.join(DEPLOY, "features", f"{task}_features.json"), "w"), indent=2)
   r["features_file"] = f"features/{task}_features.json"
   sp = os.path.join(SCALED_DIR, f"{task}.pkl")
   m = joblib.load(os.path.join(DEPLOY, "models", f"{task}_model.joblib"))["model"]
   if os.path.exists(sp):
    Xt = pd.read_pickle(sp)["X_test"]
    X = Xt[[c for c in feats if c in Xt.columns]].head(5)
    if len(X.columns) == len(feats):
     p = m.predict(X)
     r["check"] = f"OK (predicted {len(p)} rows)"
    else:
     r["check"] = "Saved. Test-row check skipped (model columns come from another prep)"
   else:
    r["check"] = "Saved. Test-row check skipped (no scaled file)"
  except Exception as e:
   r["check"] = f"FAILED: {e}"
  rows.append(r)
 if os.path.isdir(ENC_DIR):
  for name in ("_spec.pkl", "_roles.pkl", "encoding_log.csv"):
   if os.path.exists(os.path.join(ENC_DIR, name)):
    shutil.copy2(os.path.join(ENC_DIR, name), os.path.join(DEPLOY, "encoding", name))
 else:
  print("Warning: aurelia_encoded not found, so the encoding recipe was not copied. Run step 7.")
 json.dump(CONFIG, open(os.path.join(DEPLOY, "config.json"), "w"), indent=2)
 reqs = []
 for p in ("pandas", "numpy", "scikit-learn", "joblib", "scipy", "streamlit", "matplotlib", "plotly"):
  try:
   reqs.append(f"{p}=={metadata.version(p)}")
  except Exception:
   if p in ("streamlit", "plotly"):
    reqs.append(p)
 open(os.path.join(DEPLOY, "requirements.txt"), "w").write("\n".join(reqs) + "\n")
 man = pd.DataFrame(rows)
 sizes = []
 for r in rows:
  p = os.path.join(DEPLOY, r["model_file"]) if r["model_file"] else None
  sizes.append(round(os.path.getsize(p) / 1e6, 2) if p and os.path.exists(p) else None)
 man["model_mb"] = sizes
 man.to_csv(os.path.join(DEPLOY, "manifest.csv"), index=False)
 print(man[["task", "model_name", "kind", "n_model_features", "model_mb", "check"]].to_string(index=False))
 bad = [r["task"] for r in rows if str(r["check"]).startswith("FAILED")]
 print(f"\nSaved {len(rows)} models to {DEPLOY}" + (f". Problems: {bad}" if bad else ". All loaded fine."))
 if not rows:
  print("No *_best.joblib files found in aurelia_models. Run the step 11 files first.")
if __name__ == "__main__":
 main()
```

---

## 21. Download Model, Scaler and Features

Script: `python/18_download_model_scaler_features.py`. It packs `aurelia_deploy/` into one zip and reopens it to prove the package is not damaged. Library versions are pinned in `requirements.txt`, because a model saved with one scikit-learn version can fail to load with another.

### Streamlit app

**[Open the live Streamlit app](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)**

The app loads the saved files from `aurelia_deploy/` and runs the same pipeline as training: raw inputs go through the saved encoding recipe, then the saved preprocessor, then the model. Pages: Home, Sales and Channel Demand, Safety and Profit Margin, Booking and Account Fraud, Churn and Satisfaction, Route Expansion and Prediction log. Each form shows the most important inputs and fills the rest with typical training values, and a warning appears when a model is not rated Strong. The full app code is in `streamlit/app.py` in this repository.

### Code: download model, scaler and features (Python)

```python
import os, shutil, zipfile
from pathlib import Path
try:
 _BASE = os.path.dirname(os.path.abspath(__file__))
except NameError:
 _BASE = os.getcwd()
DEPLOY = os.path.join(_BASE, "aurelia_deploy")
ZIP = os.path.join(_BASE, "aurelia_deploy.zip")
MAX_MB_WARN = 90
def main():
 if not os.path.isdir(DEPLOY) or not os.path.exists(os.path.join(DEPLOY, "manifest.csv")):
  raise RuntimeError("aurelia_deploy not found. Run step 17 first.")
 with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
  for root, _, files in os.walk(DEPLOY):
   for f in files:
    p = os.path.join(root, f)
    z.write(p, os.path.join("aurelia_deploy", os.path.relpath(p, DEPLOY)))
 with zipfile.ZipFile(ZIP) as z:
  bad = z.testzip()
  names = z.namelist()
 if bad:
  raise RuntimeError(f"Zip check failed on {bad}. Run this step again.")
 n = lambda sub: sum(1 for x in names if f"/{sub}/" in x)
 print(f"Zip OK: {len(names)} files  ({n('models')} models, {n('scalers')} scalers, {n('features')} feature files, {n('encoding')} encoding files)")
 big = [(x, os.path.getsize(os.path.join(DEPLOY, os.path.relpath(x, "aurelia_deploy"))) / 1e6) for x in names]
 big = [(x, s) for x, s in big if s > MAX_MB_WARN]
 for x, s in big:
  print(f"Warning: {x} is {s:.0f} MB. GitHub refuses files over 100 MB; use Git LFS or retrain that model with fewer trees.")
 dl = Path.home() / "Downloads"
 try:
  dl.mkdir(parents=True, exist_ok=True)
  shutil.copy2(ZIP, dl / "aurelia_deploy.zip")
  print(f"Copy saved: {dl / 'aurelia_deploy.zip'}")
 except Exception as e:
  print("Could not copy to Downloads:", e)
 print(f"Zip saved: {ZIP}  ({os.path.getsize(ZIP) / 1e6:.1f} MB)")
 try:
  from IPython.display import FileLink, display
  display(FileLink(os.path.relpath(ZIP, os.getcwd()), result_html_prefix="Click to download: "))
 except Exception:
  pass
if __name__ == "__main__":
 main()
```

### Code: Streamlit app (`app.py`)

```python
#===================================================================================================
AURELIA GLOBAL AIRWAYS  |  BUSINESS OPERATIONS PREDICTIVE SUPPORT SYSTEM  (Streamlit app)
THE MENU (one page per business objective, the same layout as your other Streamlit apps):
    Home                               what is in the app and which models loaded
    1  Sales and channel demand        ticket forecast, revenue forecast (Regression)
    2  Safety and margin               flight delay, flight incident, flight profit margin (Classification & Regression)
    3  Booking and account fraud       booking fraud, loyalty redemption fraud (Classification)
    4  Churn and satisfaction          churn risk, satisfaction score, customer segment (Classification & Regression)
    5  Customers and route expansion   route profit margin, route incident rate (Clustering)
    Prediction log                     every prediction you ran in this session, with a download button
#====================================================================================================
import os, re, glob, json, datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Aurelia Predictive Support System", page_icon="✈️", layout="wide")

# ------------------------------------------------------------------ 1. SETTINGS (edit the wording here)
HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = next((p for p in (os.path.join(HERE, "aurelia_deploy"), os.path.join(os.getcwd(), "aurelia_deploy")) if os.path.isdir(p)), None)

OBJECTIVES = {
    1: "Sales and Channel Demand Forecaster",
    2: "Operational Safety and Profit Margin Predictor",
    3: "Booking and Account Fraud Detector",
    4: "Churn and Satisfaction Predictor",
    5: "Customer and Route Expansion Engine",
}
PAGE_NAMES = {1: "1  Sales and channel demand", 2: "2  Safety and margin", 3: "3  Booking and account fraud",
              4: "4  Churn and satisfaction", 5: "5  Customers and route expansion"}
ABOUT_OBJ = {
    1: "How many tickets and how much revenue will a sales channel bring in? Use it to match seats, staff and budgets to demand.",
    2: "Which flights are likely to be delayed or have an incident, and what profit margin will a flight make?",
    3: "Which bookings and loyalty redemptions look like fraud? Rank them so reviewers look at the riskiest first.",
    4: "Which customers are likely to leave, how satisfied will they be, and which behaviour group do they belong to?",
    5: "What profit margin and incident rate should we expect on a route? Use it to compare routes and candidate destinations.",
}
# task -> (objective number, plain title, what the number means, display format)
TASKS = {
    "Demand_Tickets":        (1, "Ticket demand forecast",        "Expected tickets for the channel and month",       "{:,.0f} tickets"),
    "Demand_Revenue":        (1, "Revenue demand forecast",       "Expected revenue (USD) for the channel and month", "${:,.0f}"),
    "Flight_Delay":          (2, "Flight delay risk",             "Delay risk score",                                 "{:.1%}"),
    "Flight_Incident":       (2, "Flight incident risk",          "Incident risk score",                              "{:.1%}"),
    "Flight_Margin":         (2, "Flight profit margin",          "Expected profit margin (percentage points)",       "{:.1f}"),
    "Booking_Fraud":         (3, "Booking fraud risk",            "Booking fraud risk score",                         "{:.1%}"),
    "Redemption_Fraud":      (3, "Loyalty redemption fraud risk", "Redemption fraud risk score",                      "{:.1%}"),
    "Customer_Churn":        (4, "Customer churn risk",           "Churn risk score",                                 "{:.1%}"),
    "Customer_Satisfaction": (4, "Customer satisfaction score",   "Expected satisfaction score",                      "{:.2f}"),
    "Customer_Segmentation": (4, "Customer segment",              "Behaviour group the customer belongs to",          "Segment {:.0f}"),
    "Route_Margin":          (5, "Route profit margin",           "Expected route margin",                            "{:.1f}"),
    "Route_Incident":        (5, "Route incident rate",           "Expected incident rate on the route",              "{:.3f}"),
}
# which analytical base table (ABT) each task came from; used to read the saved encoding recipe (category names)
TASK_ABT = {"Demand_Tickets": "Channel_Demand", "Demand_Revenue": "Channel_Demand", "Flight_Delay": "Flight_Safety", "Flight_Incident": "Flight_Safety",
            "Flight_Margin": "Flight_Safety", "Booking_Fraud": "Booking_Fraud", "Redemption_Fraud": "Redemption_Fraud", "Customer_Churn": "Customer_Churn",
            "Customer_Satisfaction": "Customer_Satisfaction", "Customer_Segmentation": "Customer_Churn", "Route_Margin": "Route_Training",
            "Route_Incident": "Route_Training"}
ORDERS = {"loyalty_tier": ["Blue", "Silver", "Gold", "Platinum"], "fare_class": ["Economy", "Premium economy", "Business", "First"],
          "preferred_cabin": ["Economy", "Premium economy", "Business", "First"], "priority": ["Low", "Medium", "High", "Urgent", "Critical"]}
# risk tasks: (advice if Act now, advice if Watch, advice if Normal)
ADVICE = {
    "Flight_Delay": ("Add a buffer: spare aircraft or crew, tighter turnaround checks, earlier alerts.", "Some risk. Watch this flight and keep a quick backup plan ready.", "Low risk. Normal handling."),
    "Flight_Incident": ("Add extra pre-departure checks and keep operations control informed.", "Some risk. Make sure the routine checks are complete.", "Low risk. Normal handling."),
    "Booking_Fraud": ("Send to manual review or ask for extra verification (OTP, card check).", "Some risk. Check the payment details before ticketing.", "Low risk. Process as normal."),
    "Redemption_Fraud": ("Hold the redemption for review or ask for extra verification.", "Some risk. Confirm the account owner before approving.", "Low risk. Process as normal."),
    "Customer_Churn": ("Add to the retention offer list and plan personal outreach.", "Some risk. Include in the next loyalty campaign.", "Low risk. Keep the usual contact plan."),
}
ACT_AT, WATCH_AT = 1.5, 1.15      # a score 1.5x the typical case = "Act now"; 1.15x = "Watch"
LOWER = 0.67                       # below 0.67x the typical case = clearly lower than typical
KEY_INPUTS = 12                    # how many inputs are shown up front (the rest sit under "More inputs")


# ------------------------------------------------------------------ 2. LOADING (cached so the app stays fast)
@st.cache_resource
def load_task(task):
    """Load the saved model, scaler and feature list for one task. Returns a dict with 'error' if anything is missing."""
    try:
        model = joblib.load(os.path.join(DEPLOY, "models", f"{task}_model.joblib"))
        scaler = joblib.load(os.path.join(DEPLOY, "scalers", f"{task}_scaler.joblib"))
        with open(os.path.join(DEPLOY, "features", f"{task}_features.json"), encoding="utf-8") as f:
            spec = json.load(f)
        return dict(task=task, model=model["model"], name=model.get("name", ""), prep=scaler["prep"], features_in=list(scaler["features_in"]),
                    model_features=list(spec["model_features"]))
    except Exception as e:
        return dict(task=task, error=str(e)[:200])


@st.cache_resource
def load_encoding():
    """The saved step 7 recipe (names of categories). Optional: without it the app still works, with plainer labels."""
    try:
        return pd.read_pickle(os.path.join(DEPLOY, "encoding", "_spec.pkl"))
    except Exception:
        return {}


def available_tasks():
    files = glob.glob(os.path.join(DEPLOY, "models", "*_model.joblib"))
    return sorted(os.path.basename(f)[:-len("_model.joblib")] for f in files)


@st.cache_data
def load_config():
    p = os.path.join(DEPLOY, "config.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ 3. HELPERS
def kind_of(task, model):
    if "Segmentation" in task:
        return "clustering"
    return "classification" if hasattr(model, "predict_proba") else "regression"


def nice(name):
    return str(name).replace("_", " ").strip().capitalize()


def clean(text):
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_")


def title_of(task):
    return TASKS.get(task, (0, nice(task)))[1]


def show_table(df, **kw):
    """Show a table full width. Works on old and new Streamlit versions (no warnings)."""
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def typical_values(prep):
    """Typical (median) value and a 'normal range' for every input column, read from the fitted scaler."""
    info = {}
    for name, trans, cols in prep.transformers_:
        if name in ("miss", "remainder"):
            continue
        imp = trans.named_steps["imp"] if isinstance(trans, Pipeline) else trans
        sc = trans.named_steps.get("sc") if isinstance(trans, Pipeline) else None
        for i, c in enumerate(cols):
            d = float(imp.statistics_[i]) if np.isfinite(imp.statistics_[i]) else 0.0
            item = dict(default=d, is_flag=sc is None, range=None)
            if sc is not None and hasattr(sc, "mean_") and np.isfinite(sc.scale_[i]):
                item["range"] = (float(sc.mean_[i] - 2 * sc.scale_[i]), float(sc.mean_[i] + 2 * sc.scale_[i]))
            info[c] = item
    return info


def importances(t):
    """How much each input matters to the model (linear, tree and clustering models). Only inputs the model really uses are kept."""
    m = t["model"]
    for attr in ("regressor_", "best_estimator_"):
        m = getattr(m, attr, m)
    if isinstance(m, Pipeline):
        m = m.steps[-1][1]
    n = len(t["model_features"])
    try:
        if hasattr(m, "feature_importances_"):
            v = np.asarray(m.feature_importances_, dtype=float)
        elif hasattr(m, "coef_"):
            v = np.abs(np.asarray(m.coef_, dtype=float)).reshape(-1, n).max(axis=0)
        elif hasattr(m, "cluster_centers_"):
            v = np.var(m.cluster_centers_, axis=0)
        elif hasattr(m, "means_"):
            v = np.var(m.means_, axis=0)
        else:
            v = np.zeros(n)
    except Exception:
        v = np.zeros(n)
    s = pd.Series(v, index=t["model_features"])
    return s[[c for c in s.index if c in t["features_in"]]].sort_values(ascending=False)


def predict(t, raw):
    """raw = DataFrame with the input columns. Returns the prediction for every row."""
    full = pd.DataFrame({c: raw[c] if c in raw.columns else np.nan for c in t["features_in"]}, index=raw.index)
    Z = t["prep"].transform(full)
    if not isinstance(Z, pd.DataFrame):
        Z = pd.DataFrame(Z, columns=t["prep"].get_feature_names_out(), index=raw.index)
    X = Z[t["model_features"]]
    m, kind = t["model"], kind_of(t["task"], t["model"])
    if kind == "classification":
        classes = list(getattr(m, "classes_", [0, 1]))
        return m.predict_proba(X)[:, classes.index(1) if 1 in classes else -1]
    return np.asarray(m.predict(X), dtype=float)


def fill_defaults(t, df, info):
    """Any input the user did not give gets the typical value from the training data."""
    out = df.copy()
    for c in t["features_in"]:
        d = info.get(c, {}).get("default", 0.0)
        out[c] = d if c not in out.columns else pd.to_numeric(out[c], errors="coerce").fillna(d)
    return out


def add_to_log(objective, case, result, verdict):
    st.session_state.setdefault("log", [])
    st.session_state["log"].append({"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "objective": objective, "model": case,
                                    "result": result, "verdict": verdict})


# ------------------------------------------------------------------ 4. THE INPUT FORM (built from the model's own inputs)
def build_items(task, imp, info):
    """Turn the model's inputs into form fields, most important first.
    One-hot columns (channel__Web, channel__OTA ...) become ONE drop-down; ordered, yes/no and frequency columns get readable drop-downs."""
    items, seen = [], {}
    for c in imp.index:
        if "__" in c:
            base = c.split("__")[0]
            if base in seen:
                seen[base]["cols"].append(c)
                continue
            it = dict(kind="cat", base=base, cols=[c])
        elif c.endswith("_ord"):
            it = dict(kind="ord", base=c[:-4], cols=[c])
        elif c.endswith("_bin"):
            it = dict(kind="bin", base=c[:-4], cols=[c])
        elif c.endswith("_freq"):
            it = dict(kind="freq", base=c[:-5], cols=[c])
        elif info.get(c, {}).get("is_flag"):
            it = dict(kind="flag", base=c, cols=[c])
        else:
            it = dict(kind="num", base=c, cols=[c])
        seen[it["base"]] = it
        items.append(it)
    return items


def col_spec(task, base):
    spec = load_encoding().get(TASK_ABT.get(task), {})
    return spec.get(base) if isinstance(spec, dict) else None


def render_item(task, it, info):
    """Draw ONE input and return {column: value}. Every widget has a unique key."""
    key, base, label = f"{task}_{it['base']}", it["base"], nice(it["base"])
    sp = col_spec(task, base) or {}
    c0 = it["cols"][0]
    d0 = info.get(c0, {}).get("default", 0.0)

    if it["kind"] == "cat":
        levels = {}
        for col in it["cols"]:
            lvl = col.split("__", 1)[1]
            orig = next((l for l in sp.get("levels", []) if clean(l) == lvl), lvl.replace("_", " "))
            levels[str(orig)] = col
        baseline = str(sp["levels"][0]) if sp.get("levels") else "Most common / not listed"
        options = [baseline] + list(levels)
        start = next((i + 1 for i, col in enumerate(levels.values()) if info.get(col, {}).get("default", 0) >= 0.5), 0)
        pick = st.selectbox(label, options, index=start, key=key)
        return {col: float(pick == name) for name, col in levels.items()}

    if it["kind"] == "ord":
        order = ORDERS.get(base) or [str(k).capitalize() for k, _ in sorted(sp.get("mapping", {}).items(), key=lambda kv: kv[1])]
        if order:
            pick = st.selectbox(label, order, index=int(min(max(round(d0), 0), len(order) - 1)), key=key)
            return {c0: float(order.index(pick))}

    if it["kind"] == "bin":
        names = [str(k) for k, _ in sorted(sp.get("mapping", {"No": 0, "Yes": 1}).items(), key=lambda kv: kv[1])] if sp.get("mapping") else ["No", "Yes"]
        pick = st.selectbox(label, names, index=int(min(max(round(d0), 0), len(names) - 1)), key=key)
        return {c0: float(names.index(pick))}

    if it["kind"] == "freq" and sp.get("mapping"):
        mp = dict(sorted(sp["mapping"].items(), key=lambda kv: -kv[1]))
        names = [str(k) for k in mp]
        start = int(np.argmin([abs(v - d0) for v in mp.values()]))
        pick = st.selectbox(label, names, index=start, key=key)
        return {c0: float(list(mp.values())[names.index(pick)])}

    if it["kind"] == "flag":
        pick = st.selectbox(label, ["No", "Yes"], index=1 if d0 >= 0.5 else 0, key=key)
        return {c0: float(pick == "Yes")}

    rng = info.get(c0, {}).get("range")
    hint = f"Typical value {d0:,.2f}" + (f". Normal range about {rng[0]:,.1f} to {rng[1]:,.1f}." if rng else ".")
    return {c0: float(st.number_input(label, value=float(d0), step=float(max(round(abs(d0) * 0.05, 2), 0.01)), format="%.2f", help=hint, key=key))}


def warning_signs(values, info):
    """Inputs that sit outside the normal range seen in training."""
    out = []
    for c, v in values.items():
        rng = info.get(c, {}).get("range")
        if rng and not info[c]["is_flag"] and (v < rng[0] or v > rng[1]):
            out.append(f"{nice(re.sub(r'_(ord|bin|freq)$', '', c))} is {'high' if v > rng[1] else 'low'} ({v:,.1f}; normal about {rng[0]:,.1f} to {rng[1]:,.1f})")
    return out[:6]


# ------------------------------------------------------------------ 5. PAGES
def page_home():
    st.title("Aurelia Global Airways")
    st.subheader("Business Operations Predictive Support System")
    st.write("Five prediction objectives, twelve models, one app. Open an objective in the menu on the left, fill in a short form and press **Predict**, "
             "or upload a CSV file to score many cases at once.")
    tasks = available_tasks()
    health = {t: load_task(t) for t in tasks}
    a, b, c = st.columns(3)
    a.metric("Objectives", len(OBJECTIVES))
    b.metric("Models found", len(tasks))
    c.metric("Models loaded without errors", sum("error" not in h for h in health.values()))

    st.markdown("#### The five objectives")
    rows = []
    for n in OBJECTIVES:
        for t, meta in TASKS.items():
            if meta[0] != n:
                continue
            h = health.get(t)
            status = "Not found" if h is None else ("Error: " + h["error"] if "error" in h else "Ready")
            algo = "" if h is None or "error" in h else h.get("name", "")
            rows.append({"Objective": f"{n}. {OBJECTIVES[n]}", "What it predicts": meta[1], "Algorithm": algo, "Status": status})
    show_table(pd.DataFrame(rows), hide_index=True)

    st.markdown("#### How to use it")
    st.markdown("1. Pick an objective in the menu, then pick what you want to predict.\n"
                "2. Fill in what you know. The most important inputs come first; anything you leave alone uses the typical value from the training data.\n"
                "3. Press **Predict**. Every prediction is saved in the **Prediction log**, where you can download it.")
    st.info("Scores rank risk from low to high. They are not exact chances. The data behind the models is synthetic, "
            "so the app demonstrates the method, not real airline performance. Money figures in the project use placeholder costs.")


def single_case(task, t):
    meta = TASKS.get(task, (0, nice(task), "Prediction", "{:.3f}"))
    info, imp = typical_values(t["prep"]), importances(t)
    items = build_items(task, imp, info)
    st.caption(f"{meta[2]}. Algorithm: {t['name'] or 'saved model'}. Inputs are listed most important first.")

    values = {}
    with st.form(f"form_{task}"):
        cols = st.columns(3)
        for i, it in enumerate(items[:KEY_INPUTS]):
            with cols[i % 3]:
                values.update(render_item(task, it, info))
        if len(items) > KEY_INPUTS:
            with st.expander(f"More inputs (optional, {len(items) - KEY_INPUTS} more)"):
                more = st.columns(3)
                for i, it in enumerate(items[KEY_INPUTS:]):
                    with more[i % 3]:
                        values.update(render_item(task, it, info))
        go = st.form_submit_button("Predict", type="primary")
    if not go:
        st.info("Fill in what you know and press **Predict**. With nothing changed you will see the typical case.")
        return

    row = fill_defaults(t, pd.DataFrame([values]), info)
    typical = fill_defaults(t, pd.DataFrame([{}]), info)
    result, base = float(predict(t, row)[0]), float(predict(t, typical)[0])
    kind = kind_of(task, t["model"])
    signs = warning_signs(values, info)
    st.markdown(f"### Result: {meta[1]}")
    verdict = ""
    if kind == "classification":
        ratio = result / base if base > 0 else np.nan
        verdict = "n/a" if not np.isfinite(ratio) else ("Act now" if ratio >= ACT_AT else "Watch" if ratio >= WATCH_AT else "Normal")
        a, b, c = st.columns(3)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case", meta[3].format(base))
        c.metric("Verdict", verdict, f"{min(ratio, 10):.1f}x typical" if np.isfinite(ratio) else None, delta_color="off")
        st.progress(float(min(max(result, 0), 1)))
        act, watch, ok = ADVICE.get(task, ("Review this case.", "Some risk. Keep an eye on it.", "Low risk. Normal handling."))
        {"Act now": st.error, "Watch": st.warning}.get(verdict, st.success)(act if verdict == "Act now" else watch if verdict == "Watch" else ok)
        st.caption("The score ranks risk. It is not an exact probability.")
        shown = meta[3].format(result)
    elif kind == "regression":
        a, b, c = st.columns(3)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case", meta[3].format(base))
        c.metric("Difference from typical", f"{result - base:+,.2f}")
        shown = meta[3].format(result)
    else:
        a, b = st.columns(2)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case falls in", meta[3].format(base))
        st.caption("Segments are behaviour groups. The Power BI dashboard (page 5) shows what defines each group.")
        shown = meta[3].format(result)
    st.markdown("**Inputs outside the normal range:** " + ("; ".join(signs) if signs else "none"))
    with st.expander("Which inputs matter most for this model"):
        st.bar_chart(imp.head(10).rename(index=lambda c: nice(re.sub(r"_(ord|bin|freq)$", "", c).replace("__", " "))))
    add_to_log(f"{meta[0]}. {OBJECTIVES.get(meta[0], '')}", meta[1], shown, verdict or "-")


def many_cases(task, t):
    info, imp = typical_values(t["prep"]), importances(t)
    st.write("Upload a CSV where each row is one case. Use the column names from the template. Columns you leave out use typical values.")
    template = pd.DataFrame([{c: info.get(c, {}).get("default", 0.0) for c in imp.index[:10]}])
    st.download_button("Download a CSV template", template.to_csv(index=False), file_name=f"{task}_template.csv", mime="text/csv", key=f"tpl_{task}")
    up = st.file_uploader("Your CSV file", type="csv", key=f"up_{task}")
    if up is None:
        return
    df = pd.read_csv(up)
    matched = [c for c in df.columns if c in t["features_in"]]
    st.caption(f"{len(df):,} rows. {len(matched)} of your columns match the model inputs; the rest use typical values.")
    if not matched:
        st.error("None of your columns match the model inputs. Download the template and use its column names.")
        return
    out = df.copy()
    kind = kind_of(task, t["model"])
    score = predict(t, fill_defaults(t, df, info))
    if kind == "classification":
        out["risk_score"] = score
        shares = load_config().get("risk_band_top_share", {}).get(task, [0.10, 0.20])
        rank = out["risk_score"].rank(ascending=False, method="first") / len(out)
        out["risk_band"] = np.where(rank <= shares[0], "High", np.where(rank <= shares[0] + shares[1], "Medium", "Low"))
        st.caption(f"Bands rank this file: High = top {shares[0]:.0%} of scores, Medium = next {shares[1]:.0%}, Low = the rest.")
        st.bar_chart(out["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0))
        out = out.sort_values("risk_score", ascending=False)
    elif kind == "regression":
        out["prediction"] = score
        st.metric("Average prediction", f"{score.mean():,.2f}")
        if task.startswith("Route"):
            out = out.sort_values("prediction", ascending=(task == "Route_Incident"))
    else:
        out["segment"] = score.astype(int)
        st.bar_chart(out["segment"].value_counts().sort_index())
    show_table(out.head(200))
    st.download_button("Download scored results", out.to_csv(index=False), file_name=f"{task}_scored.csv", mime="text/csv", key=f"dl_{task}")


def make_objective_page(n):
    def page():
        st.header(f"{n}. {OBJECTIVES[n]}")
        st.write(ABOUT_OBJ[n])
        found = available_tasks()
        mine = [t for t in TASKS if TASKS[t][0] == n and t in found]
        missing = [TASKS[t][1] for t in TASKS if TASKS[t][0] == n and t not in found]
        if missing:
            st.warning("Not found in aurelia_deploy/models: " + ", ".join(missing) + ". Re-run steps 17 and 18 and copy the new folder.")
        if not mine:
            st.error("No model for this objective was found.")
            return
        task = st.radio("What do you want to predict?", mine, format_func=title_of, horizontal=True, key=f"pick_{n}")
        t = load_task(task)
        if "error" in t:
            st.error(f"This model could not be loaded: {t['error']}. Check that scikit-learn matches the training version.")
            return
        one, many = st.tabs(["Single case", "Many cases (CSV file)"])
        with one:
            single_case(task, t)
        with many:
            many_cases(task, t)
    return page


def page_log():
    st.header("Prediction log")
    st.write("Every prediction you run in this session is listed here. Download it to keep a record.")
    log = st.session_state.get("log", [])
    if not log:
        st.info("Nothing yet. Run a prediction on one of the objective pages.")
        return
    table = pd.DataFrame(log)
    show_table(table)
    st.download_button("Download log as CSV", table.to_csv(index=False).encode("utf-8"), "aurelia_prediction_log.csv", "text/csv")
    if st.button("Clear log"):
        st.session_state["log"] = []
        st.rerun()


# ------------------------------------------------------------------ 6. APP START
if DEPLOY is None:
    st.error("The aurelia_deploy folder was not found. Put it next to app.py (see the top of this file), then refresh.")
    st.stop()
if not available_tasks():
    st.error("No models found in aurelia_deploy/models. Run steps 17 and 18 first.")
    st.stop()

PAGES = {"Home": page_home, **{PAGE_NAMES[n]: make_objective_page(n) for n in OBJECTIVES}, "Prediction log": page_log}
st.sidebar.title("Aurelia Global Airways")
st.sidebar.caption("Business Operations Predictive Support System")
choice = st.sidebar.radio("Go to", list(PAGES))
PAGES[choice]()
st.sidebar.caption("Decision support only. Built from the Aurelia ML project (synthetic data).")
```

### Code: Streamlit requirements (`requirements.txt`)

```
# the versions your models were trained with (from your step 17 output)
pandas==3.0.3
numpy==2.4.6
scikit-learn==1.9.0
joblib==1.5.3
scipy==1.18.0
streamlit==1.58.0
matplotlib==3.11.0
plotly==6.7.0
streamlit
```

---

## 22. Key Findings and Insights

Script: `python/19_key_findings_and_insights.py`. Findings are written from the saved results and change wording when a result changes. They are saved as `key_findings.csv` and `key_findings.md`, and as the `bi_key_findings` table for Power BI.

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

### Charts

<img width="1950" height="780" alt="key_findings_chart" src="https://github.com/user-attachments/assets/59cff03b-477d-455d-b036-5e2b66e6efcb" />
</p>

---

## 23. Recommendations

Script: `python/20_recommendations.py`. One recommendation per finding, each with an action, owner, timeframe, priority, KPI and main risk. Priority comes from confidence, and a low-confidence model gets "pilot first" instead of a full rollout. Saved as `recommendations.csv` and the `bi_recommendations` table for Power BI.

| # | Recommendation | Owner | When | Priority |
|---|---|---|---|---|
| 1 | Send the riskiest 5% of bookings and redemptions to manual review | Fraud operations | Now | High |
| 2 | Put extra buffers (spare aircraft or crew, tighter turnaround checks, earlier alerts) on High-risk flights only | Operations Control | 1 to 3 months | High for incidents |
| 3 | Review predicted loss-making flights before departure | Network Planning and Finance | 1 to 3 months | Medium |
| 4 | Publish the monthly channel forecast and hold a buffer on the weakest channel | Revenue Management | 0 to 30 days | Medium for revenue, pilot first for tickets |
| 5 | Give each customer segment its own retention or upsell play, starting with the highest-churn segment | CRM and Marketing | 1 to 3 months | Pilot first |
| 6 | Own the strongest churn driver (tier and service recovery after disruption) and track it monthly | Customer Experience | 3 to 6 months | Pilot first |
| 7 | Validate the five "launch first" destinations on demand, cost and safety, and check out-of-range destinations by hand | Network Planning | 1 to 3 months | Medium |
| 8 | Replace the placeholder costs with real figures and re-run the impact step | Data science and Finance | Next | High |

### Charts

<img width="1950" height="780" alt="recommendations_chart" src="https://github.com/user-attachments/assets/38e16d6c-c12f-4a00-bdfd-1db84c4b9e92" />
</p>

---

## 24. Business Impact (Power BI)

Script: `python/21_business_impact.py`. The test data proves the models **rank** well. It cannot prove how customers or fraudsters **react**. So every money figure uses **placeholder costs, labelled illustrative**, in three scenarios (Low, Base, High).

| Measure | Usual approach | Model-led |
|---|---|---|
| Fraud caught when reviewing the top 5% (bookings) | 5% | **87%** |
| Fraud caught when reviewing the top 5% (redemptions) | 5% | **97%** |
| Incidents caught when flagging the top 10% of flights | 10% | **20%** |
| Delays caught when flagging the top 10% of flights | 10% | **13%** |
| Revenue forecast error (WAPE) | 75% | **63%** |
| Ticket forecast error (WAPE) | about 11% | 12% (no gain over the baseline) |

**Illustrative net benefit at the best review share (5%), Base scenario:** about **$669,000** for booking fraud and **$25,000** for redemption fraud. These depend on assumed costs and are **not savings forecasts**.

**Placeholder assumptions (edit these in the script):** $450 lost per missed booking fraud, $250 per missed redemption fraud, $6 per review, $600 value per retained customer, 20% save rate and $8 per retention offer. Scenarios: Low (0.5x, 10% save rate), Base (1x, 20%), High (1.5x, 30%).

**Power BI pages:** read `bi_business_impact`, `bi_impact_scenarios` and `bi_decision_summary` from SQL Server.

### Charts

<img width="1950" height="780" alt="business_impact_chart" src="https://github.com/user-attachments/assets/f9009318-5bc5-4c32-9725-dabd815f0fd4" />
</p>

<img width="3075" height="1763" alt="powerbi_4_fraud_detection" src="https://github.com/user-attachments/assets/bfe25ea2-b99a-44b4-9fe2-9c9eb6218359" />
</p>

<img width="3075" height="1763" alt="powerbi_8_impact_and_conclusion" src="https://github.com/user-attachments/assets/17f6fe4a-3624-4bff-9c82-b2c119e1f55e" />
</p>

---

## 25. Conclusion (Power BI)

Script: `python/22_conclusion.py`. The closing statement is written from the saved results and stored as `bi_conclusion` and `bi_project_scorecard` in SQL Server.

Five models, one pipeline, one app. The data was audited, cleaned and engineered in SQL Server, modelled in Python with no test-data leakage, written back to SQL Server results tables, reported in Power BI and deployed in Streamlit.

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

**Next steps:** replace the placeholder costs with real figures and re-run the impact and conclusion steps; pilot each Go and Pilot decision against a holdout group; deploy with drift monitoring and scheduled retraining.

### Charts

<img width="1820" height="546" alt="project_scorecard" src="https://github.com/user-attachments/assets/7ca6a8cb-6bd3-4b72-84eb-144ba1ea5a25" />
</p>

### Power BI dashboard

Python writes every result back to SQL Server as a `bi_*` table, and Power BI reads those tables in Import mode. The dashboard has eight pages.

<img width="3075" height="1763" alt="powerbi_1_executive_overview" src="https://github.com/user-attachments/assets/35d1a6fd-a784-4980-9f83-4d068d29e260" />
</p>

<img width="3075" height="1763" alt="powerbi_2_demand_forecast" src="https://github.com/user-attachments/assets/f5ea6c03-33e3-4600-ac60-afeaff42ca95" />
</p>

<img width="3075" height="1763" alt="powerbi_3_safety_and_margin" src="https://github.com/user-attachments/assets/1dd998bd-690a-4488-a496-8418b6634a31" />
</p>

<img width="3075" height="1763" alt="powerbi_4_fraud_detection" src="https://github.com/user-attachments/assets/c99fdbf9-890d-402d-b845-9ed02d269c8d" />
</p>

<img width="3075" height="1763" alt="powerbi_5_churn_and_satisfaction" src="https://github.com/user-attachments/assets/a2b723bf-c93b-4bc3-8528-9c9132917d8d" />
</p>

<img width="3075" height="1763" alt="powerbi_6_route_expansion" src="https://github.com/user-attachments/assets/eae5a667-65d9-4d70-91dc-72fb68988120" />
</p>

<img width="3075" height="1763" alt="powerbi_7_findings_and_recommendations" src="https://github.com/user-attachments/assets/76d95ace-b620-4576-8035-cbc8d94bf340" />
</p>

<img width="3075" height="1763" alt="powerbi_8_impact_and_conclusion" src="https://github.com/user-attachments/assets/92de7379-36bd-4ea3-ab3a-55453756eccc" />
</p>

---

**Author:** Adewale Oshinukan | Data Scientist | [GitHub](https://github.com/waleoshin75-sketch) | [Live App](https://aurelia-global-airways-business-operations-predictive-support.streamlit.app/)
