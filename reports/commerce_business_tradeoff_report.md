# E-Commerce Fulfillment Delay Risk & Decision Tradeoff Report

## 1. Executive Summary & Methodological Guardrails

- **Dataset Source**: `olist_csv` (strictly evaluated on uncensored holdout/test cohort: **18,603** delivered orders, **672** late orders, base late rate **3.61%**).
- **Frozen Model**: `v1.0.0-xgboost-olist_full_2026` (`xgboost`), Test ROC-AUC = **0.7696**, Test PR-AUC = **0.1040**, Test Brier = **0.0346**.
- **Top-5% Targeting Lift**: XGBoost `t0` achieves **13.23%** observed late rate (**3.66x** lift vs base rate, capturing **18.30%** of all late orders), compared with **3.01%** (**0.83x**) for the leakage-free business rule and **3.61%** for random targeting.
- **Top-10% Targeting Lift**: XGBoost `t0` captures **33.78%** of all late orders at **12.20%** precision (**3.38x** lift).
- **Offline Cost-Sensitivity Reality Check**: Across all **108** simulated `(capacity_cap × intervention_cost × save_value × mitigation_rate)` scenarios for XGBoost `t0`, **101 / 108** produce **negative simulated net value** (`negative_net_value_failure`), while **7 / 108** are positive. High-cost broad subsidies (e.g., R$15–R$30/order at 20%–30% volume) destroy value because marginal precision falls below the breakeven late rate.

> **Strict Non-Causal & Security Disclaimers**:
> 1. **SHAP is NOT causal**: Per-order SHAP values explain raw model log-odds margins (`sum(SHAP) + base_value == raw_score`), not causal intervention effects.
> 2. **Subsidy / intervention net values are offline scenario simulations, NOT observed causal lift**: True mitigation rates require randomized controlled trials (A/B holdout) or quasi-experimental operational validation.
> 3. **12 SQL AST rules are NOT production Text-to-SQL security certification**: They enforce strict syntax/schema/canonical-query containment, but do not replace DB timeouts, RBAC/RLS, ETL validation, or LLM grounding checks.

## 2. Order-Level Fulfillment Intervention Strategy Comparison (Uncensored Holdout/Test Set)

Strategies compared strictly on the uncensored holdout/test orders using `t0` purchase-time information only:
- **Baseline A**: Deterministic seeded random targeting (`seed=2026`).
- **Strategy B**: Leakage-free `t0` business rule ranking by training-period `customer_state` late rate (desc), then `promised_days` (desc).
- **Strategy C**: Frozen XGBoost `t0` calibrated delay-risk Top-K ranking.

| capacity_cap_pct | strategy_label | selected_n | late_orders_captured | observed_late_rate | 95% Wilson CI | lift_vs_base_rate | late_capture_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5% | Baseline A: Random Targeting | 930 | 32 | 3.44% | [2.45%, 4.82%] | 0.95x | 4.76% |
| 5% | Strategy B: Business Rule (Train State Late Rate + Promised Days) | 930 | 28 | 3.01% | [2.09%, 4.32%] | 0.83x | 4.17% |
| 5% | Strategy C: XGBoost t0 Delay-Risk Top-K | 930 | 123 | 13.23% | [11.20%, 15.56%] | 3.66x | 18.30% |
| 10% | Baseline A: Random Targeting | 1860 | 60 | 3.23% | [2.51%, 4.13%] | 0.89x | 8.93% |
| 10% | Strategy B: Business Rule (Train State Late Rate + Promised Days) | 1860 | 44 | 2.37% | [1.77%, 3.16%] | 0.65x | 6.55% |
| 10% | Strategy C: XGBoost t0 Delay-Risk Top-K | 1860 | 227 | 12.20% | [10.79%, 13.77%] | 3.38x | 33.78% |
| 20% | Baseline A: Random Targeting | 3720 | 139 | 3.74% | [3.17%, 4.40%] | 1.03x | 20.68% |
| 20% | Strategy B: Business Rule (Train State Late Rate + Promised Days) | 3720 | 145 | 3.90% | [3.32%, 4.57%] | 1.08x | 21.58% |
| 20% | Strategy C: XGBoost t0 Delay-Risk Top-K | 3720 | 395 | 10.62% | [9.67%, 11.65%] | 2.94x | 58.78% |
| 30% | Baseline A: Random Targeting | 5580 | 213 | 3.82% | [3.35%, 4.35%] | 1.06x | 31.70% |
| 30% | Strategy B: Business Rule (Train State Late Rate + Promised Days) | 5580 | 179 | 3.21% | [2.78%, 3.70%] | 0.89x | 26.64% |
| 30% | Strategy C: XGBoost t0 Delay-Risk Top-K | 5580 | 467 | 8.37% | [7.67%, 9.12%] | 2.32x | 69.49% |

## 3. Offline Subsidy / Intervention Cost Sensitivity & Failure Regimes

Full grid (`4 capacity caps × 3 strategies × 3 costs [R$5, R$15, R$30] × 3 assumed dissatisfaction save values [R$40, R$80, R$150] × 3 assumed mitigation rates [15%, 30%, 50%]`) is exported to `artifacts/order_strategy_sensitivity.csv`.

**Breakeven Condition** (offline scenario simulation): `observed_late_rate > intervention_cost_brl / (assumed_dissatisfaction_save_value_brl * assumed_mitigation_rate)`.

Selected XGBoost `t0` scenarios (highlighting positive vs `negative_net_value_failure` regimes):

| capacity_cap_pct | intervention_cost_brl | assumed_dissatisfaction_save_value_brl | assumed_mitigation_rate | observed_late_rate | breakeven_late_rate | simulated_net_value_brl | regime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5% | 5.0 | 80.0 | 15% | 13.23% | 41.67% | R$ -3,174.00 | negative_net_value_failure |
| 5% | 5.0 | 80.0 | 30% | 13.23% | 20.83% | R$ -1,698.00 | negative_net_value_failure |
| 5% | 5.0 | 80.0 | 50% | 13.23% | 12.50% | R$ 270.00 | positive_net_value |
| 5% | 5.0 | 150.0 | 15% | 13.23% | 22.22% | R$ -1,882.50 | negative_net_value_failure |
| 5% | 5.0 | 150.0 | 30% | 13.23% | 11.11% | R$ 885.00 | positive_net_value |
| 5% | 5.0 | 150.0 | 50% | 13.23% | 6.67% | R$ 4,575.00 | positive_net_value |
| 5% | 15.0 | 80.0 | 15% | 13.23% | 125.00% | R$ -12,474.00 | negative_net_value_failure |
| 5% | 15.0 | 80.0 | 30% | 13.23% | 62.50% | R$ -10,998.00 | negative_net_value_failure |
| 5% | 15.0 | 80.0 | 50% | 13.23% | 37.50% | R$ -9,030.00 | negative_net_value_failure |
| 5% | 15.0 | 150.0 | 15% | 13.23% | 66.67% | R$ -11,182.50 | negative_net_value_failure |
| 5% | 15.0 | 150.0 | 30% | 13.23% | 33.33% | R$ -8,415.00 | negative_net_value_failure |
| 5% | 15.0 | 150.0 | 50% | 13.23% | 20.00% | R$ -4,725.00 | negative_net_value_failure |
| 5% | 30.0 | 80.0 | 15% | 13.23% | 250.00% | R$ -26,424.00 | negative_net_value_failure |
| 5% | 30.0 | 80.0 | 30% | 13.23% | 125.00% | R$ -24,948.00 | negative_net_value_failure |
| 5% | 30.0 | 80.0 | 50% | 13.23% | 75.00% | R$ -22,980.00 | negative_net_value_failure |
| 5% | 30.0 | 150.0 | 15% | 13.23% | 133.33% | R$ -25,132.50 | negative_net_value_failure |
| 5% | 30.0 | 150.0 | 30% | 13.23% | 66.67% | R$ -22,365.00 | negative_net_value_failure |
| 5% | 30.0 | 150.0 | 50% | 13.23% | 40.00% | R$ -18,675.00 | negative_net_value_failure |
| 10% | 5.0 | 80.0 | 15% | 12.20% | 41.67% | R$ -6,576.00 | negative_net_value_failure |
| 10% | 5.0 | 80.0 | 30% | 12.20% | 20.83% | R$ -3,852.00 | negative_net_value_failure |
| 10% | 5.0 | 80.0 | 50% | 12.20% | 12.50% | R$ -220.00 | negative_net_value_failure |
| 10% | 5.0 | 150.0 | 15% | 12.20% | 22.22% | R$ -4,192.50 | negative_net_value_failure |
| 10% | 5.0 | 150.0 | 30% | 12.20% | 11.11% | R$ 915.00 | positive_net_value |
| 10% | 5.0 | 150.0 | 50% | 12.20% | 6.67% | R$ 7,725.00 | positive_net_value |
| 10% | 15.0 | 80.0 | 15% | 12.20% | 125.00% | R$ -25,176.00 | negative_net_value_failure |
| 10% | 15.0 | 80.0 | 30% | 12.20% | 62.50% | R$ -22,452.00 | negative_net_value_failure |
| 10% | 15.0 | 80.0 | 50% | 12.20% | 37.50% | R$ -18,820.00 | negative_net_value_failure |
| 10% | 15.0 | 150.0 | 15% | 12.20% | 66.67% | R$ -22,792.50 | negative_net_value_failure |
| 10% | 15.0 | 150.0 | 30% | 12.20% | 33.33% | R$ -17,685.00 | negative_net_value_failure |
| 10% | 15.0 | 150.0 | 50% | 12.20% | 20.00% | R$ -10,875.00 | negative_net_value_failure |
| 10% | 30.0 | 80.0 | 15% | 12.20% | 250.00% | R$ -53,076.00 | negative_net_value_failure |
| 10% | 30.0 | 80.0 | 30% | 12.20% | 125.00% | R$ -50,352.00 | negative_net_value_failure |
| 10% | 30.0 | 80.0 | 50% | 12.20% | 75.00% | R$ -46,720.00 | negative_net_value_failure |
| 10% | 30.0 | 150.0 | 15% | 12.20% | 133.33% | R$ -50,692.50 | negative_net_value_failure |
| 10% | 30.0 | 150.0 | 30% | 12.20% | 66.67% | R$ -45,585.00 | negative_net_value_failure |
| 10% | 30.0 | 150.0 | 50% | 12.20% | 40.00% | R$ -38,775.00 | negative_net_value_failure |
| 20% | 5.0 | 80.0 | 15% | 10.62% | 41.67% | R$ -13,860.00 | negative_net_value_failure |
| 20% | 5.0 | 80.0 | 30% | 10.62% | 20.83% | R$ -9,120.00 | negative_net_value_failure |
| 20% | 5.0 | 80.0 | 50% | 10.62% | 12.50% | R$ -2,800.00 | negative_net_value_failure |
| 20% | 5.0 | 150.0 | 15% | 10.62% | 22.22% | R$ -9,712.50 | negative_net_value_failure |
| 20% | 5.0 | 150.0 | 30% | 10.62% | 11.11% | R$ -825.00 | negative_net_value_failure |
| 20% | 5.0 | 150.0 | 50% | 10.62% | 6.67% | R$ 11,025.00 | positive_net_value |
| 20% | 15.0 | 80.0 | 15% | 10.62% | 125.00% | R$ -51,060.00 | negative_net_value_failure |
| 20% | 15.0 | 80.0 | 30% | 10.62% | 62.50% | R$ -46,320.00 | negative_net_value_failure |
| 20% | 15.0 | 80.0 | 50% | 10.62% | 37.50% | R$ -40,000.00 | negative_net_value_failure |
| 20% | 15.0 | 150.0 | 15% | 10.62% | 66.67% | R$ -46,912.50 | negative_net_value_failure |
| 20% | 15.0 | 150.0 | 30% | 10.62% | 33.33% | R$ -38,025.00 | negative_net_value_failure |
| 20% | 15.0 | 150.0 | 50% | 10.62% | 20.00% | R$ -26,175.00 | negative_net_value_failure |
| 20% | 30.0 | 80.0 | 15% | 10.62% | 250.00% | R$ -106,860.00 | negative_net_value_failure |
| 20% | 30.0 | 80.0 | 30% | 10.62% | 125.00% | R$ -102,120.00 | negative_net_value_failure |
| 20% | 30.0 | 80.0 | 50% | 10.62% | 75.00% | R$ -95,800.00 | negative_net_value_failure |
| 20% | 30.0 | 150.0 | 15% | 10.62% | 133.33% | R$ -102,712.50 | negative_net_value_failure |
| 20% | 30.0 | 150.0 | 30% | 10.62% | 66.67% | R$ -93,825.00 | negative_net_value_failure |
| 20% | 30.0 | 150.0 | 50% | 10.62% | 40.00% | R$ -81,975.00 | negative_net_value_failure |
| 30% | 5.0 | 80.0 | 15% | 8.37% | 41.67% | R$ -22,296.00 | negative_net_value_failure |
| 30% | 5.0 | 80.0 | 30% | 8.37% | 20.83% | R$ -16,692.00 | negative_net_value_failure |
| 30% | 5.0 | 80.0 | 50% | 8.37% | 12.50% | R$ -9,220.00 | negative_net_value_failure |
| 30% | 5.0 | 150.0 | 15% | 8.37% | 22.22% | R$ -17,392.50 | negative_net_value_failure |
| 30% | 5.0 | 150.0 | 30% | 8.37% | 11.11% | R$ -6,885.00 | negative_net_value_failure |
| 30% | 5.0 | 150.0 | 50% | 8.37% | 6.67% | R$ 7,125.00 | positive_net_value |
| 30% | 15.0 | 80.0 | 15% | 8.37% | 125.00% | R$ -78,096.00 | negative_net_value_failure |
| 30% | 15.0 | 80.0 | 30% | 8.37% | 62.50% | R$ -72,492.00 | negative_net_value_failure |
| 30% | 15.0 | 80.0 | 50% | 8.37% | 37.50% | R$ -65,020.00 | negative_net_value_failure |
| 30% | 15.0 | 150.0 | 15% | 8.37% | 66.67% | R$ -73,192.50 | negative_net_value_failure |
| 30% | 15.0 | 150.0 | 30% | 8.37% | 33.33% | R$ -62,685.00 | negative_net_value_failure |
| 30% | 15.0 | 150.0 | 50% | 8.37% | 20.00% | R$ -48,675.00 | negative_net_value_failure |
| 30% | 30.0 | 80.0 | 15% | 8.37% | 250.00% | R$ -161,796.00 | negative_net_value_failure |
| 30% | 30.0 | 80.0 | 30% | 8.37% | 125.00% | R$ -156,192.00 | negative_net_value_failure |
| 30% | 30.0 | 80.0 | 50% | 8.37% | 75.00% | R$ -148,720.00 | negative_net_value_failure |
| 30% | 30.0 | 150.0 | 15% | 8.37% | 133.33% | R$ -156,892.50 | negative_net_value_failure |
| 30% | 30.0 | 150.0 | 30% | 8.37% | 66.67% | R$ -146,385.00 | negative_net_value_failure |
| 30% | 30.0 | 150.0 | 50% | 8.37% | 40.00% | R$ -132,375.00 | negative_net_value_failure |

**Operational Takeaway**: Because base late-delivery prevalence in the holdout window is low (~3.6%), expensive per-order cash subsidies (R$15–R$30) or broad 20%–30% targeting routinely yield negative simulated net value. Only low-cost operational interventions (e.g., R$5 proactive carrier audit / ETA alert) focused on the top 5%–10% risk queue clear breakeven under realistic mitigation assumptions — and must be verified via an online holdout experiment before scaling.

## 4. Right-Censoring Window Selection Impact

In fulfillment delay modeling, deliveries that are late take longer to observe. Excluding unmatured deliveries at a temporal cutoff (`observed_at < cutoff`) avoids future leakage, whereas **naively including unmatured/in-transit orders as on-time (`label=0`)** severely understates the delay rate.

### 4.1 Split-Boundary Right-Censoring Audit

| split | label_cutoff | total_orders | strict_eligible_orders | right_censored_orders | right_censored_rate | strict_late_rate | naive_late_rate | hindsight_late_rate | right_censored_hindsight_late_rate | naive_vs_hindsight_bias_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2018-03-01 | 59427 | 53644 | 3673 | 6.18% | 5.05% | 4.59% | 6.60% | 29.27% | -2.01 pp |
| calib | 2018-04-01 | 7211 | 3504 | 3499 | 48.52% | 4.77% | 2.32% | 18.96% | 33.18% | -16.64 pp |
| val | 2018-06-01 | 13812 | 11121 | 2426 | 17.56% | 2.40% | 1.94% | 5.53% | 19.87% | -3.59 pp |
| test | 2018-10-17 | 18991 | 18603 | 0 | 0.00% | 3.61% | 3.57% | 3.61% | 0.00% | -0.04 pp |

### 4.2 Timeline-Tail Maturity Curve (Last Major Active Purchase Month)

| cohort_month | followup_days_after_month_end | snapshot_cutoff | strict_matured_orders | unmatured_right_censored_orders | strict_late_rate | naive_late_rate | hindsight_late_rate | strict_vs_hindsight_bias_pp | naive_vs_hindsight_bias_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018-08 | 0 | 2018-09-01 | 6315 | 36 | 5.65% | 5.55% | 6.19% | -0.53 pp | -0.63 pp |
| 2018-08 | 7 | 2018-09-08 | 6341 | 10 | 6.04% | 5.96% | 6.19% | -0.15 pp | -0.23 pp |
| 2018-08 | 15 | 2018-09-16 | 6348 | 3 | 6.14% | 6.07% | 6.19% | -0.04 pp | -0.12 pp |
| 2018-08 | 30 | 2018-10-01 | 6351 | 0 | 6.19% | 6.11% | 6.19% | +0.00 pp | -0.07 pp |
| 2018-08 | 45 | 2018-10-16 | 6351 | 0 | 6.19% | 6.11% | 6.19% | +0.00 pp | -0.07 pp |

**Key Finding**: Right-censored orders (delivered after the split cutoff) exhibit substantially higher hindsight late rates than orders that matured before the cutoff. Ignoring maturity windows causes both naive underestimation (treating in-transit orders as on-time) and early-cutoff survivorship bias (observing fast on-time deliveries first). Enforcing a pre-registered follow-up window (e.g., 30 days post-cohort) is mandatory before computing KPI trends or training labels.

## 5. Regional & Segment Fulfillment Funnel (Observational Review-Score Drop)

`avg_freight_ratio = freight_brl / (goods_brl + freight_brl)`. `review_score_drop = avg_review_score_late - avg_review_score_ontime` (observational association on delivered orders, not a causal estimate).

### 5.1 Top States by Order Volume

| customer_state | order_count | delivered_evaluable_orders | late_orders | late_rate | avg_goods_brl | avg_freight_brl | avg_freight_ratio | avg_review_score_ontime | avg_review_score_late | review_score_drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SP | 41746 | 40494 | 1820 | 4.49% | 124.63 | 17.22 | 18.2% | 4.325 | 2.548 | -1.777 |
| RJ | 12852 | 12350 | 1495 | 12.11% | 141.93 | 23.78 | 21.3% | 4.243 | 1.915 | -2.328 |
| MG | 11635 | 11354 | 519 | 4.57% | 136.25 | 23.28 | 21.5% | 4.278 | 2.364 | -1.914 |
| RS | 5466 | 5344 | 325 | 6.08% | 137.27 | 24.79 | 22.5% | 4.313 | 2.206 | -2.107 |
| PR | 5045 | 4923 | 199 | 4.04% | 135.4 | 23.36 | 22.2% | 4.304 | 2.675 | -1.629 |
| SC | 3637 | 3546 | 291 | 8.21% | 143.13 | 24.65 | 22.1% | 4.29 | 2.352 | -1.938 |
| BA | 3380 | 3256 | 396 | 12.16% | 151.29 | 29.63 | 24.4% | 4.143 | 2.355 | -1.787 |
| DF | 2140 | 2080 | 118 | 5.67% | 141.4 | 23.66 | 22.1% | 4.264 | 1.975 | -2.29 |
| ES | 2033 | 1995 | 214 | 10.73% | 135.29 | 24.48 | 22.8% | 4.262 | 2.512 | -1.75 |
| GO | 2020 | 1957 | 128 | 6.54% | 145.84 | 26.29 | 22.6% | 4.233 | 2.214 | -2.019 |
| PE | 1652 | 1593 | 153 | 9.60% | 159.07 | 35.99 | 26.4% | 4.297 | 2.034 | -2.263 |
| CE | 1336 | 1279 | 176 | 13.76% | 170.1 | 36.19 | 26.2% | 4.243 | 2.04 | -2.203 |

### 5.2 Top Product Categories by Order Volume

| primary_category | order_count | delivered_evaluable_orders | late_orders | late_rate | avg_goods_brl | avg_freight_brl | avg_freight_ratio | avg_review_score_ontime | avg_review_score_late | review_score_drop |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bed_bath_table | 9348 | 9204 | 687 | 7.46% | 111.56 | 22.04 | 19.9% | 4.147 | 2.232 | -1.915 |
| health_beauty | 8802 | 8614 | 649 | 7.53% | 143.1 | 20.76 | 19.4% | 4.384 | 2.344 | -2.039 |
| sports_leisure | 7682 | 7491 | 494 | 6.59% | 128.56 | 21.91 | 19.9% | 4.379 | 2.167 | -2.213 |
| computers_accessories | 6671 | 6512 | 417 | 6.40% | 136.89 | 22.15 | 20.5% | 4.204 | 2.278 | -1.926 |
| furniture_decor | 6331 | 6190 | 448 | 7.24% | 114.92 | 27.15 | 22.4% | 4.212 | 2.335 | -1.877 |
| housewares | 5821 | 5680 | 308 | 5.42% | 108.53 | 25.07 | 24.3% | 4.316 | 2.26 | -2.056 |
| watches_gifts | 5606 | 5475 | 406 | 7.42% | 215.08 | 17.98 | 12.8% | 4.273 | 2.205 | -2.068 |
| telephony | 4179 | 4073 | 291 | 7.14% | 77.37 | 17.0 | 30.1% | 4.183 | 2.432 | -1.751 |
| auto | 3879 | 3791 | 278 | 7.33% | 152.86 | 23.87 | 21.3% | 4.297 | 2.311 | -1.985 |
| toys | 3871 | 3788 | 243 | 6.42% | 125.27 | 20.12 | 18.7% | 4.379 | 2.136 | -2.243 |
| cool_stuff | 3601 | 3528 | 209 | 5.92% | 176.36 | 23.37 | 15.8% | 4.353 | 2.255 | -2.098 |
| garden_tools | 3476 | 3407 | 225 | 6.60% | 139.28 | 28.29 | 22.7% | 4.326 | 2.326 | -2.0 |

## 6. SQL AST Guardrail Boundary Matrix (12 Rules: Covered vs Out-of-Scope)

| threat_category | ast_guard_status | guard_mechanism | residual_gap_and_production_requirement |
| --- | --- | --- | --- |
| Multi-statement injection, comments, DDL/DML, non-SELECT | COVERED (Rules 1-2) | Rejects ';', '--', '/* */', >4096 chars, parse errors, and non-SELECT/non-allowlisted AST nodes. | Static syntax guard only; still requires least-privilege read-only DB role. |
| Unauthorized schema/table/column access, wildcards, aliases | COVERED (Rules 3-4, 6-8) | Restricts FROM to published semantic views (sem.v_monthly_state, sem.v_monthly_category); blocks '*', table aliases, quoted identifiers, and raw/dw/ml/pg_catalog schemas. | Assumes view definitions themselves do not expose sensitive or mis-aggregated columns. |
| Joins, CTEs, subqueries, set ops, window functions, OR predicates, unbounded LIMIT | COVERED (Rules 5, 9-12) | Blocks joins/CTEs/subqueries/OR filters; enforces parameterized month bounds, exact GROUP BY/ORDER BY match, LIMIT <= 200, and canonical AST equivalence. | Does not guarantee semantic intent accuracy if user question is mapped to the wrong valid filter or month. |
| Query timeout, resource exhaustion, and concurrent DoS | NOT COVERED BY AST RULES | AST inspection cannot bound execution latency, lock contention, or concurrent query volume. | Requires PostgreSQL statement_timeout, connection-pool limits, rate limiting, and query cost monitoring. |
| Upstream ETL, ingestion, or warehouse data quality errors | NOT COVERED BY AST RULES | AST guard validates SQL structure only; it cannot detect corrupted source files, stale batches, or broken upstream transforms. | Requires atomic batch reconciliation (05_checks.sql), freshness SLAs, and data-contract monitoring. |
| RBAC, authentication, tenant isolation, and Row-Level Security (RLS) | NOT COVERED BY AST RULES | AST guard is identity-agnostic and does not enforce user/tenant permissions or row-level predicates. | Requires API authn/authz middleware, per-tenant DB roles, and PostgreSQL RLS policies. |
| Underlying view logic bugs (e.g., cross-join fanout inside view DDL) | NOT COVERED BY AST RULES | Queries target pre-built semantic views; any grain/join bug inside view DDL passes AST checks. | Requires SQL migration code review, grain/reconciliation unit tests, and cross-view sum checks. |
| Post-SQL narrative hallucination or causal over-claiming by LLM | NOT COVERED BY AST RULES | AST guard only seals the SQL query, not downstream natural-language interpretation. | Requires grounded answer verification against SQL result payloads and explicit non-causal guardrails. |

## 7. Fulfillment Ops Worklist Sample & Feedback Loop

- **Exported File**: `artifacts/fulfillment_ops_worklist_sample.csv` (**70** anonymized holdout test orders across `P1_Critical_Top5pct`, `P2_High_Top10pct`, and `P3_Elevated_Top20pct`).
- **Closed-Loop Feedback Schema**: Includes blank operational logging columns (`intervention_sent_flag`, `delivered_late_flag`, `review_score_actual`, `ops_notes`) so fulfillment teams can record actual outreach and outcomes to support future randomized evaluation.
- **Companion Sensitivity Artifact**: `artifacts/order_strategy_sensitivity.csv`.
