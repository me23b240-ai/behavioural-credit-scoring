# Model Card: Behavioral Credit Risk Model

## Model Overview
- Type: Gradient boosting classifier (LightGBM), with Platt scaling calibration layer
- Task: Probability of default (PD) prediction, binary classification
- Target: default payment next month
- Training data: UCI Default of Credit Card Clients dataset, Taiwan, 30,000 customers, 6 months
  of behavioral history (April-September 2005)

## Intended Use
Estimate PD from transaction-level behavioral history (repayment status, bill amounts, payment
amounts over time) rather than static demographics, to support risk segmentation and decisioning
of the kind used in credit review, collections prioritization, or limit management.

## Data
- Source: UCI Machine Learning Repository, "Default of Credit Card Clients," originally
  Yeh and Lien (2009)
- 30,000 rows, no missing values, no duplicate IDs (confirmed directly, not assumed)
- Target base rate: 22.12% (confirmed directly)
- Known dataset limitation: PAY_ columns (repayment status) contain undocumented values 0 and -2
  making up 60%+ of records. Interpretation used ("-2 = no consumption, -1 = paid in full,
  0 = revolving credit used") is sourced from the dataset creator's own clarification via a
  public discussion thread, NOT from official UCI documentation. This is external secondary-source
  interpretation, explicitly flagged as such, not verified ground truth.
- EDUCATION and MARRIAGE also contain small undocumented categories (1.15% and 0.18% of records
  respectively), collapsed into existing "other/unknown" categories.
- Structural limitation: this dataset provides a single fixed 6-month window per customer, not a
  genuine multi-year rolling panel. "Temporal validation" in this project means strict
  chronological feature construction (no leakage from later months into earlier features) plus
  a rigorous held-out test set, NOT true out-of-time validation across calendar periods. A
  production deployment would require genuine multi-period data to validate stability over
  real time, which this dataset cannot provide.

## Feature Engineering (behavioral, not static)
Derived from 6-month payment/bill history: months_delayed_count, max_delay_severity,
longest_delay_streak, delinquency_worsening (trend indicator), delay_count_first_half/second_half,
bill_amt_avg/std/trend_slope, avg_utilization, pay_amt_avg/std/trend_slope,
pay_to_bill_ratio_avg (with explicit missingness handling, since 1,406 customers had no
computable ratio, and that missingness itself was found to be informative: 31.2% default rate
vs 21.7% for customers with a valid ratio).

## Validation Methodology
Three-way split: 60% train / 20% validation / 20% test, stratified by target, test set touched
exactly once for final evaluation.

## Performance
- Baseline (logistic regression, random split): AUC 0.7488, Brier 0.1433
- Advanced model (LightGBM): validation AUC 0.7717, test AUC 0.7807
- Validation-to-test AUC gap: 0.0089 (small, supports genuine generalization, not overfitting
  to the validation set during model selection)

## Calibration
- Raw model was already reasonably well-calibrated (bin-wise gaps mostly 0.01-0.03), with
  underconfidence in the highest-risk decile (predicted 0.600 vs actual 0.663)
- Platt scaling: Brier 0.13637 vs raw 0.13640 (marginal improvement)
- Isotonic regression: Brier 0.13674 (slightly worse, likely overfit to the 6,000-row
  validation set)
- Final choice: Platt scaling, adopted as standard governance practice even though the
  measured improvement was small; the honest finding is that the raw model needed only minor
  correction, not that calibration transformed a poorly-calibrated model.

## Explainability
SHAP analysis (test set) confirms gain-based importance ranking from the model itself.
Top features: max_delay_severity, delay_count_second_half, months_delayed_count.
Total behavioral SHAP contribution outweighs total demographic SHAP contribution by 29.18x.
This finding is corroborated independently by three separate methods: logistic regression
coefficients (Step 5), LightGBM gain-based importance (Step 6), and SHAP (Step 8).

## Risk Segmentation
Fixed bands (Low <10%, Moderate 10-25%, Elevated 25-50%, High 50%+):
- Flagging the High-risk band alone (12% of portfolio) captures 35.0% of actual defaulters
- Flagging Elevated + High combined (25% of portfolio) captures 58.1% of actual defaulters
- Predicted vs actual default rate tracked closely across bands (e.g. Moderate: 14.2% predicted
  vs 14.2% actual), except the Low-risk band showed a larger gap (9.4% predicted vs 5.5% actual),
  plausibly sampling noise given the smaller band size (911 customers), flagged for monitoring
  rather than treated as resolved.

## Stability
- AUC stable across credit-limit segments (0.745-0.784 range)
- Population Stability Index (train vs test): 0.0020, well under the 0.10 no-shift threshold
- Caveat: since train/test came from a single random split of one static dataset, low PSI here
  confirms split validity and population homogeneity, not stability against genuine future
  economic or behavioral drift, which this dataset structurally cannot test.

## Fairness
- Available demographic fields: SEX, AGE, EDUCATION, MARRIAGE (no race, ethnicity, or income
  field exists in this dataset, a real, disclosed limitation, not an oversight)
- AUC stable across SEX (0.769 male, 0.788 female) and AGE bands (0.757-0.787), similar spread
  to the credit-limit stability check
- Flag rates (PD >= 0.25 threshold) track underlying true default-rate differences across
  groups rather than amplifying them (e.g. SEX: 2.6pp flag-rate gap vs 3.3pp actual-outcome gap)
- 51+ age band has a small sample (n=484), so its individual metrics carry more uncertainty
  than other bands
- This is a descriptive fairness check on the fields available, not a formal disparate-impact
  or legal fair-lending audit, which this dataset cannot support

## Known Limitations (full list)
1. PAY_ column semantics rely on external, unofficial interpretation
2. No true multi-period time axis, temporal validation is proxied via strict feature-construction
   discipline and a rigorous held-out split, not calendar-time out-of-time validation
3. No race/ethnicity/income fields, fairness analysis is limited to sex and age
4. Low-risk segment calibration showed a larger gap than other bands, worth monitoring with a
   larger sample
5. Dataset is from Taiwan, 2005, behavioral patterns and economic context may not generalize to
   other markets or time periods without revalidation
