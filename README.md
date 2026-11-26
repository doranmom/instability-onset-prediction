# Machine Learning Prediction of New-Onset Pharmaceutical Supply-Demand Instability From National Monitoring Data

Analysis code for the development and internal validation study of the same title. Every table and figure of the
paper and its Multimedia Appendix 1 is produced by the scripts below.

## Data

The monthly supply, use, and distribution-flow series come from the national pharmaceutical supply-demand monitoring
system of the Health Insurance Review and Assessment Service (HIRA). They cannot be redistributed; researchers can apply
for access through HIRA's data-request procedures. Place the analytic file at `data/monitoring_panel.csv`, or set the
environment variable `ONSET_DATA` to its path.

One CSV file, one row per product and calendar month (a balanced monthly panel), with these columns:

| Column | Type | Content |
|---|---|---|
| `prod_cd` | integer or string | Product code |
| `time` | integer, `YYYYMM` | Calendar month, e.g. `201807` |
| `supply` | numeric | Monthly supply volume reported to the monitoring system (negative corrections allowed; floored at 0 for SR) |
| `use` | numeric | Monthly use (dispensed/claimed volume) |
| `flow` | numeric | Monthly distribution-flow volume (recorded separately from supply) |

The study panel covers 2018-07 to 2023-03. The supply-demand instability ratio is SR = max(0, (use − supply) / use),
set to 0 when use = 0; a month is unstable if SR ≥ 0.20.

## Requirements

Python ≥ 3.10 with numpy, pandas, scipy, scikit-learn, xgboost, lightgbm, catboost, shap, and matplotlib.
The revised analyses were run with Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1,
xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, and shap 0.54.1; the original-design analyses with Python 3.13.5,
scikit-learn 1.6.1, pandas 2.3.3, numpy 2.0.2, scipy 1.17.1, xgboost 3.1.3, lightgbm 4.6.0, catboost 1.2.8, and
shap 0.48.0. The random seed is 42 throughout.

## Running

From the repository root:

```
python -m onset.run_all                    # all steps in order; outputs in results/
python -m onset.run_all nested evaluate    # selected steps
SMOKE=1 OUTSUB=smoke python -m onset.run_all   # quick functional test with reduced grids (do not report)
```

Steps run in this order: `descriptive`, `mechanism`, `validity`, `nested`, `baselines`, `algorithms`, `evaluate`,
`curve`, `shap`, `ablation`, `additional`, `original`. Steps after `nested` read the out-of-fold predictions it saves.
The nested and algorithm-comparison steps take several hours on a desktop computer.

## Scripts and outputs

| Module (`onset/`) | Content | Paper |
|---|---|---|
| `config.py`, `data_prep.py`, `features.py` | Paths and settings; cohort, outcome, onset and mechanism labels; 35 lagged features | Methods |
| `descriptive.py` | Cohort, episodes and Kaplan-Meier durations, product taxonomy, persistence trap, era onset rates | Table 1, Figures 1–2 |
| `mechanism.py` | Recorded-volume pattern at onset and its sensitivity to the labeling rule | Table 3, Table S4 |
| `construct_validity.py` | Flow/use convergence, Cohen κ, comparison with reported causes | Figure S1 |
| `nested_eval.py` | Nested internal validation (month-aligned temporal and product-grouped schemes; original and alternative designs) | Table 4, Tables S1–S3, S7 |
| `baselines.py` | Training-free trend and exponential-smoothing baselines | Table 4 |
| `compare_algorithms.py` | Comparison of 10 algorithms (product-grouped) | Table 2 |
| `evaluate.py`, `fastm.py` | Product-cluster bootstrap CIs, paired comparisons, monthly lists, calibration, era and recurrence subsets | Tables 2, 4, S1–S3, S8, S9, Figure S3 |
| `feature_curve_shap.py` | Feature-count curve with at-risk training | Figure 3 |
| `shap_main.py` | SHAP summary in the modeling population | Figure 4 |
| `ablation.py` | Feature-group ablation | Figure S2 |
| `additional_analyses.py` | History comparators, temporal algorithm comparison, month and two-way bootstrap, robustness in the modeling population | Table S11 |
| `original_design.py` | Original-design analyses retained for comparison | Figures S4–S5, Tables S5–S6, Table S3 (first-ever onset) |
| `run_all.py` | Runs all steps in order | |
