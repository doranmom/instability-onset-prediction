# -*- coding: utf-8 -*-
"""Shared configuration: paths, outcome definition, mechanism labeling, validation settings."""
import os

# paths are resolved relative to the repository so the project is portable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get('ONSET_DATA', os.path.join(ROOT, 'data', 'monitoring_panel.csv'))   # input panel (see README)
OUTDIR = os.environ.get('ONSET_RESULTS', os.path.join(ROOT, 'results'))                  # all tables, figures, OOF files
os.makedirs(OUTDIR, exist_ok=True)

# ---- outcome / labeling ----
THRESH = 0.20                 # shortage if SR >= THRESH ; sensitivity: 0.10 / 0.30
THRESH_SENS = [0.10, 0.30]
HORIZONS = [1, 2, 3]          # months ahead; primary = 1
PRIMARY_H = 1

# onset = prev month stable -> this month shortage (within active span)
STRICT_STABLE_MONTHS = 3      # strict variant: all prev N months stable
MIN_DURATION = 2              # sensitivity: onset must persist >= N months to count

# ---- mechanism labeling (at onset month, vs leak-free trailing-3mo median) ----
MECH_BASE_WINDOW = 3          # trailing months for baseline (sensitivity: 6)
MECH_DELTA = 0.10             # supply drop <= -delta => supply-sig ; use surge >= +delta => demand-sig

# ---- validation ----
N_SPLITS = 5                  # TimeSeriesSplit folds
HOLDOUT_START = 202201        # prospective holdout: 2022-01 .. end
SEED = 42

# ---- human-readable labels for figures/tables (NEVER show raw code names in the paper) ----
FEATURE_LABELS = {
    'log_supply': 'Supply volume (log)', 'log_use': 'Demand volume (log)',
    'log_flow': 'Distribution volume (log)',
    'sr_t': 'Instability ratio (current)', 'sr_t1': 'Instability ratio (lag 1)',
    'sr_t2': 'Instability ratio (lag 2)', 'sr_mean3': 'Instability ratio (3-mo mean)',
    'sr_mean6': 'Instability ratio (6-mo mean)', 'sr_std3': 'Instability volatility (3-mo SD)',
    'sr_std6': 'Instability volatility (6-mo SD)', 'sr_slope3': 'Instability trend (3-mo slope)',
    'sr_gap': 'Distance to instability threshold',
    'sup_chg1': 'Supply change (1-mo)', 'sup_chg3': 'Supply change (3-mo)',
    'sup_chg6': 'Supply change (6-mo)', 'sup_accel': 'Supply acceleration',
    'sup_vol3': 'Supply volatility (3-mo)', 'sup_slope3': 'Supply trend (3-mo slope)',
    'use_chg1': 'Demand change (1-mo)', 'use_chg3': 'Demand change (3-mo)',
    'use_chg6': 'Demand change (6-mo)', 'use_accel': 'Demand acceleration',
    'use_vol3': 'Demand volatility (3-mo)', 'use_slope3': 'Demand trend (3-mo slope)',
    'flow_chg1': 'Distribution change (1-mo)', 'flow_chg3': 'Distribution change (3-mo)',
    'sup_use_ratio': 'Supply-to-demand ratio', 'flow_use_ratio': 'Distribution-to-demand ratio',
    'sup_flow_ratio': 'Supply-to-distribution ratio',
    'hist_shortage_rate': 'Historical instability rate', 'hist_onset_rate': 'Historical onset rate',
    'months_active': 'Months on market', 'mo_since_short': 'Months since last instability',
    'month_sin': 'Season (sin)', 'month_cos': 'Season (cos)',
}
GROUP_LABELS = {
    'SR_history': 'SR trajectory', 'supply_dyn': 'Supply dynamics', 'demand_dyn': 'Demand dynamics',
    'flow': 'Distribution (flow)', 'levels_ratios': 'Levels & ratios',
    'history_tenure': 'History & tenure', 'seasonality': 'Seasonality',
}

# At-risk rule: 'use_pos' (primary; SR < 0.20 and use > 0 at t) or 'stable' (original definition).
ATRISK_RULE = os.environ.get('ATRISK_RULE', 'use_pos')
# Panel end for the primary analyses: 'panel_end' keeps months after a product's last use (eligibility is then
# decided only by the at-risk rule, with no look-ahead cut).
PRIMARY_END = os.environ.get('PRIMARY_END', 'panel_end')
