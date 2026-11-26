# -*- coding: utf-8 -*-
"""Leak-free feature engineering.

All features use ONLY information available at time t to predict onset at t+h.
The concurrent instability label is never used as a predictor; SR-trajectory features are backward-looking only. Target y is onset at t+h,
evaluated on the at-risk population (prev-month stable).
"""
import numpy as np
import pandas as pd
from . import config as C
from . import data_prep as D

FEATURES = [
    # levels (log1p to tame scale)
    'log_supply', 'log_use', 'log_flow',
    # SR trajectory (backward-looking)
    'sr_t', 'sr_t1', 'sr_t2', 'sr_mean3', 'sr_mean6', 'sr_std3', 'sr_std6',
    'sr_slope3', 'sr_gap',           # distance below threshold, recent trend
    # supply dynamics
    'sup_chg1', 'sup_chg3', 'sup_chg6', 'sup_accel', 'sup_vol3', 'sup_slope3',
    # demand dynamics
    'use_chg1', 'use_chg3', 'use_chg6', 'use_accel', 'use_vol3', 'use_slope3',
    # flow dynamics
    'flow_chg1', 'flow_chg3',
    # balance ratios
    'sup_use_ratio', 'flow_use_ratio', 'sup_flow_ratio',
    # history / tenure
    'hist_shortage_rate', 'hist_onset_rate', 'months_active', 'mo_since_short',
    # seasonality
    'month_sin', 'month_cos',
]


def _slope3(s):
    """rolling 3-month linear slope (backward), leak-free via shift(1)."""
    x = np.array([0, 1, 2])
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    def f(w):
        if w.isna().any():
            return np.nan
        return ((x - xm) * (w.values - w.values.mean())).sum() / denom
    return s.shift(1).rolling(3).apply(lambda w: f(pd.Series(w)), raw=False)


def build_features(df=None, horizon=1):
    """Return (feature_frame, feature_cols). df from data_prep.build()."""
    if df is None:
        df = D.build()
    df = df.sort_values(['prod_cd', 'period']).reset_index(drop=True).copy()
    g = df.groupby('prod_cd', sort=False)

    df['log_supply'] = np.log1p(df['supply_pos'])
    df['log_use'] = np.log1p(df['use'])
    df['log_flow'] = np.log1p(df['flow'].clip(lower=0))

    # SR trajectory (all shift>=0 backward)
    df['sr_t'] = df['SR']
    df['sr_t1'] = g['SR'].shift(1)
    df['sr_t2'] = g['SR'].shift(2)
    df['sr_mean3'] = g['SR'].transform(lambda s: s.shift(1).rolling(3).mean())
    df['sr_mean6'] = g['SR'].transform(lambda s: s.shift(1).rolling(6).mean())
    df['sr_std3'] = g['SR'].transform(lambda s: s.shift(1).rolling(3).std())
    df['sr_std6'] = g['SR'].transform(lambda s: s.shift(1).rolling(6).std())
    df['sr_slope3'] = g['SR'].transform(_slope3)
    df['sr_gap'] = C.THRESH - df['SR']          # how far below shortage threshold now

    # supply dynamics
    df['sup_chg1'] = g['supply_pos'].pct_change(1)
    df['sup_chg3'] = g['supply_pos'].pct_change(3)
    df['sup_chg6'] = g['supply_pos'].pct_change(6)
    df['sup_accel'] = g['supply_pos'].transform(lambda s: s.pct_change(1).diff())
    df['sup_vol3'] = g['supply_pos'].transform(lambda s: s.pct_change(1).shift(1).rolling(3).std())
    df['sup_slope3'] = g['supply_pos'].transform(_slope3)

    # demand dynamics
    df['use_chg1'] = g['use'].pct_change(1)
    df['use_chg3'] = g['use'].pct_change(3)
    df['use_chg6'] = g['use'].pct_change(6)
    df['use_accel'] = g['use'].transform(lambda s: s.pct_change(1).diff())
    df['use_vol3'] = g['use'].transform(lambda s: s.pct_change(1).shift(1).rolling(3).std())
    df['use_slope3'] = g['use'].transform(_slope3)

    # flow dynamics
    df['flow_chg1'] = g['flow'].pct_change(1)
    df['flow_chg3'] = g['flow'].pct_change(3)

    # ratios
    df['sup_use_ratio'] = df['supply_pos'] / df['use'].replace(0, np.nan)
    df['flow_use_ratio'] = df['flow'] / df['use'].replace(0, np.nan)
    df['sup_flow_ratio'] = df['supply_pos'] / df['flow'].replace(0, np.nan)

    # history / tenure (leak-free expanding, shifted)
    df['hist_shortage_rate'] = g['shortage'].transform(lambda s: s.expanding().mean().shift(1))
    df['hist_onset_rate'] = g['onset'].transform(lambda s: s.expanding().mean().shift(1))
    df['months_active'] = g.cumcount()
    # months since last shortage
    def mo_since(s):
        out = np.empty(len(s)); last = np.nan; c = np.nan
        for i, v in enumerate(s.values):
            out[i] = c
            if v == 1:
                c = 0
            elif not np.isnan(c):
                c = c + 1
        return pd.Series(out, index=s.index)
    df['mo_since_short'] = g['shortage'].transform(mo_since)

    # seasonality
    m = df['period'].apply(lambda p: p.month)
    df['month_sin'] = np.sin(2 * np.pi * m / 12)
    df['month_cos'] = np.cos(2 * np.pi * m / 12)

    # target: onset at t+h
    df['y'] = g['onset'].shift(-horizon)
    df['y_atrisk'] = g['at_risk'].shift(-horizon)   # was the t+h row eligible (prev stable)

    df = df.replace([np.inf, -np.inf], np.nan)
    df[FEATURES] = df[FEATURES].fillna(0)
    df = df.dropna(subset=['y', 'y_atrisk'])
    df['y'] = df['y'].astype(int)
    df['y_atrisk'] = df['y_atrisk'].astype(int)
    return df.sort_values(['period', 'prod_cd']).reset_index(drop=True), FEATURES


if __name__ == '__main__':
    import io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    dff, fc = build_features(horizon=C.PRIMARY_H)
    print(f"rows={len(dff)}, features={len(fc)}")
    print(f"target onset prevalence (all rows) = {dff['y'].mean()*100:.2f}%")
    ar = dff[dff['y_atrisk'] == 1]
    print(f"at-risk rows={len(ar)}, onset prevalence among at-risk = {ar['y'].mean()*100:.2f}%")
    print("features:", fc)
