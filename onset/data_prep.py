# -*- coding: utf-8 -*-
"""Data preparation and labeling.

Cleaning decisions:
  * supply/flow have negatives (return/settlement artifacts) -> floor supply at 0 for SR.
  * use==0 (38% of rows) means NO demand that month -> SR=0 (cannot be a shortage).
  * Restrict every product to its ACTIVE SPAN = [first month use>0 .. last month use>0],
    dropping pre-launch and post-exit tails that create spurious onset transitions.
  * SR = max(0, (use - max(supply,0)) / use) for use>0, else 0  -> SR in [0,1].

Labels produced:
  shortage      : SR >= THRESH
  onset         : prev-month stable (0) & this-month shortage (1), within active span
  onset_strict  : additionally all previous STRICT_STABLE_MONTHS were stable
  at_risk       : prev-month active & stable
  mechanism     : at onset -> supply-driven / demand-driven / both / total-collapse / mild
"""
import numpy as np
import pandas as pd
from . import config as C


def to_period(t_int):
    s = str(int(t_int))
    return pd.Period(year=int(s[:4]), month=int(s[4:6]), freq='M')


def load_active_panel(active_end='last_use'):
    """active_end='last_use' (original): keep first..last month with use>0.
    active_end='panel_end' (modeling population): keep first month with use>0 .. end of panel,
    i.e. retain trailing use==0 months, whose end point cannot be known at prediction time."""
    """Load raw, restrict to active span per product, compute SR & shortage."""
    df = pd.read_csv(C.RAW).sort_values(['prod_cd', 'time']).reset_index(drop=True)
    df['period'] = df['time'].apply(to_period)

    # active span = between first and last month with use>0 (vectorized)
    act = df['use'] > 0
    idx = df.index.to_series()
    first_act = idx.where(act).groupby(df['prod_cd']).transform('min')
    last_act = idx.where(act).groupby(df['prod_cd']).transform('max')
    keep = act.groupby(df['prod_cd']).transform('any') & \
        (idx >= first_act) & (idx <= last_act)
    if active_end == 'panel_end':
        keep = act.groupby(df['prod_cd']).transform('any') & (idx >= first_act)
    df = df.loc[keep].reset_index(drop=True)

    # robust SR: floor supply at 0, use==0 -> SR 0
    supply_pos = df['supply'].clip(lower=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        sr = (df['use'] - supply_pos) / df['use']
    sr = np.where(df['use'] > 0, sr, 0.0)
    df['SR'] = np.clip(sr, 0.0, 1.0)
    df['supply_pos'] = supply_pos
    return df


def add_labels(df, thresh=None):
    thresh = C.THRESH if thresh is None else thresh
    df = df.copy()
    df['shortage'] = (df['SR'] >= thresh).astype(int)
    g = df.groupby('prod_cd', sort=False)
    df['prev_short'] = g['shortage'].shift(1)
    # at-risk = we know last month AND it was stable (can transition up)
    df['at_risk'] = (df['prev_short'] == 0).astype(int)
    df['onset'] = ((df['prev_short'] == 0) & (df['shortage'] == 1)).astype(int)

    # strict: previous STRICT_STABLE_MONTHS all stable (sum of last N shortages == 0)
    prev_sum = g['shortage'].transform(
        lambda s: s.shift(1).rolling(C.STRICT_STABLE_MONTHS, min_periods=C.STRICT_STABLE_MONTHS).sum())
    df['onset_strict'] = ((prev_sum == 0) & (df['shortage'] == 1)).astype(int)

    # sustained onset: onset AND shortage persists >= MIN_DURATION consecutive months
    fwd = g['shortage'].transform(
        lambda s: s[::-1].rolling(C.MIN_DURATION, min_periods=C.MIN_DURATION).sum()[::-1])
    df['onset_sustained'] = ((df['onset'] == 1) & (fwd >= C.MIN_DURATION)).astype(int)
    return df


def add_mechanism(df, window=None, delta=None):
    """Label mechanism at every row (meaningful only where onset==1)."""
    window = C.MECH_BASE_WINDOW if window is None else window
    delta = C.MECH_DELTA if delta is None else delta
    df = df.copy()
    g = df.groupby('prod_cd', sort=False)
    for col, src in [('supply_base', 'supply_pos'), ('use_base', 'use')]:
        df[col] = g[src].transform(lambda s: s.shift(1).rolling(window, min_periods=1).median())
    with np.errstate(divide='ignore', invalid='ignore'):
        df['supply_dev'] = (df['supply_pos'] - df['supply_base']) / df['supply_base']
        df['use_dev'] = (df['use'] - df['use_base']) / df['use_base']

    def classify(r):
        # total supply collapse: supply ~0 while demand exists -> most severe supply case
        if r['supply_pos'] == 0 and r['use'] > 0:
            return 'total-collapse'
        sd, ud = r['supply_dev'], r['use_dev']
        s_sig = (sd <= -delta) if np.isfinite(sd) else False
        d_sig = (ud >= delta) if np.isfinite(ud) else False
        if s_sig and d_sig:
            return 'both'
        if s_sig:
            return 'supply-driven'
        if d_sig:
            return 'demand-driven'
        return 'mild/other'

    df['mechanism'] = df.apply(classify, axis=1)
    return df


def build(active_end='last_use'):
    df = load_active_panel(active_end=active_end)
    df = add_labels(df)
    df = add_mechanism(df)
    return df
