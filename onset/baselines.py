# -*- coding: utf-8 -*-
"""Training-free comparator baselines (ratio-trend heuristics and temporal forecasting).

Every baseline produces a risk score at prediction month t from information up to and including t,
and is scored on exactly the same outer test folds and at-risk rows as the machine learning model.
  B1_sr_current   : current instability ratio SR_t (higher = closer to the 0.20 threshold)
  B2_sr_trend     : linear projection SR_t + slope of SR over the preceding 3 months (sr_slope3)
  B3_ses_forecast : simple exponential smoothing of supply and use (alpha = 0.5) up to t, one-step
                    forecasts combined into a forecast SR_{t+1} = max(0, (use_hat - supply_hat) / use_hat)
  B4_ses_alpha03  : as B3 with alpha = 0.3 (sensitivity of the smoothing constant)
Scores are rankings, not calibrated probabilities, so only discrimination and top-k quantities are reported.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from . import config as C
from .nested_eval import load_design, outer_splits, topk


def _ses(x, alpha):
    out = np.empty(len(x)); s = np.nan
    for i, v in enumerate(x):
        s = v if np.isnan(s) else alpha * v + (1 - alpha) * s
        out[i] = s
    return out


def baseline_scores(dff):
    d = dff.sort_values(['prod_cd', 'period'])
    sc = pd.DataFrame(index=d.index)
    sc['B1_sr_current'] = d['sr_t']
    sc['B2_sr_trend'] = d['sr_t'] + d['sr_slope3'].fillna(0)
    for name, a in (('B3_ses_forecast', 0.5), ('B4_ses_alpha03', 0.3)):
        sup = d.groupby('prod_cd', sort=False)['supply_pos'].transform(lambda s: pd.Series(_ses(s.values, a), index=s.index))
        use = d.groupby('prod_cd', sort=False)['use'].transform(lambda s: pd.Series(_ses(s.values, a), index=s.index))
        sc[name] = np.where(use > 0, np.clip((use - sup) / use.where(use > 0, 1), 0, 1), 0.0)
    return sc.reindex(dff.index)


def run_baselines(scheme, split='month', active_end='last_use', outdir=None, tag=None):
    outdir = outdir or C.OUTDIR; os.makedirs(outdir, exist_ok=True)
    tag = tag or f'{scheme}_{split}_{active_end}'
    dff, _ = load_design(active_end)
    sc = baseline_scores(dff)
    y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    per = dff['period'].astype(str).values; prod = dff['prod_cd'].values
    rows, keep = [], []
    for f, (tr, te) in enumerate(outer_splits(dff, scheme, split), 1):
        te_ar = te[atr[te]]; keep.append((f, te_ar))
        for b in sc.columns:
            p = sc[b].values[te_ar]; yt = y[te_ar]
            rec = dict(baseline=b, fold=f, n_test=len(yt), n_pos=int(yt.sum()),
                       AUPRC=average_precision_score(yt, p), AUROC=roc_auc_score(yt, p))
            rec.update(topk(yt, p)); rows.append(rec)
    folds = pd.DataFrame(rows)
    folds.to_csv(os.path.join(outdir, f'baselines_folds_{tag}.csv'), index=False)
    idx = np.concatenate([t for _, t in keep]); fo = np.concatenate([np.full(len(t), f) for f, t in keep])
    np.savez(os.path.join(outdir, f'baselines_oof_{tag}.npz'), y=y[idx], period=per[idx], prod_cd=prod[idx], fold=fo,
             **{b: sc[b].values[idx] for b in sc.columns})
    summ = folds.groupby('baseline')[['AUPRC', 'AUROC']].agg(['mean', 'std']).round(4)
    print(summ.to_string(), flush=True)
    return folds
