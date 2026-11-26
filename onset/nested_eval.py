# -*- coding: utf-8 -*-
"""Nested internal validation of the modeling pipeline (Table 4, Tables S1-S3 and S7).

Options (the original-design settings reproduce the original analysis):
  split='month'  : outer and inner temporal folds are formed on calendar PREDICTION MONTHS, so every
                   prediction month (and therefore every outcome month) belongs to exactly one partition.
                   Training rows at month m carry the outcome of m+1; the first test month is B >= m+1,
                   so every training label is observable at the time the first test prediction is made.
  split='row'    : original behaviour (TimeSeriesSplit on row position; boundaries fall inside a month).
  train_pop='atrisk' : ranking, inner selection, inner scoring and final fit use only at-risk rows
                   (stable at the prediction month), matching the evaluation population.
  train_pop='all'    : original behaviour (all rows fitted; inner AUPRC scored on all rows).
  active_end     : passed to data_prep ('last_use' original; 'panel_end' retains trailing use==0 months).
Outputs per scenario: fold table (with calendar months), summary (mean, SD across folds), pooled
out-of-fold predictions, pooled ECE (10 equal-count bins) and Brier score.
"""
import os, sys, itertools, time, json
import numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier
from . import config as C
from . import data_prep as D
from . import features as F

K_GRID = [10, 20, 35]
HP_GRID = list(itertools.product([12, 20], [5, 20]))
INNER = 3
N_RANK, N_INNER, N_FINAL = 300, 200, 400
if os.environ.get('SMOKE'):                     # quick functional test only; never report these numbers
    K_GRID, HP_GRID, N_RANK, N_INNER, N_FINAL = [10, 35], [(12, 20)], 30, 20, 40


def rf(md, leaf, n):
    return RandomForestClassifier(n_estimators=n, max_depth=md, min_samples_leaf=leaf,
                                  random_state=C.SEED, n_jobs=-1)


def month_splits(idx, periods, n_splits):
    """TimeSeriesSplit applied to the sorted unique months of rows `idx`; returns row-index arrays."""
    months = np.array(sorted(set(periods[idx])))
    out = []
    for mtr, mte in TimeSeriesSplit(n_splits=n_splits).split(months):
        trm, tem = set(months[mtr]), set(months[mte])
        out.append((idx[np.isin(periods[idx], list(trm))], idx[np.isin(periods[idx], list(tem))]))
    return out


def ece(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method='first'), bins, labels=False)
    d = pd.DataFrame({'y': y, 'p': p, 'q': q}).groupby('q').agg(y=('y', 'mean'), p=('p', 'mean'), n=('y', 'size'))
    return float((d.n * (d.y - d.p).abs()).sum() / d.n.sum())


def topk(y, p):
    o = np.argsort(-p); npos = y.sum(); n = len(y); r = {}
    for k in (10, 20, 50, 100):
        r[f'P@{k}'] = float(y[o[:k]].mean()); r[f'R@{k}'] = float(y[o[:k]].sum() / npos)
    for q in (1, 5, 10):
        k = max(1, int(round(n * q / 100))); r[f'capture_top{q}pct'] = float(y[o[:k]].sum() / npos)
    return r


HISTORY_FEATURES = ['hist_shortage_rate', 'hist_onset_rate', 'months_active', 'mo_since_short']


_DESIGN = {}


def _rule(d):
    """At-risk rule. 'stable' (original): SR < 0.20 at t. 'use_pos' (primary): SR < 0.20 at t AND use > 0 at t,
    an eligibility rule observable at prediction time; it removes zero-demand months, whose apparent stability carries
    no information and, under the last-use cut, implies that demand will return."""
    if C.ATRISK_RULE == 'use_pos':
        d['y_atrisk'] = ((d['y_atrisk'] == 1) & (d['use'] > 0)).astype(int)
    return d


def load_design(active_end='last_use'):
    """Design matrix used by every prediction analysis (identical rows and order across scripts).
    Cached in memory and on disk (work/design_<active_end>.pkl) because feature construction takes minutes."""
    if active_end in _DESIGN:
        d, fc = _DESIGN[active_end]; return _rule(d.copy()), list(fc)
    fn = os.path.join(C.OUTDIR, f'design_{active_end}.pkl')
    if os.path.exists(fn):
        d, fc = pd.read_pickle(fn); _DESIGN[active_end] = (d, fc); return _rule(d.copy()), list(fc)
    dfl = D.build(active_end=active_end)
    dff, fc = F.build_features(df=dfl, horizon=1)          # sorted by period, prod_cd
    # any onset observed in the product at or before the prediction month t (used for the recurrence subset)
    dff['prior_onset'] = (dff.sort_values(['prod_cd', 'period']).groupby('prod_cd')['onset'].cummax()
                          .reindex(dff.index).fillna(0).astype(int))
    trailing = np.zeros(len(dff), bool)
    if active_end == 'panel_end':                           # rows after the product's last use>0 month
        u = dff.sort_values(['prod_cd', 'period']).groupby('prod_cd')['use'].transform(lambda s: s[::-1].cummax()[::-1])
        trailing = (u.reindex(dff.index).values == 0)
    dff['trailing'] = trailing
    pd.to_pickle((dff, fc), fn); _DESIGN[active_end] = (dff, fc)
    return _rule(dff.copy()), list(fc)


def outer_splits(dff, scheme, split):
    per = dff['period'].astype(str).values; allidx = np.arange(len(dff))
    if scheme == 'temporal':
        return month_splits(allidx, per, C.N_SPLITS) if split == 'month' else list(TimeSeriesSplit(C.N_SPLITS).split(allidx))
    return list(GroupKFold(C.N_SPLITS).split(allidx, dff['y'].values, dff['prod_cd'].values))


def run_scenario(name, scheme, split='month', train_pop='atrisk', active_end='last_use', outdir=None,
                 k_grid=None, drop_features=None):
    outdir = outdir or C.OUTDIR; os.makedirs(outdir, exist_ok=True)
    dff, fc = load_design(active_end)
    if drop_features:
        fc = [c for c in fc if c not in drop_features]
    kg = [k for k in (k_grid or K_GRID) if k <= len(fc)] or [len(fc)]
    X = dff[fc].values; y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    groups = dff['prod_cd'].values; per = dff['period'].astype(str).values
    trailing = dff['trailing'].values; prior = dff['prior_onset'].values
    outer = outer_splits(dff, scheme, split)
    rows, oy, op, otr, oper, oid, opr, ofo = [], [], [], [], [], [], [], []
    ck = os.path.join(outdir, 'checkpoints', name); os.makedirs(ck, exist_ok=True)
    for f, (tr, te) in enumerate(outer, 1):
        t0 = time.time()
        fit = tr[atr[tr]] if train_pop == 'atrisk' else tr
        te_ar = te[atr[te]]
        ckf = os.path.join(ck, f'fold{f}.pkl')
        if os.path.exists(ckf):                       # resume: fold already finished
            rec, p = pd.read_pickle(ckf); yt = y[te_ar]
            rows.append(rec); oy.append(yt); op.append(p); otr.append(trailing[te_ar]); oper.append(per[te_ar])
            oid.append(groups[te_ar]); opr.append(prior[te_ar]); ofo.append(np.full(len(te_ar), f))
            print(f'  [{name}] fold {f}: resumed from checkpoint', flush=True); continue
        ranker = rf(15, 10, N_RANK).fit(X[fit], y[fit])
        order = np.argsort(-ranker.feature_importances_)
        # inner selection on the outer-training partition only
        if scheme == 'temporal':
            inner = month_splits(tr, per, INNER) if split == 'month' else [(tr[a], tr[b]) for a, b in TimeSeriesSplit(INNER).split(tr)]
        else:
            inner = [(tr[a], tr[b]) for a, b in GroupKFold(INNER).split(tr, y[tr], groups[tr])]
        best = (-1, None)
        for (md, leaf) in HP_GRID:
            for k in kg:
                cols = order[:k]; aps = []
                for itr, iva in inner:
                    if train_pop == 'atrisk':
                        itr, iva = itr[atr[itr]], iva[atr[iva]]
                    if y[itr].sum() == 0 or y[iva].sum() == 0:
                        continue
                    m = rf(md, leaf, N_INNER).fit(X[itr][:, cols], y[itr])
                    aps.append(average_precision_score(y[iva], m.predict_proba(X[iva][:, cols])[:, 1]))
                s = np.mean(aps) if aps else -1
                if s > best[0]:
                    best = (s, (k, md, leaf))
        k, md, leaf = best[1]; cols = order[:k]
        final = rf(md, leaf, N_FINAL).fit(X[fit][:, cols], y[fit])
        p = final.predict_proba(X[te_ar][:, cols])[:, 1]; yt = y[te_ar]
        rec = dict(scenario=name, fold=f, k=int(k), max_depth=md, min_leaf=leaf,
                   train_months=f'{per[tr].min()} to {per[tr].max()}', test_months=f'{per[te].min()} to {per[te].max()}',
                   shared_months=int(len(set(per[tr]) & set(per[te]))),
                   n_fit=len(fit), n_test=len(yt), n_pos=int(yt.sum()),
                   AUPRC=average_precision_score(yt, p), AUROC=roc_auc_score(yt, p))
        if scheme == 'temporal':
            rec['inner_val_months'] = '; '.join(f'{per[b].min()} to {per[b].max()}' for _, b in inner)
        if trailing.any():
            top = np.argsort(-p)[:max(1, int(round(0.1 * len(p))))]
            rec['trailing_in_test'] = int(trailing[te_ar].sum()); rec['trailing_in_top10pct'] = int(trailing[te_ar][top].sum())
        rec.update(topk(yt, p)); pd.to_pickle((rec, p), ckf); rows.append(rec); oy.append(yt); op.append(p); otr.append(trailing[te_ar]); oper.append(per[te_ar]); oid.append(groups[te_ar]); opr.append(prior[te_ar]); ofo.append(np.full(len(te_ar), f))
        print(f'  [{name}] fold {f}: k={k} d={md} leaf={leaf} AUPRC={rec["AUPRC"]:.3f} AUROC={rec["AUROC"]:.3f} '
              f'shared_months={rec["shared_months"]} ({time.time()-t0:.0f}s)', flush=True)
    folds = pd.DataFrame(rows); yy, pp = np.concatenate(oy), np.concatenate(op)
    num = [c for c in folds.columns if pd.api.types.is_numeric_dtype(folds[c]) and c not in ('fold', 'k', 'max_depth', 'min_leaf')]
    summ = {'scenario': name, 'scheme': scheme, 'split': split, 'train_pop': train_pop, 'active_end': active_end,
            'at_risk_rows_all': int(atr.sum()), 'onsets_all': int(y[atr].sum()),
            'ECE_pooled': ece(yy, pp), 'Brier_pooled': float(brier_score_loss(yy, pp))}
    for c in num:
        summ[c + '_mean'] = float(folds[c].mean()); summ[c + '_sd'] = float(folds[c].std(ddof=0))
    folds.to_csv(os.path.join(outdir, f'folds_{name}.csv'), index=False)
    np.savez(os.path.join(outdir, f'oof_{name}.npz'), y=yy, p=pp, trailing=np.concatenate(otr), period=np.concatenate(oper),
             prod_cd=np.concatenate(oid), prior_onset=np.concatenate(opr), fold=np.concatenate(ofo))
    summ['features_used'] = len(fc)
    return folds, summ
