# -*- coding: utf-8 -*-
"""Additional analyses (Table S11).

  hist     (A) training-free comparators from the product's own history: historical onset rate and historical
                 instability rate at the prediction month, scored on the same rows as the primary models.
  talg     (B) algorithm comparison under the month-aligned temporal scheme (logistic regression, LightGBM, XGBoost,
                 random forest with all 35 features), at-risk training, inner temporal 3-fold tuning.
  boot     (C) month-cluster and two-way (product x month) bootstrap CIs for the primary temporal and grouped
                 estimates and paired differences.
  robust   (D) horizon (h = 2, 3), instability threshold (0.10, 0.30), strict and sustained onset definitions, and
                 first-ever onset, re-estimated in the modeling population (stable months with use > 0, products kept to
                 the end of the study period) with 5-fold product-grouped CV and random forests fitted to at-risk rows.
Run after run_all:  python -m onset.additional_analyses [hist talg boot robust]
"""
import os, re, sys, json, time, itertools
from collections import Counter
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score as APS, roc_auc_score as AUC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import config as C
from . import data_prep as D
from . import features as F
from .nested_eval import load_design, outer_splits, month_splits
from .fastm import Fast

OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))
R2 = os.path.join(OUT, 'additional'); os.makedirs(R2, exist_ok=True)
B = 1000
SEED = C.SEED


def _oof(name):
    z = np.load(os.path.join(OUT, f'oof_{name}.npz'), allow_pickle=True)
    return pd.DataFrame({'period': z['period'].astype(str), 'prod_cd': z['prod_cd'], 'y': z['y'].astype(int),
                         'p': z['p'].astype(float)})


def _rf_params():
    nf = pd.read_csv(os.path.join(OUT, 'folds_P2_grouped_atrisk.csv'))
    return Counter(zip(nf['max_depth'], nf['min_leaf'])).most_common(1)[0][0]


# ------------------------------------------------------------------ bootstrap helpers
def _w_cluster(keys, rng):
    u, inv = np.unique(keys, return_inverse=True)
    return rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv]


def boot(y, scores, prod, month, kind, b=B, seed=SEED):
    """scores: dict name -> array. Returns (n_boot x n_scores x 2) array of (AP, AUC)."""
    rng = np.random.default_rng(seed); fs = {k: Fast(y, v) for k, v in scores.items()}; out = []
    for _ in range(b):
        if kind == 'product':
            w = _w_cluster(prod, rng)
        elif kind == 'month':
            w = _w_cluster(month, rng)
        else:                                   # two-way: product weight x month weight
            w = _w_cluster(prod, rng) * _w_cluster(month, rng)
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            continue
        out.append([fs[k](w) for k in scores])
    return np.array(out)


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5]); return float(lo), float(hi)


def pval(d):
    return float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))


# ------------------------------------------------------------------ (A) history comparators
def step_hist():
    dff, _ = load_design(C.PRIMARY_END)
    dff['period'] = dff['period'].astype(str)
    h = dff[['period', 'prod_cd', 'hist_onset_rate', 'hist_shortage_rate']]
    rows = []
    for prim in ('P1_temporal_month_atrisk', 'P2_grouped_atrisk'):
        d = _oof(prim).merge(h, on=['period', 'prod_cd'], how='left')
        assert d[['hist_onset_rate', 'hist_shortage_rate']].notna().all().all()
        sc = {'model': d.p.values, 'H1_hist_onset_rate': d.hist_onset_rate.values,
              'H2_hist_instability_rate': d.hist_shortage_rate.values}
        bs = boot(d.y.values, sc, d.prod_cd.values, d.period.values, 'product')
        for j, k in enumerate(sc):
            r = dict(scheme=prim, score=k, n=len(d), AUPRC=APS(d.y, sc[k]), AUROC=AUC(d.y, sc[k]))
            r['AUPRC_lo'], r['AUPRC_hi'] = ci(bs[:, j, 0]); r['AUROC_lo'], r['AUROC_hi'] = ci(bs[:, j, 1])
            if k != 'model':
                dap = bs[:, 0, 0] - bs[:, j, 0]; dau = bs[:, 0, 1] - bs[:, j, 1]
                r.update(dAUPRC=APS(d.y, d.p) - r['AUPRC'], dAUPRC_lo=ci(dap)[0], dAUPRC_hi=ci(dap)[1], p_AUPRC=pval(dap),
                         dAUROC=AUC(d.y, d.p) - r['AUROC'], dAUROC_lo=ci(dau)[0], dAUROC_hi=ci(dau)[1], p_AUROC=pval(dau))
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R2, 'hist_comparators.csv'), index=False)
    print(t.round(3).to_string(index=False), flush=True)


# ------------------------------------------------------------------ (B) temporal algorithm comparison
def _algs():
    A = {'Logistic regression': (lambda **p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p)),
                                 [{'C': 0.1}, {'C': 1.0}]),
         'Random forest': (lambda **p: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **p),
                           [dict(max_depth=d, min_samples_leaf=l) for d in (12, 20) for l in (5, 20)])}
    from lightgbm import LGBMClassifier
    A['LightGBM'] = (lambda **p: LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1,
                                                n_jobs=-1, **p), [{'num_leaves': 31}, {'num_leaves': 63}])
    from xgboost import XGBClassifier
    A['XGBoost'] = (lambda **p: XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                              eval_metric='logloss', random_state=SEED, n_jobs=-1, **p),
                    [{'max_depth': 4}, {'max_depth': 6}])
    return A


def step_talg():
    dff, fc = load_design(C.PRIMARY_END)
    X = dff[fc].values; y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    per = dff['period'].astype(str).values; prod = dff['prod_cd'].values
    outer = outer_splits(dff, 'temporal', 'month')
    ck = os.path.join(R2, 'ck_talg'); os.makedirs(ck, exist_ok=True)
    preds = {}
    for name, (make, grid) in _algs().items():
        ps, recs = [], []
        for f, (tr, te) in enumerate(outer, 1):
            ckf = os.path.join(ck, f'{name.replace(" ", "_")}_{f}.pkl')
            te_ar = te[atr[te]]
            if os.path.exists(ckf):
                rec, p = pd.read_pickle(ckf)
            else:
                t0 = time.time(); fit = tr[atr[tr]]; best = (-1, grid[0])
                for prm in grid:
                    aps = []
                    for itr, iva in month_splits(fit, per, 3):
                        iva = iva[atr[iva]]
                        m = make(**prm).fit(X[itr], y[itr]); aps.append(APS(y[iva], m.predict_proba(X[iva])[:, 1]))
                    if np.mean(aps) > best[0]:
                        best = (np.mean(aps), prm)
                p = make(**best[1]).fit(X[fit], y[fit]).predict_proba(X[te_ar])[:, 1]
                rec = dict(algorithm=name, fold=f, params=str(best[1]), AUPRC=APS(y[te_ar], p), AUROC=AUC(y[te_ar], p))
                pd.to_pickle((rec, p), ckf)
                print(f'  [{name}] fold {f}: AUPRC={rec["AUPRC"]:.3f} ({time.time() - t0:.0f}s)', flush=True)
            recs.append(rec); ps.append(pd.DataFrame({'period': per[te_ar], 'prod_cd': prod[te_ar], 'y': y[te_ar], 'p': p}))
        preds[name] = pd.concat(ps, ignore_index=True)
        pd.DataFrame(recs).to_csv(os.path.join(R2, f'talg_folds_{name.replace(" ", "_")}.csv'), index=False)
    # pooled CIs and paired differences vs the random forest (same rows)
    base = preds['Random forest']
    for k, v in preds.items():
        assert (v[['period', 'prod_cd']].values == base[['period', 'prod_cd']].values).all()
    sc = {k: v.p.values for k, v in preds.items()}
    bs = boot(base.y.values, sc, base.prod_cd.values, base.period.values, 'product')
    names = list(sc); rows = []
    for j, k in enumerate(names):
        r = dict(algorithm=k, AUPRC=APS(base.y, sc[k]), AUROC=AUC(base.y, sc[k]),
                 fold_AUPRC_mean=pd.read_csv(os.path.join(R2, f'talg_folds_{k.replace(" ", "_")}.csv')).AUPRC.mean(),
                 fold_AUPRC_sd=pd.read_csv(os.path.join(R2, f'talg_folds_{k.replace(" ", "_")}.csv')).AUPRC.std())
        r['AUPRC_lo'], r['AUPRC_hi'] = ci(bs[:, j, 0]); r['AUROC_lo'], r['AUROC_hi'] = ci(bs[:, j, 1])
        if k != 'Random forest':
            i0 = names.index('Random forest'); dap = bs[:, i0, 0] - bs[:, j, 0]; dau = bs[:, i0, 1] - bs[:, j, 1]
            r.update(dAUPRC_rf_minus=r_ap(base, sc, i0, names) - r['AUPRC'], dAUPRC_lo=ci(dap)[0], dAUPRC_hi=ci(dap)[1],
                     p_AUPRC=pval(dap), dAUROC_rf_minus=AUC(base.y, sc['Random forest']) - r['AUROC'],
                     dAUROC_lo=ci(dau)[0], dAUROC_hi=ci(dau)[1], p_AUROC=pval(dau))
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R2, 'temporal_algorithms.csv'), index=False)
    print(t.round(3).to_string(index=False), flush=True)


def r_ap(base, sc, i0, names):
    return APS(base.y, sc[names[i0]])


# ------------------------------------------------------------------ (C) month-level uncertainty
def step_boot():
    rows = []
    hist = None
    dff, _ = load_design(C.PRIMARY_END); dff['period'] = dff['period'].astype(str)
    h = dff[['period', 'prod_cd', 'hist_onset_rate', 'sr_t', 'sr_slope3']]
    for prim in ('P1_temporal_month_atrisk', 'P2_grouped_atrisk'):
        d = _oof(prim).merge(_oof(prim + '_k10').rename(columns={'p': 'p10'})[['period', 'prod_cd', 'p10']],
                             on=['period', 'prod_cd']).merge(h, on=['period', 'prod_cd'])
        sc = {'model': d.p.values, 'k10': d.p10.values, 'hist_onset_rate': d.hist_onset_rate.values,
              'sr_trend': (d.sr_t + d.sr_slope3).values}
        for kind in ('product', 'month', 'two-way'):
            bs = boot(d.y.values, sc, d.prod_cd.values, d.period.values, kind)
            r = dict(scheme=prim, bootstrap=kind, n_boot=len(bs), AUPRC=APS(d.y, d.p), AUROC=AUC(d.y, d.p))
            r['AUPRC_lo'], r['AUPRC_hi'] = ci(bs[:, 0, 0]); r['AUROC_lo'], r['AUROC_hi'] = ci(bs[:, 0, 1])
            for j, k in enumerate(list(sc)[1:], 1):
                dap = bs[:, 0, 0] - bs[:, j, 0]
                r[f'd_vs_{k}'] = APS(d.y, d.p) - APS(d.y, sc[k]); r[f'd_vs_{k}_lo'], r[f'd_vs_{k}_hi'] = ci(dap)
                r[f'p_vs_{k}'] = pval(dap)
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R2, 'bootstrap_month_twoway.csv'), index=False)
    print(t.round(3).T.to_string(), flush=True)


# ------------------------------------------------------------------ (D) robustness in the modeling population
def _panel(thresh):
    C.THRESH = thresh
    dfl = D.load_active_panel(active_end=C.PRIMARY_END)
    dfl = D.add_labels(dfl, thresh=thresh)
    dff, fc = F.build_features(df=dfl, horizon=1)
    C.THRESH = 0.20
    dff['period'] = dff['period'].astype(str)
    lab = dfl[['prod_cd', 'period', 'shortage', 'onset', 'onset_strict', 'onset_sustained']].copy()
    lab['period'] = lab['period'].astype(str)
    return dff, fc, lab


def _shift_label(dff, lab, col, h):
    """value of `col` at month t + h for each design row (prediction month t)."""
    l = lab[['prod_cd', 'period', col]].copy()
    l['period'] = (pd.PeriodIndex(l['period'], freq='M') - h).astype(str)
    return dff[['prod_cd', 'period']].merge(l, on=['prod_cd', 'period'], how='left')[col].values


def _cv(dff, fc, y, atr, md, leaf):
    X = dff[fc].values; ok = ~np.isnan(y); res = []
    rows = np.where(ok)[0]; g = dff['prod_cd'].values
    for f, (a, b) in enumerate(GroupKFold(5).split(rows, groups=g[rows]), 1):
        tr, te = rows[a], rows[b]; fit = tr[atr[tr]]; ev = te[atr[te]]
        m = RandomForestClassifier(n_estimators=300, max_depth=int(md), min_samples_leaf=int(leaf), random_state=SEED,
                                   n_jobs=-1).fit(X[fit], y[fit].astype(int))
        p = m.predict_proba(X[ev])[:, 1]; yy = y[ev].astype(int)
        res.append(dict(fold=f, n=len(ev), events=int(yy.sum()), AUPRC=APS(yy, p), AUROC=AUC(yy, p)))
    return pd.DataFrame(res)


def step_robust():
    md, leaf = _rf_params()
    ck = os.path.join(R2, 'ck_robust'); os.makedirs(ck, exist_ok=True)
    configs = [('Primary (threshold 0.20, h = 1)', 0.20, 'onset', 1, 'base'),
               ('Horizon h = 2', 0.20, 'shortage', 2, 'base'), ('Horizon h = 3', 0.20, 'shortage', 3, 'base'),
               ('Threshold 0.10', 0.10, 'onset', 1, 'base'), ('Threshold 0.30', 0.30, 'onset', 1, 'base'),
               ('Strict onset (3 stable months)', 0.20, 'onset_strict', 1, 'strict'),
               ('Sustained onset (>= 2 months)', 0.20, 'onset_sustained', 1, 'base'),
               ('First-ever onset', 0.20, 'onset', 1, 'first')]
    panels, rows = {}, []
    for lab_, th, col, h, elig in configs:
        ckf = os.path.join(ck, re.sub(r'[^A-Za-z0-9.=_-]+', '_', lab_) + '.pkl')   # portable file name
        if os.path.exists(ckf):
            r = pd.read_pickle(ckf)
        else:
            t0 = time.time()
            if th not in panels:
                panels[th] = _panel(th)
            dff, fc, lab = panels[th]
            use = dff['use'].values > 0
            stable = _shift_label(dff, lab, 'shortage', 0) == 0
            y = _shift_label(dff, lab, col, h).astype(float)
            # rows whose outcome month is not observed are dropped (nan)
            atr = stable & use
            if elig == 'strict':
                s1, s2 = (_shift_label(dff, lab, 'shortage', -k) == 0 for k in (1, 2))
                atr = atr & s1 & s2
            if elig == 'first':
                d2 = dff.sort_values(['prod_cd', 'period'])
                prior = (d2.groupby('prod_cd')['onset'].cummax().reindex(dff.index).fillna(0).values > 0)
                atr = atr & ~prior
            if h > 1:     # the product must remain in the panel through t + h
                y[np.isnan(y)] = np.nan
            atr = atr & ~np.isnan(y)
            cv = _cv(dff, fc, y, atr, md, leaf)
            r = dict(analysis=lab_, threshold=th, horizon=h, at_risk=int(atr.sum()),
                     event_rate=float(np.nanmean(y[atr])), AUPRC_mean=cv.AUPRC.mean(), AUPRC_sd=cv.AUPRC.std(),
                     AUROC_mean=cv.AUROC.mean(), AUROC_sd=cv.AUROC.std())
            pd.to_pickle(r, ckf)
            print(f'  [robust] {lab_}: AUPRC={r["AUPRC_mean"]:.3f} AUROC={r["AUROC_mean"]:.3f} '
                  f'rate={r["event_rate"]:.3%} ({time.time() - t0:.0f}s)', flush=True)
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R2, 'robustness_modeling_population.csv'), index=False)
    json.dump(dict(max_depth=int(md), min_leaf=int(leaf)), open(os.path.join(R2, 'robustness_info.json'), 'w'))
    print(t.round(4).to_string(index=False), flush=True)


STEPS = {'hist': step_hist, 'boot': step_boot, 'talg': step_talg, 'robust': step_robust}
if __name__ == '__main__':
    for s in (sys.argv[1:] or list(STEPS)):
        print(f'##### additional: {s}', flush=True); STEPS[s]()
    print('DONE', flush=True)
