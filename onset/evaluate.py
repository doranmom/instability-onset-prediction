# -*- coding: utf-8 -*-
"""Post-processing of saved out-of-fold predictions (no model fitting).

Outputs (in the results folder):
  ci_table.csv          pooled AUPRC/AUROC with product-cluster bootstrap 95% CIs; ECE and Brier for models
  paired_comparisons.csv paired product-cluster bootstrap differences (AUPRC, AUROC) on identical rows
  monthly_by_month_<s>.csv / monthly_summary.csv
                        lists compiled separately for each calendar prediction month: precision/recall at
                        k = 10, 20, 50, capture in the month's top 10%, and workload/precision/recall at
                        fixed probability thresholds; summarized as median [IQR] across months
  calibration_highrisk.csv  reliability by risk decile and within the top decile, calibration intercept/slope
  era_table.csv, recurrence_table.csv   recomputed Table S2/S3 quantities for the primary temporal scenario
  fig_calibration.png   reliability curves for the primary scenarios
Bootstrap: products are resampled with replacement (B = 1000; 50 in SMOKE mode) through multinomial weights,
so every row of a resampled product keeps its weight; percentile intervals; two-sided P from the bootstrap
distribution of the difference.
"""
import os, glob, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from . import config as C
from .nested_eval import ece

SMOKE = bool(os.environ.get('SMOKE'))
B = 50 if SMOKE else 1000
RNG = np.random.default_rng(C.SEED)
OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))


from .fastm import Fast  # exact weighted AP/AUROC (tie-aware), verified against sklearn


def load(fn, score='p'):
    z = np.load(fn, allow_pickle=True)
    d = pd.DataFrame({'period': z['period'].astype(str), 'prod_cd': z['prod_cd'], 'y': z['y'].astype(int),
                      'p': z[score].astype(float)})
    for k in ('trailing', 'prior_onset', 'fold'):
        if k in z.files:
            d[k] = z[k]
    return d


def sources():
    S = {}
    for fn in sorted(glob.glob(os.path.join(OUT, 'oof_*.npz'))):
        S[os.path.basename(fn)[4:-4]] = ('model', load(fn))
    for fn in sorted(glob.glob(os.path.join(OUT, 'baselines_oof_*.npz'))):
        tag = os.path.basename(fn)[len('baselines_oof_'):-4]
        z = np.load(fn, allow_pickle=True)
        for b in [k for k in z.files if k.startswith('B')]:
            S[f'{b}|{tag}'] = ('baseline', load(fn, b))
    for fn in sorted(glob.glob(os.path.join(OUT, 'alg_oof_*.npz'))):
        S['ALG|' + os.path.basename(fn)[len('alg_oof_'):-4]] = ('model', load(fn))
    return S


def _weights(prod, n_boot):
    u, inv = np.unique(prod, return_inverse=True)
    for _ in range(n_boot):
        cnt = RNG.multinomial(len(u), np.full(len(u), 1 / len(u)))
        yield cnt[inv]


def metric_ci(d):
    y, p = d['y'].values, d['p'].values
    est = (average_precision_score(y, p), roc_auc_score(y, p))
    fm = Fast(y, p); bs = []
    for w in _weights(d['prod_cd'].values, B):
        if (w * y).sum() == 0:
            continue
        bs.append(fm(w))
    bs = np.array(bs)
    return est, np.percentile(bs, [2.5, 97.5], axis=0)


def paired(a, b):
    m = a.merge(b, on=['period', 'prod_cd'], suffixes=('_a', '_b'))
    assert (m['y_a'] == m['y_b']).all()
    y, pa, pb = m['y_a'].values, m['p_a'].values, m['p_b'].values
    est = np.array([average_precision_score(y, pa) - average_precision_score(y, pb), roc_auc_score(y, pa) - roc_auc_score(y, pb)])
    fa, fb = Fast(y, pa), Fast(y, pb); ds = []
    for w in _weights(m['prod_cd'].values, B):
        ds.append(np.subtract(fa(w), fb(w)))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5], axis=0)
    pval = np.minimum(1, 2 * np.minimum((ds <= 0).mean(0), (ds >= 0).mean(0)))
    return len(m), est, lo, hi, pval


def monthly(d, name):
    rows = []
    for mth, g in d.groupby('period'):
        y, p = g['y'].values, g['p'].values; o = np.argsort(-p); npos = y.sum()
        r = dict(scenario=name, month=mth, n_at_risk=len(y), onsets=int(npos))
        for k in (10, 20, 50):
            r[f'P@{k}'] = y[o[:k]].mean(); r[f'R@{k}'] = y[o[:k]].sum() / npos if npos else np.nan
        k10 = max(1, int(round(0.1 * len(y))))
        r['top10pct_list_size'] = k10; r['capture_top10pct'] = y[o[:k10]].sum() / npos if npos else np.nan
        r['top10pct_mean_pred'] = p[o[:k10]].mean(); r['top10pct_observed'] = y[o[:k10]].mean()
        for t in (0.10, 0.20, 0.30):
            s = p >= t
            r[f'list_size_p{t:.2f}'] = int(s.sum())
            r[f'precision_p{t:.2f}'] = y[s].mean() if s.any() else np.nan
            r[f'recall_p{t:.2f}'] = y[s].sum() / npos if npos else np.nan
        if 'trailing' in g:
            r['trailing_in_top10pct'] = int(g['trailing'].values[o[:k10]].sum())
        rows.append(r)
    return pd.DataFrame(rows)


def calib(d, name):
    y, p = d['y'].values, d['p'].values
    q = pd.qcut(pd.Series(p).rank(method='first'), 10, labels=False).values
    rows = [dict(scenario=name, group=f'decile {i + 1}', n=int((q == i).sum()), mean_pred=p[q == i].mean(),
                 observed=y[q == i].mean()) for i in range(10)]
    top = q == 9
    qq = pd.qcut(pd.Series(p[top]).rank(method='first'), 5, labels=False).values
    rows += [dict(scenario=name, group=f'top decile, fifth {j + 1}', n=int((qq == j).sum()),
                  mean_pred=p[top][qq == j].mean(), observed=y[top][qq == j].mean()) for j in range(5)]
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    rows.append(dict(scenario=name, group='calibration slope', mean_pred=float(lr.coef_[0][0])))
    rows.append(dict(scenario=name, group='calibration-in-the-large (O/E)', mean_pred=float(y.mean() / p.mean())))
    return pd.DataFrame(rows)


def era(d, name):
    om = (pd.PeriodIndex(d['period'], freq='M') + 1).astype(str)   # eras by outcome month (t + 1)
    e = np.where(om <= '2020-02', 'Pre-COVID (<=2020-02)',
                 np.where(om <= '2022-05', 'COVID-era (2020-03 to 2022-05)', 'Post (2022-06 to 2023-03)'))
    out = []
    for k, g in d.groupby(e):
        out.append(dict(scenario=name, era=k, n=len(g), onset_rate=g['y'].mean(),
                        AUPRC=average_precision_score(g['y'], g['p']), AUROC=roc_auc_score(g['y'], g['p'])))
    return pd.DataFrame(out)


def main():
    S = sources()
    print('sources:', list(S))
    # 1. CIs
    ci = []
    for name, (kind, d) in S.items():
        (ap, au), (lo, hi) = metric_ci(d)
        r = dict(source=name, kind=kind, n=len(d), onsets=int(d['y'].sum()), AUPRC=ap, AUPRC_lo=lo[0], AUPRC_hi=hi[0],
                 AUROC=au, AUROC_lo=lo[1], AUROC_hi=hi[1])
        if kind == 'model':
            r['ECE'] = ece(d['y'].values, d['p'].values); r['Brier'] = brier_score_loss(d['y'], d['p'])
        ci.append(r); print('CI', name, round(ap, 3), round(au, 3), flush=True)
    pd.DataFrame(ci).to_csv(os.path.join(OUT, 'ci_table.csv'), index=False)
    # 2. paired comparisons on identical rows
    pairs = []
    for prim, tag in (('P1_temporal_month_atrisk', 'temporal_month_last_use'), ('P2_grouped_atrisk', 'group_month_last_use')):
        if prim not in S:
            continue
        for name in S:
            if name.endswith('|' + tag) or name in (prim.replace('atrisk', 'atrisk_k10'),):
                pairs.append((prim, name))
    algs = [n for n in S if n.startswith('ALG|atrisk_')]
    ref = 'ALG|atrisk_Random_forest'
    if ref in S:
        pairs += [(ref, a) for a in algs if a != ref]
    pr = []
    for a, b in pairs:
        n, est, lo, hi, pv = paired(S[a][1], S[b][1])
        pr.append(dict(model_a=a, model_b=b, n_rows=n, dAUPRC=est[0], dAUPRC_lo=lo[0], dAUPRC_hi=hi[0], p_AUPRC=pv[0],
                       dAUROC=est[1], dAUROC_lo=lo[1], dAUROC_hi=hi[1], p_AUROC=pv[1]))
        print('PAIR', a, 'vs', b, np.round(est, 3), flush=True)
    pd.DataFrame(pr).to_csv(os.path.join(OUT, 'paired_comparisons.csv'), index=False)
    # 3. monthly lists, calibration, era, recurrence
    mon, cal, er, rec = [], [], [], []
    for name in [n for n in S if S[n][0] == 'model' and not n.startswith('ALG|')]:
        d = S[name][1]
        m = monthly(d, name); m.to_csv(os.path.join(OUT, f'monthly_by_month_{name}.csv'), index=False); mon.append(m)
        cal.append(calib(d, name)); er.append(era(d, name))
        if 'prior_onset' in d:
            sub = d[d['prior_onset'] == 0]
            if sub['y'].sum() > 0:
                rec.append(dict(scenario=name, subset='no prior onset', n=len(sub), event_rate=sub['y'].mean(),
                                AUPRC=average_precision_score(sub['y'], sub['p']), AUROC=roc_auc_score(sub['y'], sub['p'])))
    if mon:
        allm = pd.concat(mon); num = [c for c in allm.columns if c not in ('scenario', 'month')]
        q = allm.groupby('scenario')[num].quantile([0.25, 0.5, 0.75]).unstack()
        q.to_csv(os.path.join(OUT, 'monthly_summary.csv'))
        pd.concat(cal).to_csv(os.path.join(OUT, 'calibration_highrisk.csv'), index=False)
        pd.concat(er).to_csv(os.path.join(OUT, 'era_table.csv'), index=False)
        pd.DataFrame(rec).to_csv(os.path.join(OUT, 'recurrence_table.csv'), index=False)
    # 4. reliability figure
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for name, lab in (('P1_temporal_month_atrisk', 'Temporal (month-aligned)'), ('P2_grouped_atrisk', 'Product-grouped')):
            if name in S:
                d = S[name][1]; q = pd.qcut(d['p'].rank(method='first'), 10, labels=False)
                g = d.groupby(q).agg(pred=('p', 'mean'), obs=('y', 'mean'))
                ax.plot(g['pred'], g['obs'], marker='o', label=lab)
        lim = ax.get_xlim()[1]; ax.plot([0, lim], [0, lim], ls='--', c='grey', lw=1)
        ax.set_xlabel('Mean predicted risk'); ax.set_ylabel('Observed onset rate'); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_calibration.png'), dpi=300)
    except Exception as e:
        print('figure skipped:', e)
    print('evaluation outputs written to', OUT)


if __name__ == '__main__':
    main()
