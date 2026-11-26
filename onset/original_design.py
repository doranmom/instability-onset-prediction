# -*- coding: utf-8 -*-
"""Original-design analyses retained in the supplement for comparison (Figures S4 and S5; Tables S5, S6 and the
first-ever-onset row of Table S3).

Original design: descriptive cohort (active span, original at-risk definition: stable in the preceding month),
random forests fitted to all product-months, 5-fold TimeSeriesSplit on the chronologically ordered rows, and scoring
on the at-risk rows of each test fold. Table S6 uses a single held-out fold (training months before 2022-01, at-risk
test months from 2022-01) and the gradient-boosting workhorse of the original analysis.

    python -m onset.original_design            # all
    python -m onset.original_design s4 s5      # selected parts: s4 (Figure S4), s5 (Table S5), s6 (Table S6),
                                               #   s3 (Table S3, first-ever onset), fs5 (Figure S5; needs s4)
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from . import config as C
from . import data_prep as D
from . import features as F
from .descriptive import save, RED, NAVY

OUT = C.OUTDIR
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35]


def rf(n_trees=400):
    return RandomForestClassifier(n_estimators=n_trees, max_depth=15, min_samples_leaf=10,
                                  random_state=C.SEED, n_jobs=-1)


def design(df=None, horizon=1):
    df = D.build(active_end='last_use') if df is None else df
    return F.build_features(df=df, horizon=horizon)


def cv(dff, cols, n_trees=400, target='y'):
    """5-fold TimeSeriesSplit; all training rows fitted; scored on at-risk rows of each test fold."""
    X, y, atr = dff[cols].values, dff[target].values, dff['y_atrisk'].values == 1
    ap, au, n, ev = [], [], 0, 0
    for tr, te in TimeSeriesSplit(n_splits=C.N_SPLITS).split(X):
        tea = te[atr[te]]
        if y[tea].sum() == 0:
            continue
        p = rf(n_trees).fit(X[tr], y[tr]).predict_proba(X[tea])[:, 1]
        ap.append(average_precision_score(y[tea], p)); au.append(roc_auc_score(y[tea], p))
        n += len(tea); ev += int(y[tea].sum())
    return np.array(ap), np.array(au), n, ev


def ranking(dff, fc):
    imp = rf().fit(dff[fc].values, dff['y'].values).feature_importances_
    return list(np.array(fc)[np.argsort(-imp)]), np.sort(imp)[::-1]


def figure_s4(dff, fc):
    order, imp = ranking(dff, fc)
    res = []
    for k in KS:
        ap, au, _, _ = cv(dff, order[:k])
        res.append(dict(k=k, AUPRC_mean=ap.mean(), AUPRC_sd=ap.std(), AUROC_mean=au.mean(), AUROC_sd=au.std()))
        print(res[-1], flush=True)
    res = pd.DataFrame(res)
    best = res['AUPRC_mean'].idxmax()
    sel_k = int(res.loc[res['AUPRC_mean'] >= res.loc[best, 'AUPRC_mean'] - res.loc[best, 'AUPRC_sd'], 'k'].min())
    res.to_csv(os.path.join(OUT, 'FigureS4_curve.csv'), index=False)
    json.dump(dict(ranking=order, importance=[float(v) for v in imp], selected_k=sel_k, selected=order[:sel_k]),
              open(os.path.join(OUT, 'FigureS4_selection.json'), 'w'), indent=1)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.errorbar(res['k'], res['AUPRC_mean'], yerr=res['AUPRC_sd'], marker='o', color=NAVY, capsize=3, lw=1.8)
    ax.axhline(res.loc[best, 'AUPRC_mean'], ls=':', color=RED, lw=1)
    ax.axvline(sel_k, ls='--', color=RED, lw=1.5, label=f'selected: {sel_k} features (within 1 SD of best)')
    ax.text(sel_k + 0.5, res['AUPRC_mean'].iloc[0],
            f"{sel_k} features →\nAUPRC {res.set_index('k').loc[sel_k, 'AUPRC_mean']:.3f}", fontsize=9, color=RED,
            va='bottom')
    ax.set_xlabel('number of top-ranked features included'); ax.set_ylabel('AUPRC (cross-validated)')
    ax.legend(fontsize=9); ax.set_ylim(0, res['AUPRC_mean'].max() * 1.2)
    fig.tight_layout(); save(fig, 'FigureS4')
    return res, sel_k


def table_s5(dfl, dff, fc):
    """Horizon. h = 1: at-risk months (stable at t-1, unstable at t); h = 2, 3: stable at t, unstable at t + h."""
    ap, au, _, _ = cv(dff, fc)
    rows = [dict(horizon=1, at_risk=int(dfl['at_risk'].sum()),
                 event_rate=round(dfl['onset'].sum() / dfl['at_risk'].sum() * 100, 2),
                 AUPRC=f'{ap.mean():.3f} ± {ap.std(ddof=1):.3f}', AUROC=f'{au.mean():.3f} ± {au.std(ddof=1):.3f}')]
    key = dfl.sort_values(['prod_cd', 'period'])
    g = key.groupby('prod_cd')['shortage']
    key = key[['prod_cd', 'period']].assign(**{f'u{h}': g.shift(-h).values for h in (2, 3)})
    m = dff.merge(key, on=['prod_cd', 'period'], how='left')
    stable = m['shortage'].values == 0
    X = m[fc].values
    for h in (2, 3):
        tgt = m[f'u{h}'].values
        v = stable & ~np.isnan(tgt)
        Xv, yv = X[v], tgt[v].astype(int)
        aps, aus = [], []
        for tr, te in TimeSeriesSplit(n_splits=C.N_SPLITS).split(Xv):
            p = rf(300).fit(Xv[tr], yv[tr]).predict_proba(Xv[te])[:, 1]
            aps.append(average_precision_score(yv[te], p)); aus.append(roc_auc_score(yv[te], p))
        rows.append(dict(horizon=h, at_risk=int(v.sum()), event_rate=round(yv.mean() * 100, 2),
                         AUPRC=f'{np.mean(aps):.3f} ± {np.std(aps):.3f}', AUROC=f'{np.mean(aus):.3f} ± {np.std(aus):.3f}'))
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, 'TableS5.csv'), index=False)
    return t


def _workhorse():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=30,
                              subsample=0.8, colsample_bytree=0.8, random_state=C.SEED, verbose=-1, n_jobs=-1)


def _holdout(dff, fc):
    per = dff['period'].astype(str).str.replace('-', '').astype(int).values
    tr, te = per < C.HOLDOUT_START, (per >= C.HOLDOUT_START) & (dff['y_atrisk'].values == 1)
    X, y = dff[fc].values, dff['y'].values
    p = _workhorse().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    yt = y[te]
    return dict(AUPRC=round(average_precision_score(yt, p), 3), AUROC=round(roc_auc_score(yt, p), 3),
                P20=round(float(yt[np.argsort(-p)[:20]].mean()), 2))


def table_s6():
    rows = []
    for th in (0.10, 0.20, 0.30):
        dfl = D.add_labels(D.load_active_panel(active_end='last_use'), thresh=th)
        dff, fc = F.build_features(df=dfl, horizon=1)
        rows.append(dict(analysis='Threshold', setting=f'SR >= {th:.2f}', onset_events=int(dfl['onset'].sum()),
                         onset_rate=f"{dfl['onset'].sum() / dfl['at_risk'].sum() * 100:.2f}%", **_holdout(dff, fc)))
    dfl = D.add_labels(D.load_active_panel(active_end='last_use'))
    for name, col in (('Standard', 'onset'), ('Strict', 'onset_strict'), ('Sustained', 'onset_sustained')):
        dff, fc = F.build_features(df=dfl.assign(onset=dfl[col]), horizon=1)
        rows.append(dict(analysis='Onset definition', setting=name, onset_events=int(dfl[col].sum()), onset_rate='–',
                         **_holdout(dff, fc)))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, 'TableS6.csv'), index=False)
    return t


def table_s3_first_onset(dfl):
    """Each product's first observed onset is the only positive; later onsets are set to 0."""
    d = dfl.sort_values(['prod_cd', 'period']).copy()
    first = d[d['onset'] == 1].groupby('prod_cd').head(1).index
    d['onset_first'] = 0; d.loc[first, 'onset_first'] = 1
    dff, fc = F.build_features(df=d.assign(onset=d['onset_first']), horizon=1)
    X, y, atr = dff[fc].values, dff['y'].values, dff['y_atrisk'].values == 1
    ys, ps = [], []
    for tr, te in TimeSeriesSplit(n_splits=C.N_SPLITS).split(X):
        tea = te[atr[te]]
        ps.append(rf(300).fit(X[tr], y[tr]).predict_proba(X[tea])[:, 1]); ys.append(y[tea])
    y_, p_ = np.concatenate(ys), np.concatenate(ps)
    r = dict(analysis='First-ever-onset target (original design)', evaluated=len(y_),
             event_rate=round(y_.mean() * 100, 2), AUPRC=round(average_precision_score(y_, p_), 3),
             AUROC=round(roc_auc_score(y_, p_), 3))
    pd.DataFrame([r]).to_csv(os.path.join(OUT, 'TableS3_first_onset.csv'), index=False)
    return r


def _swarm(x, width=0.42):
    x = np.asarray(x, float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or hi <= lo:
        return np.zeros(len(x))
    nb = max(20, int(np.sqrt(len(x))))
    b = np.clip(((x - lo) / (hi - lo) * (nb - 1)).astype(int), 0, nb - 1)
    y = np.zeros(len(x))
    for bi in np.unique(b):
        idx = np.where(b == bi)[0]
        y[idx] = np.arange(len(idx)) - (len(idx) - 1) / 2.0
    mx = np.abs(y).max()
    return y / mx * width if mx > 0 else y


def figure_s5(dff):
    """SHAP summary of the 10-feature reference random forest (training months before 2022-01)."""
    import shap
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    sel = json.load(open(os.path.join(OUT, 'FigureS4_selection.json')))['selected']
    per = dff['period'].astype(str).str.replace('-', '').astype(int).values
    tr, te = per < C.HOLDOUT_START, (per >= C.HOLDOUT_START) & (dff['y_atrisk'].values == 1)
    m = rf().fit(dff[sel].values[tr], dff['y'].values[tr])
    Xte = dff[sel].values[te]
    Xs = Xte[np.random.RandomState(C.SEED).choice(len(Xte), size=min(1000, len(Xte)), replace=False)]
    sv = shap.TreeExplainer(m).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    order = np.argsort(np.abs(sv).mean(0))
    cmap = LinearSegmentedColormap.from_list('shap', ['#2f7ed8', '#d62728'])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for yi, j in enumerate(order):
        fv = Xs[:, j].astype(float)
        lo, hi = np.nanpercentile(fv, [1, 99])
        c = np.clip((fv - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(fv)
        ax.scatter(sv[:, j], yi + _swarm(sv[:, j]), c=c, cmap=cmap, s=9, linewidths=0, rasterized=False)
    ax.axvline(0, color='#888888', lw=0.8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([C.FEATURE_LABELS.get(sel[j], sel[j]) for j in order])
    ax.set_ylim(-0.6, len(order) - 0.4); ax.set_xlabel('SHAP value (impact on model output)')
    ax.grid(axis='y', alpha=0.2); ax.grid(axis='x', alpha=0.0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.035)
    cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High']); cb.set_label('Feature value')
    fig.tight_layout(); save(fig, 'FigureS5')


def main(parts=None):
    parts = parts or ['s4', 's5', 's6', 's3', 'fs5']
    dfl = D.build(active_end='last_use')
    dff, fc = design(dfl)
    if 's4' in parts:
        print(figure_s4(dff, fc)[0].round(3).to_string(index=False))
    if 's5' in parts:
        print(table_s5(dfl, dff, fc).to_string(index=False))
    if 's6' in parts:
        print(table_s6().to_string(index=False))
    if 's3' in parts:
        print(table_s3_first_onset(dfl))
    if 'fs5' in parts:
        figure_s5(dff)


if __name__ == '__main__':
    main(sys.argv[1:])
