# -*- coding: utf-8 -*-
"""Feature-count curve with at-risk training (Figure 3).

Product-grouped 5-fold CV (same folds as Table 2). Within each training partition, features are ranked by the
impurity importance of a random forest fitted to at-risk rows; for each k a random forest on the top-k features is
refit on the training partition and scored (AUPRC, AUROC) on the at-risk rows of the held-out fold. Random-forest
hyperparameters are the configuration selected most often in the product-grouped nested analysis (P2).
The chosen k is the smallest whose mean AUPRC is within 1 SD of the best mean, as in the original analysis.
SHAP: TreeExplainer on a random forest with the 10 most frequently selected features, fitted to all at-risk rows,
explained on a random sample of 5000 at-risk rows. Run after run_all (needs folds_P2_grouped_atrisk.csv).
"""
import os, json, time
from collections import Counter
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from . import config as C
from .config import FEATURE_LABELS
from .nested_eval import load_design, outer_splits

OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35]


def main():
    dff, fc = load_design(C.PRIMARY_END)
    X = dff[fc].values; y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    nf = pd.read_csv(os.path.join(OUT, 'folds_P2_grouped_atrisk.csv'))
    md, leaf = Counter(zip(nf['max_depth'], nf['min_leaf'])).most_common(1)[0][0]
    rf = lambda n=300: RandomForestClassifier(n_estimators=n, max_depth=int(md), min_samples_leaf=int(leaf),
                                              random_state=C.SEED, n_jobs=-1)
    rows, tops = [], []
    ck = os.path.join(OUT, 'checkpoints', 'feature_curve'); os.makedirs(ck, exist_ok=True)
    for f, (tr, te) in enumerate(outer_splits(dff, 'group', 'month'), 1):
        ckf = os.path.join(ck, f'fold{f}.pkl')
        if os.path.exists(ckf):
            r, t = pd.read_pickle(ckf); rows += r; tops.append(t); continue
        t0 = time.time(); fit = tr[atr[tr]]; te_ar = te[atr[te]]
        order = np.argsort(-rf().fit(X[fit], y[fit]).feature_importances_)
        r = []
        for k in KS:
            cols = order[:k]; p = rf().fit(X[fit][:, cols], y[fit]).predict_proba(X[te_ar][:, cols])[:, 1]
            r.append(dict(fold=f, k=k, AUPRC=average_precision_score(y[te_ar], p), AUROC=roc_auc_score(y[te_ar], p)))
        t = [fc[i] for i in order[:10]]
        pd.to_pickle((r, t), ckf); rows += r; tops.append(t)
        print(f'  [feature curve] fold {f} done ({time.time() - t0:.0f}s)', flush=True)
    cur = pd.DataFrame(rows); cur.to_csv(os.path.join(OUT, 'feature_curve_folds.csv'), index=False)
    s = cur.groupby('k')[['AUPRC', 'AUROC']].agg(['mean', 'std']); s.columns = ['AUPRC_mean', 'AUPRC_sd', 'AUROC_mean', 'AUROC_sd']
    best = s['AUPRC_mean'].idxmax(); thr = s.loc[best, 'AUPRC_mean'] - s.loc[best, 'AUPRC_sd']
    kstar = int(s.index[s['AUPRC_mean'] >= thr].min())
    s.to_csv(os.path.join(OUT, 'feature_curve_summary.csv'))
    freq = Counter(c for t in tops for c in t)
    top10 = [c for c, _ in freq.most_common(10)]
    info = dict(rf_max_depth=int(md), rf_min_leaf=int(leaf), best_k=int(best), selected_k_1sd=kstar,
                top10=top10, top10_labels=[FEATURE_LABELS.get(c, c) for c in top10],
                top10_fold_frequency={FEATURE_LABELS.get(c, c): int(freq[c]) for c in top10},
                k10=dict(AUPRC_mean=float(s.loc[10, 'AUPRC_mean']), AUPRC_sd=float(s.loc[10, 'AUPRC_sd']),
                         AUROC_mean=float(s.loc[10, 'AUROC_mean']), AUROC_sd=float(s.loc[10, 'AUROC_sd'])),
                k35=dict(AUPRC_mean=float(s.loc[35, 'AUPRC_mean']), AUPRC_sd=float(s.loc[35, 'AUPRC_sd']),
                         AUROC_mean=float(s.loc[35, 'AUROC_mean']), AUROC_sd=float(s.loc[35, 'AUROC_sd'])))
    json.dump(info, open(os.path.join(OUT, 'feature_curve_info.json'), 'w'), indent=1, ensure_ascii=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.errorbar(s.index, s['AUPRC_mean'], yerr=s['AUPRC_sd'], marker='o', ms=4, capsize=2, color='#1f4e79')
    ax.axvline(kstar, ls='--', c='grey', lw=1); ax.set_xlabel('Number of top-ranked features'); ax.set_ylabel('Cross-validated AUPRC')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_feature_curve_atrisk.png'), dpi=300); plt.close(fig)
    try:
        import shap
        plt.close('all')   # start from a clean figure (evaluate.py may have left one open)
        a = np.where(atr)[0]; cols = [fc.index(c) for c in top10]
        m = rf(400).fit(X[a][:, cols], y[a])
        rng = np.random.default_rng(C.SEED); smp = rng.choice(a, size=min(5000, len(a)), replace=False)
        Xs = pd.DataFrame(X[smp][:, cols], columns=[FEATURE_LABELS.get(c, c) for c in top10])
        sv = shap.TreeExplainer(m).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
        pd.DataFrame({'feature': Xs.columns, 'mean_abs_shap': np.abs(sv).mean(0)}).sort_values(
            'mean_abs_shap', ascending=False).to_csv(os.path.join(OUT, 'shap_importance_atrisk.csv'), index=False)
        shap.summary_plot(sv, Xs, show=False, plot_size=(7, 4.5)); plt.tight_layout()
        plt.savefig(os.path.join(OUT, 'fig4_shap_atrisk.png'), dpi=300); plt.close('all')
    except ImportError:
        print('shap not installed: SHAP figure skipped')
    print('feature curve and SHAP done:', info['selected_k_1sd'], info['top10_labels'], flush=True)


if __name__ == '__main__':
    main()
