# -*- coding: utf-8 -*-
"""Feature-group ablation in the modeling population (Figure S2).

Product-grouped 5-fold cross-validation (same folds as Table 2), random forests fitted to at-risk product-months with the
hyperparameters selected most often in the product-grouped nested analysis (P2), 300 trees. For each of the seven feature
groups we fit (A) all features except that group (leave-one-group-out) and (B) that group alone, and score AUPRC and AUROC
on the at-risk rows of the held-out fold. Groups follow the feature definitions in features.py.
"""
import os, json, time
from collections import Counter
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from . import config as C
from .nested_eval import load_design, outer_splits

OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))
GROUPS = {
    'SR trajectory': ['sr_t', 'sr_t1', 'sr_t2', 'sr_mean3', 'sr_mean6', 'sr_std3', 'sr_std6', 'sr_slope3', 'sr_gap'],
    'Supply dynamics': ['sup_chg1', 'sup_chg3', 'sup_chg6', 'sup_accel', 'sup_vol3', 'sup_slope3'],
    'Demand dynamics': ['use_chg1', 'use_chg3', 'use_chg6', 'use_accel', 'use_vol3', 'use_slope3'],
    'Distribution (flow)': ['flow_chg1', 'flow_chg3'],
    'Levels & ratios': ['log_supply', 'log_use', 'log_flow', 'sup_use_ratio', 'flow_use_ratio', 'sup_flow_ratio'],
    'History & tenure': ['hist_shortage_rate', 'hist_onset_rate', 'months_active', 'mo_since_short'],
    'Seasonality': ['month_sin', 'month_cos'],
}


def main():
    dff, fc = load_design(C.PRIMARY_END)
    assert sorted(sum(GROUPS.values(), [])) == sorted(fc), 'feature groups do not cover the design'
    X = dff[fc].values; y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    nf = pd.read_csv(os.path.join(OUT, 'folds_P2_grouped_atrisk.csv'))
    md, leaf = Counter(zip(nf['max_depth'], nf['min_leaf'])).most_common(1)[0][0]
    configs = [('Full model', 'full', fc)]
    for g, cols in GROUPS.items():
        configs.append((g, 'drop', [c for c in fc if c not in cols]))
        configs.append((g, 'only', cols))
    ck = os.path.join(OUT, 'checkpoints', 'ablation'); os.makedirs(ck, exist_ok=True)
    rows = []
    for f, (tr, te) in enumerate(outer_splits(dff, 'group', 'month'), 1):
        ckf = os.path.join(ck, f'fold{f}.pkl')
        if os.path.exists(ckf):
            rows += pd.read_pickle(ckf); continue
        t0 = time.time(); fit = tr[atr[tr]]; ev = te[atr[te]]; r = []
        for g, kind, cols in configs:
            idx = [fc.index(c) for c in cols]
            m = RandomForestClassifier(n_estimators=300, max_depth=int(md), min_samples_leaf=int(leaf),
                                       random_state=C.SEED, n_jobs=-1).fit(X[fit][:, idx], y[fit])
            p = m.predict_proba(X[ev][:, idx])[:, 1]
            r.append(dict(fold=f, group=g, kind=kind, n_features=len(cols),
                          AUPRC=average_precision_score(y[ev], p), AUROC=roc_auc_score(y[ev], p)))
        pd.to_pickle(r, ckf); rows += r
        print(f'  [ablation] fold {f} done ({time.time() - t0:.0f}s)', flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, 'ablation_folds.csv'), index=False)
    s = d.groupby(['group', 'kind'])[['AUPRC', 'AUROC']].agg(['mean', 'std'])
    s.columns = ['AUPRC_mean', 'AUPRC_sd', 'AUROC_mean', 'AUROC_sd']; s = s.reset_index()
    full = s[s.kind == 'full'].iloc[0]
    s['AUPRC_drop_vs_full'] = np.where(s.kind == 'drop', full.AUPRC_mean - s.AUPRC_mean, np.nan)
    s.to_csv(os.path.join(OUT, 'ablation_summary.csv'), index=False)
    json.dump(dict(max_depth=int(md), min_leaf=int(leaf), full_AUPRC=float(full.AUPRC_mean)),
              open(os.path.join(OUT, 'ablation_info.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.close('all')
    dr = s[s.kind == 'drop'].sort_values('AUPRC_drop_vs_full'); on = s[s.kind == 'only'].sort_values('AUPRC_mean')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].barh(dr.group, dr.AUPRC_drop_vs_full, xerr=dr.AUPRC_sd, color='#1f4e79', capsize=2)
    ax[0].axvline(0, c='grey', lw=0.8); ax[0].set_xlabel('Drop in AUPRC when the group is removed'); ax[0].set_title('A', loc='left')
    ax[1].barh(on.group, on.AUPRC_mean, xerr=on.AUPRC_sd, color='#7f7f7f', capsize=2)
    ax[1].axvline(full.AUPRC_mean, c='#1f4e79', ls='--', lw=1, label='All features')
    ax[1].set_xlabel('AUPRC with the group alone'); ax[1].legend(loc='lower right', fontsize=8); ax[1].set_title('B', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_s2_ablation.png'), dpi=300); plt.close(fig)
    print(s.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
