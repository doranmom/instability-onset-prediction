# -*- coding: utf-8 -*-
"""SHAP summary for the main text (Figure 4).

A random forest is fitted to all at-risk product-months of the modeling population with the k top-ranked features,
where k is the value chosen by the 1-SD rule on the at-risk feature-count curve (feature_curve_info.json) and the
ranking is the impurity importance of a random forest fitted to all at-risk rows. Hyperparameters are the configuration
selected most often in the product-grouped nested analysis (P2). TreeExplainer is applied to 5000 randomly sampled
at-risk product-months; the 15 features with the largest mean |SHAP| are displayed. Direction is summarized by the
Spearman correlation between each feature's value and its SHAP value. Run after run_all (needs folds_P2_grouped_atrisk.csv
and feature_curve_info.json).
"""
import os, json
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from . import config as C
from .config import FEATURE_LABELS
from .nested_eval import load_design

OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))


def main(n_show=15):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import shap
    plt.close('all')
    dff, fc = load_design(C.PRIMARY_END)
    a = np.where(dff['y_atrisk'].values == 1)[0]; X = dff[fc].values; y = dff['y'].values
    nf = pd.read_csv(os.path.join(OUT, 'folds_P2_grouped_atrisk.csv'))
    md, leaf = Counter(zip(nf['max_depth'], nf['min_leaf'])).most_common(1)[0][0]
    k = json.load(open(os.path.join(OUT, 'feature_curve_info.json')))['selected_k_1sd']
    rf = lambda n: RandomForestClassifier(n_estimators=n, max_depth=int(md), min_samples_leaf=int(leaf),
                                          random_state=C.SEED, n_jobs=-1)
    order = np.argsort(-rf(300).fit(X[a], y[a]).feature_importances_)[:k]
    cols = [fc[i] for i in order]
    m = rf(400).fit(X[a][:, order], y[a])
    rng = np.random.default_rng(C.SEED); smp = rng.choice(a, size=min(5000, len(a)), replace=False)
    Xs = pd.DataFrame(X[smp][:, order], columns=[FEATURE_LABELS.get(c, c) for c in cols])
    sv = shap.TreeExplainer(m).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
    rows = []
    for j, lab in enumerate(Xs.columns):
        rho = spearmanr(Xs.iloc[:, j], sv[:, j]).correlation
        rows.append(dict(feature=lab, code=cols[j], mean_abs_shap=float(np.abs(sv[:, j]).mean()), spearman_value_shap=rho))
    imp = pd.DataFrame(rows).sort_values('mean_abs_shap', ascending=False)
    imp.to_csv(os.path.join(OUT, 'shap_main_importance.csv'), index=False)
    json.dump(dict(k=int(k), max_depth=int(md), min_leaf=int(leaf), n_explained=len(smp)),
              open(os.path.join(OUT, 'shap_main_info.json'), 'w'), indent=1)
    plt.figure()
    shap.summary_plot(sv, Xs, show=False, max_display=n_show, plot_size=(7.5, 6))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig4_shap_main.png'), dpi=300); plt.close('all')
    print(imp.head(n_show).round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
