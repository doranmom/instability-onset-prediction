# -*- coding: utf-8 -*-
"""Algorithm comparison (Table 2, Table S9).

Design: 5-fold product-grouped outer cross-validation (GroupKFold), models fitted to at-risk product-months
only (train_pop='atrisk'; 'all' reproduces the original population), hyperparameters chosen by mean AUPRC in a
3-fold product-grouped inner split of the outer training partition, refit on the full outer training partition,
and scored once on the at-risk rows of the outer test fold. Out-of-fold predictions are saved for every
algorithm so that confidence intervals and paired comparisons can be computed (evaluate.py).
Algorithms whose library is not installed are skipped with a message.
"""
import os, itertools, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from . import config as C
from .nested_eval import load_design, outer_splits, topk, ece

warnings.filterwarnings('ignore')
SMOKE = bool(os.environ.get('SMOKE'))
S = C.SEED


def _grid(d):
    keys = list(d); return [dict(zip(keys, v)) for v in itertools.product(*[d[k] for k in keys])]


def algorithms():
    nt = 40 if SMOKE else 300
    A = {
        'Logistic regression': (lambda **p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p)),
                                _grid({'C': [0.1, 1.0]})),
        'k-Nearest neighbors': (lambda **p: make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=-1, **p)),
                                _grid({'n_neighbors': [50, 200]})),
        'Decision tree': (lambda **p: DecisionTreeClassifier(random_state=S, **p),
                          _grid({'max_depth': [6, 10], 'min_samples_leaf': [50]})),
        'Random forest': (lambda **p: RandomForestClassifier(n_estimators=nt, random_state=S, n_jobs=-1, **p),
                          _grid({'max_depth': [12, 20], 'min_samples_leaf': [5, 20]})),
        'Extra trees': (lambda **p: ExtraTreesClassifier(n_estimators=nt, random_state=S, n_jobs=-1, **p),
                        _grid({'max_depth': [12, 20], 'min_samples_leaf': [5, 20]})),
        'Histogram gradient boosting': (lambda **p: HistGradientBoostingClassifier(random_state=S, max_iter=nt, **p),
                                        _grid({'learning_rate': [0.05, 0.1], 'max_leaf_nodes': [31]})),
        'Multilayer perceptron': (lambda **p: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200, random_state=S, **p)),
                                  _grid({'alpha': [1e-4, 1e-3]})),
    }
    try:
        from xgboost import XGBClassifier
        A['XGBoost'] = (lambda **p: XGBClassifier(n_estimators=nt, learning_rate=0.05, subsample=0.8,
                                                  colsample_bytree=0.8, eval_metric='logloss', random_state=S,
                                                  n_jobs=-1, **p), _grid({'max_depth': [4, 6]}))
    except ImportError:
        print('xgboost not installed: skipped')
    try:
        from lightgbm import LGBMClassifier
        A['LightGBM'] = (lambda **p: LGBMClassifier(n_estimators=nt, learning_rate=0.05, random_state=S,
                                                    verbose=-1, n_jobs=-1, **p), _grid({'num_leaves': [31, 63]}))
    except ImportError:
        print('lightgbm not installed: skipped')
    try:
        from catboost import CatBoostClassifier
        A['CatBoost'] = (lambda **p: CatBoostClassifier(iterations=nt, learning_rate=0.05, random_seed=S,
                                                        verbose=0, **p), _grid({'depth': [4, 6]}))
    except ImportError:
        print('catboost not installed: skipped')
    if SMOKE:
        A = {k: (f, g[:1]) for k, (f, g) in A.items()}
    return A


def run(train_pop='atrisk', outdir=None, only=None):
    outdir = outdir or C.OUTDIR; os.makedirs(outdir, exist_ok=True)
    dff, fc = load_design(C.PRIMARY_END)
    X = dff[fc].values; y = dff['y'].values; atr = dff['y_atrisk'].values == 1
    g = dff['prod_cd'].values; per = dff['period'].astype(str).values
    outer = outer_splits(dff, 'group', 'month')
    rows = []
    for name, (make, grid) in algorithms().items():
        if only and name not in only:
            continue
        fn = os.path.join(outdir, f'alg_oof_{train_pop}_{name.replace(" ", "_")}.npz')
        if os.path.exists(fn):
            print(f'{name}: exists, skipped'); continue
        oy, op, oper, oid, ofo = [], [], [], [], []
        ck = os.path.join(outdir, 'checkpoints', f'alg_{train_pop}_{name.replace(" ", "_")}'); os.makedirs(ck, exist_ok=True)
        for f, (tr, te) in enumerate(outer, 1):
            t0 = time.time()
            fit = tr[atr[tr]] if train_pop == 'atrisk' else tr
            te_ar = te[atr[te]]
            ckf = os.path.join(ck, f'fold{f}.pkl')
            if os.path.exists(ckf):
                rec, p = pd.read_pickle(ckf); yt = y[te_ar]; rows.append(rec)
                oy.append(yt); op.append(p); oper.append(per[te_ar]); oid.append(g[te_ar]); ofo.append(np.full(len(te_ar), f))
                print(f'  [{name}] fold {f}: resumed from checkpoint', flush=True); continue
            best = (-1, grid[0])
            if len(grid) > 1:
                for prm in grid:
                    aps = []
                    for a, b in GroupKFold(3).split(fit, y[fit], g[fit]):
                        itr, iva = fit[a], fit[b]
                        iva = iva[atr[iva]]
                        m = make(**prm).fit(X[itr], y[itr])
                        aps.append(average_precision_score(y[iva], m.predict_proba(X[iva])[:, 1]))
                    if np.mean(aps) > best[0]:
                        best = (np.mean(aps), prm)
            m = make(**best[1]).fit(X[fit], y[fit])
            p = m.predict_proba(X[te_ar])[:, 1]; yt = y[te_ar]
            rec = dict(algorithm=name, train_pop=train_pop, fold=f, params=str(best[1]), n_fit=len(fit),
                       n_test=len(yt), n_pos=int(yt.sum()),
                       AUPRC=average_precision_score(yt, p), AUROC=roc_auc_score(yt, p))
            rec.update(topk(yt, p)); pd.to_pickle((rec, p), ckf); rows.append(rec)
            oy.append(yt); op.append(p); oper.append(per[te_ar]); oid.append(g[te_ar]); ofo.append(np.full(len(te_ar), f))
            print(f'  [{name}] fold {f}: {best[1]} AUPRC={rec["AUPRC"]:.3f} AUROC={rec["AUROC"]:.3f} ({time.time()-t0:.0f}s)', flush=True)
        yy, pp = np.concatenate(oy), np.concatenate(op)
        np.savez(fn, y=yy, p=pp, period=np.concatenate(oper), prod_cd=np.concatenate(oid), fold=np.concatenate(ofo))
        pd.DataFrame([r for r in rows if r['algorithm'] == name]).to_csv(fn.replace('.npz', '_folds.csv'), index=False)
    return rows
