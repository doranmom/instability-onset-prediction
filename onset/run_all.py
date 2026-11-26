# -*- coding: utf-8 -*-
"""Run every analysis of the paper, in order.

From the repository root:
    python -m onset.run_all                   # everything, in order; resumes if interrupted
    python -m onset.run_all nested evaluate   # selected steps (see STEPS below)
    (set ONLY=S1_temporal_row_all,S2_grouped_all to run only those nested scenarios)
Quick functional test (reduced grids and trees; numbers must NOT be reported):
    SMOKE=1 OUTSUB=smoke python -m onset.run_all
Outputs: results/ (or results/smoke/). Finished nested scenarios are skipped on rerun.
"""
import os, sys, json, time, platform
import pandas as pd
from . import config as C
from .nested_eval import run_scenario, HISTORY_FEATURES

OUT = os.path.join(C.OUTDIR, os.environ.get("OUTSUB", ""))
E = C.PRIMARY_END
SCEN = [
    # name,                                scheme,     split,   train_pop, active_end, extra
    ('P1_temporal_month_atrisk',           'temporal', 'month', 'atrisk', E, {}),   # primary, temporal
    ('P2_grouped_atrisk',                  'group',    'month', 'atrisk', E, {}),   # primary, grouped
    ('P1_temporal_month_atrisk_k10',       'temporal', 'month', 'atrisk', E, {'k_grid': [10]}),  # 10-feature model
    ('P2_grouped_atrisk_k10',              'group',    'month', 'atrisk', E, {'k_grid': [10]}),  # 10-feature model
    ('P1_temporal_month_atrisk_nohist',    'temporal', 'month', 'atrisk', E, {'drop_features': HISTORY_FEATURES}),
    ('S1_temporal_row_all',                'temporal', 'row',   'all',    'last_use', {}),   # original design (reproduce 0.261/0.855)
    ('S2_grouped_all',                     'group',    'month', 'all',    'last_use', {}),   # original design (reproduce 0.288/0.873)
    ('S3_temporal_month_all',              'temporal', 'month', 'all',    E, {}),   # isolates training population
    ('S4_temporal_month_atrisk_trailing',  'temporal', 'month', 'atrisk', 'panel_end', {}),  # P1 + trailing zero-use months
    ('S5_grouped_atrisk_trailing',         'group',    'month', 'atrisk', 'panel_end', {}),  # P2 + trailing zero-use months
]


def env():
    import sklearn, numpy
    e = dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__,
             numpy=numpy.__version__, smoke=bool(os.environ.get('SMOKE')))
    for lib in ('xgboost', 'lightgbm', 'catboost', 'shap', 'scipy'):
        try:
            e[lib] = __import__(lib).__version__
        except Exception:
            e[lib] = 'not installed'
    return e


def step_nested():
    rows = []
    only = [o for o in os.environ.get('ONLY', '').split(',') if o]
    for name, scheme, split, pop, end, extra in SCEN:
        if only and name not in only:
            continue
        js = os.path.join(OUT, f'summary_{name}.json')
        if os.path.exists(js):
            print(f'{name}: done, skipped'); rows.append(json.load(open(js))); continue
        print(f'=== {name} ===', flush=True); t0 = time.time()
        # original-design (S1, S2) and zero-use sensitivity (S4, S5) scenarios use the original at-risk rule
        C.ATRISK_RULE = 'stable' if name.split('_')[0] in ('S1', 'S2', 'S4', 'S5') else 'use_pos'
        _, s = run_scenario(name, scheme, split, pop, end, outdir=OUT, **extra)
        C.ATRISK_RULE = 'use_pos'
        s['minutes'] = round((time.time() - t0) / 60, 1)
        json.dump(s, open(js, 'w'), indent=1); rows.append(s)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, 'nested_summary.csv'), index=False)
    print(df[['scenario', 'AUPRC_mean', 'AUPRC_sd', 'AUROC_mean', 'AUROC_sd', 'ECE_pooled']].round(3).to_string(index=False))


def step_baselines():
    from .baselines import run_baselines
    for scheme in ('temporal', 'group'):
        tag = f'{scheme}_month_last_use'
        if os.path.exists(os.path.join(OUT, f'baselines_oof_{tag}.npz')):
            print(f'baselines {tag}: done, skipped'); continue
        run_baselines(scheme, 'month', C.PRIMARY_END, outdir=OUT, tag=tag)  # tag name kept for downstream keys


def step_algorithms():
    from .compare_algorithms import run
    run('atrisk', outdir=OUT)


def step_curve():
    from .feature_curve_shap import main
    main()


def step_evaluate():
    from .evaluate import main
    main()


def step_ablation():
    from .ablation import main
    main()


def step_shap():
    from .shap_main import main
    main()


def step_descriptive():
    from .descriptive import main
    main()


def step_mechanism():
    from .mechanism import main
    main()


def step_validity():
    from .construct_validity import main
    main()


def step_additional():
    from .additional_analyses import STEPS as A
    for name, fn in A.items():
        print(f'--- additional: {name}', flush=True); fn()


def step_original():
    from .original_design import main
    main()


STEPS = {'descriptive': step_descriptive, 'mechanism': step_mechanism, 'validity': step_validity,
         'nested': step_nested, 'baselines': step_baselines, 'algorithms': step_algorithms, 'evaluate': step_evaluate,
         'curve': step_curve, 'shap': step_shap, 'ablation': step_ablation, 'additional': step_additional,
         'original': step_original}

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    e = env(); print(e, flush=True); json.dump(e, open(os.path.join(OUT, 'environment.json'), 'w'), indent=1)
    for s in (sys.argv[1:] or list(STEPS)):
        print(f'##### step: {s}', flush=True); STEPS[s]()
    print('ALL DONE. Outputs in', OUT)
