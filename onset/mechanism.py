# -*- coding: utf-8 -*-
"""Recorded-volume pattern at instability onset (Table 3) and its sensitivity to the labeling rule (Table S4).

At each onset month, recorded supply (floored at 0) and use are compared with their medians over the preceding
`window` months. Supply decrease: supply <= (1 - delta) x baseline; demand increase: use >= (1 + delta) x baseline.
Zero recorded supply with positive use is labeled separately. Labels describe recorded volume changes, not causes.
Mean episode duration is the crude mean of observed lengths (right-censored episodes counted as completed).
"""
import os
import pandas as pd
from . import config as C
from . import data_prep as D
from .descriptive import episode_length

LABELS = {'supply-driven': 'Supply decrease: partial', 'total-collapse': 'Supply decrease: zero recorded supply',
          'demand-driven': 'Demand increase', 'both': 'Both', 'mild/other': 'Undetermined'}
SUPPLY = ('supply-driven', 'total-collapse')


def table3():
    df = episode_length(D.build(active_end='last_use'))
    ons = df[df['onset'] == 1]
    n = len(ons)
    g = ons.groupby('mechanism')
    t = pd.DataFrame({'n': g.size(), 'median_SR': g['SR'].median(), 'mean_duration': g['episode_dur'].mean()})
    t = t.reindex(list(LABELS))
    out = pd.DataFrame({'Mechanism': [LABELS[k] for k in t.index],
                        'n (%)': [f'{int(v):,} ({v / n * 100:.1f}%)' for v in t['n']],
                        'Median SR at onset': t['median_SR'].round(2).values,
                        'Mean episode duration (mo)': t['mean_duration'].round(1).values})
    out.loc[len(out)] = ['Total', f'{n:,} (100%)', '', '']
    shares = dict(supply_only=round(ons['mechanism'].isin(SUPPLY).mean() * 100, 1),
                  supply_involved=round(ons['mechanism'].isin(SUPPLY + ('both',)).mean() * 100, 1),
                  demand=round((ons['mechanism'] == 'demand-driven').mean() * 100, 1))
    return out, shares


def table_s4():
    rows = []
    base = D.add_labels(D.load_active_panel(active_end='last_use'))
    for window in (3, 6):
        for delta in (0.05, 0.10, 0.20):
            ons = D.add_mechanism(base, window=window, delta=delta)
            ons = ons[ons['onset'] == 1]
            vc = ons['mechanism'].value_counts(normalize=True) * 100
            rows.append({'Baseline window (months)': window, 'Threshold': f'±{delta:.0%}',
                         'Supply decrease, % (partial + zero recorded supply)':
                             round(vc.get('supply-driven', 0) + vc.get('total-collapse', 0), 1),
                         'Both, %': round(vc.get('both', 0), 1), 'Demand increase, %': round(vc.get('demand-driven', 0), 1)})
    return pd.DataFrame(rows)


def main():
    t3, shares = table3()
    t3.to_csv(os.path.join(C.OUTDIR, 'Table3.csv'), index=False)
    s4 = table_s4()
    s4.to_csv(os.path.join(C.OUTDIR, 'TableS4.csv'), index=False)
    print(t3.to_string(index=False)); print(shares); print(s4.to_string(index=False))


if __name__ == '__main__':
    main()
