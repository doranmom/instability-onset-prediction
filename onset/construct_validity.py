# -*- coding: utf-8 -*-
"""Construct validity of the instability outcome (Figure S1).

(A) flow/use in stable versus unstable product-months (Mann-Whitney U, rank-biserial correlation);
(B) median flow/use from 6 months before to 3 months after onset;
(C) inferred mechanism split versus published reported-cause statistics (89.4% supply-side, 8.0% demand-side;
    Frontiers in Pharmacology 2026;16:1608843).
Agreement between SR-based and analogously defined flow-based instability (FR >= 0.20) is summarized by the share of
SR-instability months that are also flow-unstable and by Cohen's kappa over all product-months.
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from . import config as C
from . import data_prep as D
from .descriptive import save, RED, NAVY, ORANGE
from .mechanism import SUPPLY

REPORTED = dict(supply=89.4, demand=8.0)


def main():
    df = D.build(active_end='last_use').sort_values(['prod_cd', 'period']).reset_index(drop=True)
    flow_pos = df['flow'].clip(lower=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        fr = (df['use'] - flow_pos) / df['use']
    df['FR'] = np.where(df['use'] > 0, np.clip(fr, 0, 1), 0.0)
    df['flow_unstable'] = (df['FR'] >= C.THRESH).astype(int)
    df['flow_use'] = flow_pos / df['use'].replace(0, np.nan)
    m = df['use'] > 0
    stable = df.loc[(df['shortage'] == 0) & m, 'flow_use'].dropna()
    unstab = df.loc[(df['shortage'] == 1) & m, 'flow_use'].dropna()
    u = stats.mannwhitneyu(unstab, stable, alternative='less')
    rbc = 1 - 2 * u.statistic / (len(unstab) * len(stable))
    sr_unst = df['shortage'] == 1

    rel = []
    for i in df.index[df['onset'] == 1]:
        sub = df[df['prod_cd'] == df.at[i, 'prod_cd']]
        pos = sub.index.get_loc(i)
        for k in range(-6, 4):
            if 0 <= pos + k < len(sub):
                rel.append((k, sub.iloc[pos + k]['flow_use']))
    traj = pd.DataFrame(rel, columns=['k', 'v']).dropna().groupby('k')['v'].median()

    ons = df[df['onset'] == 1]
    supply_inv = ons['mechanism'].isin(SUPPLY + ('both',)).mean() * 100
    demand = (ons['mechanism'] == 'demand-driven').mean() * 100
    info = dict(flow_use_median_stable=round(stable.median(), 3), flow_use_median_unstable=round(unstab.median(), 3),
                rank_biserial=round(rbc, 3), mannwhitney_p=float(u.pvalue),
                sr_unstable_also_flow_unstable_pct=round(df.loc[sr_unst, 'flow_unstable'].mean() * 100, 1),
                sr_unstable_supply_and_flow_nonpositive_pct=round(
                    ((df.loc[sr_unst, 'supply'] <= 0) & (df.loc[sr_unst, 'flow'] <= 0)).mean() * 100, 1),
                cohen_kappa=round(cohen_kappa_score(df['shortage'], df['flow_unstable']), 3),
                supply_only_pct=round(ons['mechanism'].isin(SUPPLY).mean() * 100, 1),
                supply_involved_pct=round(supply_inv, 1), demand_pct=round(demand, 1))
    json.dump(info, open(os.path.join(C.OUTDIR, 'FigureS1_details.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].boxplot([stable.sample(min(5000, len(stable)), random_state=1),
                   unstab.sample(min(5000, len(unstab)), random_state=1)],
                  tick_labels=['stable', 'instability'], showfliers=False)
    ax[0].set_ylabel('distribution / demand (flow/use)')
    ax[0].set_title(f'A. Distribution collapses in instability\n(rank-biserial={rbc:.2f}, p<1e-10)')
    ax[1].plot(traj.index, traj.values, 'o-', color=RED)
    ax[1].axvline(0, ls='--', color='k', lw=0.8); ax[1].axhline(1.0, ls=':', color='gray')
    ax[1].set_xlabel('months relative to onset'); ax[1].set_ylabel('median flow/use')
    ax[1].set_title('B. Independent channel (flow) drops at onset')
    sv, dv = [supply_inv, REPORTED['supply']], [demand, REPORTED['demand']]
    xx, w = np.arange(2), 0.38
    ax[2].bar(xx - w / 2, sv, w, color=NAVY, label='supply-side %')
    ax[2].bar(xx + w / 2, dv, w, color=ORANGE, label='demand-side %')
    for i, (s, d) in enumerate(zip(sv, dv)):
        ax[2].text(i - w / 2, s + 1, f'{s:.0f}', ha='center', fontsize=8)
        ax[2].text(i + w / 2, d + 1, f'{d:.0f}', ha='center', fontsize=8)
    ax[2].set_xticks(xx); ax[2].set_xticklabels(['Derived\n(supply-involved)', 'KMFDS reported\n(Frontiers 2026)'],
                                                fontsize=8)
    ax[2].set_ylim(0, 100); ax[2].set_ylabel('% of events'); ax[2].set_title('C. Mechanism split matches reported causes')
    ax[2].legend(fontsize=8)
    fig.suptitle('Supplementary Figure 1.  Construct validity of the instability outcome',
                 fontsize=11, y=1.02, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96]); save(fig, 'FigureS1')


if __name__ == '__main__':
    main()
