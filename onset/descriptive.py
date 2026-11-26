# -*- coding: utf-8 -*-
"""Cohort characteristics, epidemiology, and the persistence trap (Table 1, Figures 1 and 2).

All quantities are model-free and computed on the descriptive cohort: every product restricted to its active span
(first to last month with use > 0), instability defined as SR >= 0.20, onset as a stable-to-unstable transition.
Episodes are maximal runs of unstable months within the active span. An episode is right-censored when it is still
running in the last month of the study period or in the last month of the product's active span, and it has no observed
onset when it is already running in the first month of the active span. Durations among episodes with an observed onset
are summarized by the Kaplan-Meier estimator (median, survival beyond 1, 3 and 6 months, restricted mean to 24 months).
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import config as C
from . import data_prep as D

plt.rcParams.update({'figure.dpi': 140, 'font.size': 10.5, 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.axisbelow': True, 'ps.fonttype': 42, 'pdf.fonttype': 42})
RED, NAVY, ORANGE, GREY, PURPLE, TEAL, BLUE = '#c0392b', '#2c3e50', '#e67e22', '#95a5a6', '#8e44ad', '#16a085', '#3498db'
COVID = (pd.Period('2020-02', 'M'), pd.Period('2022-05', 'M'))     # shaded COVID-19 interval in Figure 1A
ERAS = (pd.Period('2020-03', 'M'), pd.Period('2022-05', 'M'))      # pre-COVID-19 <= 2020-02 < COVID-19 <= 2022-05 < post


def save(fig, stem):
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(C.OUTDIR, f'{stem}.{ext}'), bbox_inches='tight')
    plt.close(fig)


def episode_length(df):
    """Forward run length of the current unstable run at each unstable row (crude length when read at an onset)."""
    df = df.sort_values(['prod_cd', 'period']).reset_index(drop=True)
    dur = np.zeros(len(df), dtype=int)
    sh, pc = df['shortage'].values, df['prod_cd'].values
    for i in range(len(df) - 1, -1, -1):
        if sh[i] == 1:
            dur[i] = dur[i + 1] + 1 if (i + 1 < len(df) and pc[i + 1] == pc[i] and sh[i + 1] == 1) else 1
    df['episode_dur'] = dur
    return df


def episodes(df):
    """One row per episode: duration, observed onset, and censoring type."""
    df = df.sort_values(['prod_cd', 'period']).reset_index(drop=True)
    study_end = df['period'].max()
    rows = []
    for pcd, g in df.groupby('prod_cd', sort=False):
        sh, per = g['shortage'].values, g['period'].values
        i = 0
        while i < len(g):
            if sh[i] == 1:
                j = i
                while j + 1 < len(g) and sh[j + 1] == 1:
                    j += 1
                last = j == len(g) - 1
                rows.append(dict(prod_cd=pcd, duration=j - i + 1, observed_onset=i > 0,
                                 censored=last, censor_type=('study end' if per[j] == study_end else 'active-span end')
                                 if last else ''))
                i = j + 1
            else:
                i += 1
    return pd.DataFrame(rows)


def kaplan_meier(t, event):
    """Kaplan-Meier survival at integer months 0..max(t); S[m] = P(duration > m)."""
    t, event = np.asarray(t), np.asarray(event, bool)
    s, out = 1.0, [1.0]
    for m in range(1, int(t.max()) + 1):
        at_risk = (t >= m).sum()
        d = ((t == m) & event).sum()
        s *= 1 - d / at_risk if at_risk else 1
        out.append(s)
    return np.array(out)


def table1(df):
    ep = episodes(df)
    obs = ep[ep.observed_onset]
    S = kaplan_meier(obs.duration, ~obs.censored)
    S24 = np.concatenate([S, np.full(max(0, 25 - len(S)), S[-1])])[:25]
    km_median = int(np.argmax(S <= 0.5)) if (S <= 0.5).any() else np.nan
    d = df.sort_values(['prod_cd', 'period'])
    nxt = d.groupby('prod_cd')['shortage'].shift(-1)
    prv = d.groupby('prod_cd')['shortage'].shift(1)
    unst_obs = (d['shortage'] == 1) & prv.notna()
    cont = int((unst_obs & (prv == 1)).sum())
    prod = df.groupby('prod_cd').agg(short_frac=('shortage', 'mean'), n_onset=('onset', 'sum'))
    tax = np.select([(prod.n_onset == 0) & (prod.short_frac == 0), prod.short_frac >= 0.5, prod.n_onset >= 2],
                    ['never', 'chronic', 'recurrent'], 'sporadic')
    tax = pd.Series(tax).value_counts()
    n_prod = len(prod)
    vals = {
        'Study period': f"{df['period'].min()} to {df['period'].max()}",
        'Products (active-span)': f'{n_prod:,}',
        'Product-months': f'{len(df):,}',
        'Instability-month prevalence': f"{df['shortage'].mean() * 100:.1f}%",
        'New-onset events': f"{int(df['onset'].sum()):,}",
        'At-risk product-months': f"{int(df['at_risk'].sum()):,}",
        'Onset rate among at-risk months': f"{df['onset'].sum() / df['at_risk'].sum() * 100:.2f}%",
        'Instability episodes (total / ended / right-censored)':
            f"{len(ep):,} / {int((~ep.censored).sum()):,} / {int(ep.censored.sum()):,}",
        'Episode duration among episodes with observed onset, months (Kaplan-Meier median / restricted mean to 24 months)':
            f"{km_median} / {S24[:24].sum():.1f}",
    }
    for k in ['never', 'sporadic', 'recurrent', 'chronic']:
        label = {'never': 'Products never unstable', 'sporadic': 'Products sporadic (1 onset)',
                 'recurrent': 'Products recurrent (>=2 onsets)', 'chronic': 'Products chronic (>=50% months)'}[k]
        vals[label] = f'{tax.get(k, 0):,} ({tax.get(k, 0) / n_prod * 100:.0f}%)'
    vals['Persistence trap: P(unstable at t+1 | stable at t)'] = f"{nxt[(d['shortage'] == 0) & nxt.notna()].mean():.3f}"
    vals['Persistence trap: P(unstable at t+1 | unstable at t)'] = f"{nxt[(d['shortage'] == 1) & nxt.notna()].mean():.3f}"
    vals[f'Share of instability-months with an observed preceding month that are continuations '
         f'({cont:,} of {int(unst_obs.sum()):,})'] = f'{cont / unst_obs.sum() * 100:.0f}%'
    t1 = pd.DataFrame(list(vals.items()), columns=['Characteristic', 'Value'])
    info = dict(episodes=len(ep), ended=int((~ep.censored).sum()), censored=int(ep.censored.sum()),
                censored_study_end=int((ep.censor_type == 'study end').sum()),
                censored_active_span_end=int((ep.censor_type == 'active-span end').sum()),
                no_observed_onset=int((~ep.observed_onset).sum()), observed_onset=len(obs),
                observed_onset_censored=int(obs.censored.sum()), km_median=km_median,
                km_beyond_1_3_6=[round(float(S24[m]) * 100, 1) for m in (1, 3, 6)],
                rmst24=round(float(S24[:24].sum()), 2), crude_mean=round(float(obs.duration.mean()), 2))
    return t1, info


def era_rates(df):
    """At-risk onset rate before, during and after the COVID-19 interval."""
    per = df['period']
    era = np.where(per < ERAS[0], 'pre-COVID-19', np.where(per <= ERAS[1], 'COVID-19', 'post-COVID-19'))
    g = df.assign(era=era).groupby('era')
    return (g['onset'].sum() / g['at_risk'].sum() * 100).round(2).to_dict()


def figure1(df):
    df = episode_length(df.copy()); df['ym'] = df['period'].astype(str)
    g = df.groupby('ym')
    monthly = pd.DataFrame({'instability': g['shortage'].mean(),
                            'onset': g['onset'].sum() / g['at_risk'].sum().clip(lower=1)}).reset_index()
    epi = df.loc[df['onset'] == 1, 'episode_dur']
    prod = df.groupby('prod_cd').agg(short_frac=('shortage', 'mean'), n_onset=('onset', 'sum'))
    tax = pd.Series(np.select([(prod.n_onset == 0) & (prod.short_frac == 0), prod.short_frac >= 0.5,
                               prod.n_onset >= 2], ['never', 'chronic', 'recurrent'], 'sporadic')).value_counts()
    moy = df['period'].dt.month
    seas = df.loc[df['onset'] == 1].groupby(moy[df['onset'] == 1]).size().reindex(range(1, 13)) / \
        df.groupby(moy)['at_risk'].sum().reindex(range(1, 13))

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    x = pd.PeriodIndex(monthly['ym'], freq='M').to_timestamp()
    ax[0, 0].plot(x, monthly['instability'] * 100, color=RED, label='instability prevalence')
    ax[0, 0].plot(x, monthly['onset'] * 100, color=NAVY, label='onset rate (at-risk)')
    ax[0, 0].axvspan(COVID[0].to_timestamp(), COVID[1].to_timestamp(), color='gray', alpha=0.12)
    ax[0, 0].set_ylabel('%'); ax[0, 0].legend(fontsize=8); ax[0, 0].set_title('A. Monthly instability & onset rates')
    ax[0, 1].hist(epi.clip(upper=24), bins=range(1, 26), color=ORANGE, edgecolor='w')
    ax[0, 1].set_xlabel('episode length (months, capped 24)'); ax[0, 1].set_ylabel('onsets')
    ax[0, 1].set_title(f'B. Instability episode length (median={epi.median():.0f})')
    tx = tax.reindex(['never', 'sporadic', 'recurrent', 'chronic']).dropna()
    ax[1, 0].bar(tx.index, tx.values, color=[GREY, BLUE, PURPLE, RED][:len(tx)])
    for i, v in enumerate(tx.values):
        ax[1, 0].text(i, v, f'{v}\n({v / tx.sum() * 100:.0f}%)', ha='center', va='bottom', fontsize=8)
    ax[1, 0].set_title('C. Product instability taxonomy'); ax[1, 0].set_ylabel('products')
    ax[1, 1].bar(range(1, 13), seas.values * 100, color=TEAL)
    ax[1, 1].set_xticks(range(1, 13)); ax[1, 1].set_xlabel('calendar month')
    ax[1, 1].set_ylabel('onset rate (%)'); ax[1, 1].set_title('D. Onset seasonality')
    fig.tight_layout(); save(fig, 'Figure1')


def figure2(df):
    d = df.sort_values(['prod_cd', 'period']).reset_index(drop=True)
    d['next'] = d.groupby('prod_cd')['shortage'].shift(-1)
    valid = d['next'].notna()
    a_vals = [d.loc[(d['shortage'] == 0) & valid, 'next'].mean() * 100,
              d.loc[(d['shortage'] == 1) & valid, 'next'].mean() * 100]
    sh, pc = d['shortage'].values, d['prod_cd'].values
    streak = np.zeros(len(d), int)
    for i in range(len(d)):
        if sh[i] == 1:
            streak[i] = 1 if (i == 0 or pc[i - 1] != pc[i] or sh[i - 1] == 0) else streak[i - 1] + 1
    b = d[(d['shortage'] == 1) & valid].assign(streak=streak[((d['shortage'] == 1) & valid).values])
    b['bucket'] = np.where(b['streak'] >= 3, '≥3', b['streak'].astype(str))
    br = b.groupby('bucket')['next'].mean() * 100
    b_vals = [br.get('1', np.nan), br.get('2', np.nan), br.get('≥3', np.nan)]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    ax[0].bar(['Stable', 'Unstable'], a_vals, color=[RED, GREY])
    for i, v in enumerate(a_vals):
        ax[0].text(i, v + 1.5, f'{v:.0f}%', ha='center', fontweight='bold')
    ax[0].set_xlabel('Current-month status'); ax[0].set_ylabel('Next-month instability rate (%)'); ax[0].set_ylim(0, 100)
    ax[0].set_title('A', loc='left', fontweight='bold', fontsize=13)
    ax[1].bar(['1', '2', '≥3'], b_vals, color=NAVY)
    for i, v in enumerate(b_vals):
        ax[1].text(i, v + 1.5, f'{v:.0f}%', ha='center', fontweight='bold')
    ax[1].set_xlabel('Months already unstable')
    ax[1].set_title('B', loc='left', fontweight='bold', fontsize=13)
    fig.tight_layout(); save(fig, 'Figure2')
    return dict(stable_to_unstable=round(a_vals[0], 1), unstable_to_unstable=round(a_vals[1], 1),
                by_months_unstable=[round(v, 1) for v in b_vals])


def main():
    df = D.build(active_end='last_use')
    t1, info = table1(df)
    t1.to_csv(os.path.join(C.OUTDIR, 'Table1.csv'), index=False)
    info['era_onset_rate_pct'] = era_rates(df)
    figure1(df)
    info['figure2'] = figure2(df)
    json.dump(info, open(os.path.join(C.OUTDIR, 'Table1_details.json'), 'w'), indent=1)
    print(t1.to_string(index=False)); print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
