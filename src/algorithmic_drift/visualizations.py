"""Visualization helpers for residual analysis.

Port of the plotting cells from the old ``residual_analysis.ipynb`` (truncated
May 2025); see git ``e6a5a96`` for the original code. Pure functions only:
t-test tables and figure builders. No file I/O, no model loading — residuals
are plain float lists as returned by ``residuals.load_residuals``.
"""

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from variables import group_order, group_titles


def _safe_ttest(before_vals, after_vals):
    """t-test that never raises; returns (nan, nan) for empty/degenerate input."""
    try:
        if len(before_vals) == 0 or len(after_vals) == 0:
            return np.nan, np.nan
        result = ttest_ind(before_vals, after_vals)
        return result.statistic, result.pvalue
    except Exception:
        return np.nan, np.nan


def ttest_table_control(residuals, data_before, data_after, n_groups):
    """Per-group t-test table for the control split.

    residuals: {group: (train, val, before, after)} for one before-date.
    data_before/data_after: post DataFrames with 'group' and 'log_likes'.
    Returns DataFrame [group, tstat, pval, residual, signif] with two rows
    per group (residual=True: cell[2] vs cell[3]; residual=False: log-likes
    baseline). signif = (pval * n_groups) < 0.05 (Bonferroni).
    """
    rows = []
    for group, cell in residuals.items():
        if cell:
            t_res, p_res = _safe_ttest(cell[2], cell[3])
        else:
            t_res, p_res = np.nan, np.nan
        ll_before = data_before[data_before['group'] == group]['log_likes']
        ll_after = data_after[data_after['group'] == group]['log_likes']
        t_ll, p_ll = _safe_ttest(ll_before, ll_after)
        rows.append({'group': group, 'tstat': t_res, 'pval': p_res, 'residual': True})
        rows.append({'group': group, 'tstat': t_ll, 'pval': p_ll, 'residual': False})
    df = pd.DataFrame(rows, columns=['group', 'tstat', 'pval', 'residual'])
    df['signif'] = (df['pval'] * n_groups) < 0.05
    return df


def ttest_table_by_before(residuals, df, policy_date, n_groups):
    """Per-(group, before) t-test table for a split with varying before-dates.

    residuals: {group: {before: (train, val, before, after)}}; before keys are
    the string dates used in the pickle filenames.
    df: post DataFrame with 'date', 'group', 'log_likes'.
    Log-likes windows: before = date < before-date, after = date >= policy_date
    (the old notebook's split2 baseline). signif = (pval * n_groups) < 0.05.
    """
    policy_date = pd.Timestamp(policy_date)
    rows = []
    for group, by_before in residuals.items():
        group_posts = df[df['group'] == group]
        after_ll = group_posts[group_posts['date'] >= policy_date]['log_likes']
        for before, cell in by_before.items():
            if cell:
                t_res, p_res = _safe_ttest(cell[2], cell[3])
            else:
                t_res, p_res = np.nan, np.nan
            before_ts = pd.Timestamp(before)
            before_ll = group_posts[group_posts['date'] < before_ts]['log_likes']
            t_ll, p_ll = _safe_ttest(before_ll, after_ll)
            rows.append({'group': group, 'before': before, 'tstat': t_res,
                         'pval': p_res, 'residual': True})
            rows.append({'group': group, 'before': before, 'tstat': t_ll,
                         'pval': p_ll, 'residual': False})
    out = pd.DataFrame(rows, columns=['group', 'before', 'tstat', 'pval', 'residual'])
    out['signif'] = (out['pval'] * n_groups) < 0.05
    return out


def plot_control_figure(df_ttest, residuals):
    """Control-split figure: t-stat bars (left) + before/after residual histograms (right).

    Faithful port of old cell 8. df_ttest comes from ttest_table_control;
    residuals is {group: (train, val, before, after)} for the single control
    before-date. Groups with no residual data get a 'not enough data' panel.
    Returns a matplotlib Figure; saving is the caller's job.
    """
    fig = plt.figure(figsize=(10, 4))
    subfigs = fig.subfigures(1, 2, width_ratios=[1, 3], wspace=-0.1)

    # ---- right: 3x5 before/after histogram grid ----
    axL = subfigs[1].subplots(3, 5, sharey=True, sharex=True)
    plt.subplots_adjust(wspace=0, hspace=0)
    for i, (ax, group) in enumerate(zip(axL.flat, group_order)):
        ax.set_xlim([-12, 12])
        cell = residuals.get(group)
        if cell:
            ax.hist(cell[2], alpha=0.5, density=True, label='Before',
                    bins=np.arange(-10.5, 10.5, 1))
            ax.hist(cell[3], alpha=0.5, density=True, label='After',
                    bins=np.arange(-10.5, 10.5, 1))
            ax.vlines(0, 0, 0.41, colors='black', alpha=0.25, linestyles='dashed')
        else:
            ax.text(0.5, 0.5, 'not enough data', ha='center', va='center',
                    transform=ax.transAxes, color='darkgrey')
        ax.text(0.5, 0.75, group_titles[group], ha='center', va='center',
                transform=ax.transAxes)
        ax.set_ylim([0, 0.47])
        if i == len(group_order) - 2:
            ax.legend(loc='lower right', bbox_to_anchor=(2.9, 0.3))
        if i % 5 != 0:
            ax.yaxis.set_visible(False)
        if i == 9:
            ax.xaxis.set_visible(False)
    axL.flat[-1].remove()
    subfigs[1].supxlabel('Residuals (log likes)', y=-0.02)
    subfigs[1].supylabel('Density', x=0.055)

    # ---- left: residual t-stat bars with log-likes reference lines ----
    res_rows = df_ttest[df_ttest['residual']].set_index('group')
    ll_rows = df_ttest[~df_ttest['residual']].set_index('group')
    order = [g for g in group_order[::-1]
             if g in res_rows.index and pd.notna(res_rows.loc[g, 'tstat'])]
    res_rows = res_rows.loc[order]
    ll_rows = ll_rows.reindex(order)
    y = np.arange(len(order))

    axR = subfigs[0].subplots(1, 1)
    axR.barh(y, res_rows['tstat'].values, alpha=0.5)
    signif_mask = res_rows['signif'].values
    if signif_mask.any():
        axR.barh(y[signif_mask], res_rows['tstat'].values[signif_mask],
                 color='tab:blue', zorder=2)

    # log-likes reference lines: dashed = raw, solid = significant-only
    ll_t = ll_rows['tstat'].values
    ok = ~np.isnan(ll_t)
    axR.hlines(y[ok], xmin=0, xmax=ll_t[ok], color='black', zorder=4,
               alpha=0.5, linestyles='dashed')
    ll_signif = np.where(ll_rows['signif'].values, ll_t, 0.0)
    ok2 = ~np.isnan(ll_signif)
    axR.hlines(y[ok2], xmin=0, xmax=ll_signif[ok2], color='black', zorder=4)

    # fill between to color positive values green and negative values red
    axR.fill_betweenx([-100, 100], -100, 0, color='red', alpha=0.15, zorder=1)
    axR.fill_betweenx([-100, 100], 0, 100, color='green', alpha=0.15, zorder=1)

    axR.set_ylim([-1, len(order)])
    axR.set_xlim([-25, 25])
    axR.grid(zorder=1, alpha=0.5, linestyle='--')
    axR.set_yticks(y, [group_titles.get(g, g) for g in order])
    axR.set_xticks([-20, -10, 0, 10, 20])

    blue_patch = mpatches.Patch(color='tab:blue', label='Residuals')
    black_line = mlines.Line2D([], [], color='black', label='Log likes t-statistic')
    axR.legend(handles=[blue_patch, black_line], labels=['of residuals', 'of log likes'],
               ncols=2, loc='lower center', bbox_to_anchor=(0.5, -0.25))

    subfigs[0].supxlabel('T-Statistic', y=0)
    subfigs[0].supylabel('Group', x=-0.32)
    return fig


def plot_barchart(df_ttest):
    """Grouped t-stat barchart for a split with varying before-dates.

    Faithful port of old cells 15/20. df_ttest comes from
    ttest_table_by_before. Bar width adapts to the number of before-dates
    (0.8 / len(befores); 0.2 for the old 4-before split1). The x-axis shows
    only groups present in df_ttest, in group_order order. Returns a
    matplotlib Figure; saving is the caller's job.
    """
    import seaborn as sns

    df_ttest = df_ttest[df_ttest['group'].isin(group_order)]
    befores = sorted(df_ttest['before'].unique())
    groups = [g for g in group_order if g in set(df_ttest['group'])]
    gpos = {g: i for i, g in enumerate(groups)}
    x = np.arange(len(groups))
    width = 0.8 / len(befores)
    colors = sns.color_palette('mako', len(befores) + 1)[1:]

    # '%b %Y' labels stay faithful to the old monthly-split figures; weekly
    # befores within one month would collide, so fall back to shorter/longer
    # formats until the labels are distinct.
    for fmt in ('%b %Y', '%d %b', '%Y-%m-%d'):
        labels = [pd.Timestamp(b).strftime(fmt) for b in befores]
        if len(set(labels)) == len(befores):
            break

    fig, ax = plt.subplots(layout='constrained', figsize=(8, 4))
    for multiplier, (color, before) in enumerate(zip(colors, befores)):
        offset = width * multiplier
        df_before = df_ttest[(df_ttest['before'] == before) & df_ttest['tstat'].notna()]
        df_ll = df_before[~df_before['residual']]
        df_res = df_before[df_before['residual']]

        # log-likes reference lines: dashed = raw, solid = significant-only
        ll_x = df_ll['group'].map(gpos).values + offset
        ax.vlines(ll_x, ymin=0, ymax=df_ll['tstat'].values, color='black',
                  alpha=0.25, zorder=4, linestyles='dashed')
        ll_signif = np.where(df_ll['signif'].values, df_ll['tstat'].values, 0.0)
        ax.vlines(ll_x, ymin=0, ymax=ll_signif, color='black', zorder=4)

        # residual bars: solid base, white-hatch overlay, significant overlay
        res_x = df_res['group'].map(gpos).values + offset
        ax.bar(res_x, df_res['tstat'].values, width, color=color, alpha=0.75, zorder=3)
        ax.bar(res_x, df_res['tstat'].values, width, edgecolor='white', color='white',
               hatch='////', alpha=0.5, hatch_linewidth=0.8, zorder=3, linewidth=0)
        res_signif = np.where(df_res['signif'].values, df_res['tstat'].values, 0.0)
        ax.bar(res_x, res_signif, width, color=color, zorder=3, label=labels[multiplier])

    ax.fill_betweenx([-100, 0], -100, 100, color='red', alpha=0.15, zorder=1)
    ax.fill_betweenx([0, 100], -100, 100, color='green', alpha=0.15, zorder=1)

    ax.set_xticks(x + width, [group_titles[g] for g in groups], rotation=45)
    ax.set_ylim(-25, 25)
    ax.set_xlim([-0.5, len(groups)])

    # separate legend for significant/insignificant
    black_patch = mpatches.Patch(color='black', label='Significant')
    white_patch = mpatches.Patch(color='black', label='Insignificant', alpha=0.5)
    white_patch.update({'hatch': '////', 'edgecolor': 'white', 'linewidth': 0.8})
    handles, labels = ax.get_legend_handles_labels()
    l1 = ax.legend(handles, labels, loc=3)
    l2 = ax.legend(handles=[black_patch, white_patch],
                   labels=['Significant', 'Insignificant'], loc=3,
                   bbox_to_anchor=(0.165, 0))
    ax.add_artist(l1)
    ax.add_artist(l2)

    ax.grid(alpha=0.5, linestyle='--', zorder=0)
    ax.set_xlabel('Group')
    ax.set_ylabel('T-Statistic')
    return fig