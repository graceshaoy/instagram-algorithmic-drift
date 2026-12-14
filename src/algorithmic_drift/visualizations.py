"""Visualization helpers for residual analysis.

Port of the plotting cells from the old ``residual_analysis.ipynb`` (truncated
May 2025); see git ``e6a5a96`` for the original code. Pure functions only:
t-test tables and figure builders. No file I/O, no model loading — residuals
are plain float lists as returned by ``residuals.load_residuals``.
"""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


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