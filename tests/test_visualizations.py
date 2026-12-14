import matplotlib
matplotlib.use("Agg")  # before importing visualizations (imports pyplot)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from variables import group_order, group_titles
from visualizations import ttest_table_control, ttest_table_by_before


def make_cell(before_vals, after_vals):
    """A 4-tuple residual cell as produced by residuals.load_residuals."""
    return ([], [], list(before_vals), list(after_vals))


# --- ttest_table_control ---

def test_ttest_table_control_columns_and_rows():
    residuals = {
        'a': make_cell([1, 2, 3], [4, 5, 6]),
        'b': make_cell([7, 8], [0, 1]),
    }
    data_before = pd.DataFrame({
        'group': ['a', 'a', 'b', 'b'],
        'log_likes': [10.0, 10.5, 20.0, 20.5],
    })
    data_after = pd.DataFrame({
        'group': ['a', 'a', 'b', 'b'],
        'log_likes': [11.0, 11.5, 21.0, 21.5],
    })
    df = ttest_table_control(residuals, data_before, data_after, n_groups=14)
    assert list(df.columns) == ['group', 'tstat', 'pval', 'residual', 'signif']
    assert len(df) == 4
    assert df['signif'].dtype == bool


def test_ttest_table_control_tstat_matches_scipy():
    residuals = {'a': make_cell([1, 2, 3], [4, 5, 6]), 'b': make_cell([7, 8], [0, 1])}
    data_before = pd.DataFrame({
        'group': ['a', 'a', 'b', 'b'],
        'log_likes': [10.0, 10.5, 20.0, 20.5],
    })
    data_after = pd.DataFrame({
        'group': ['a', 'a', 'b', 'b'],
        'log_likes': [11.0, 11.5, 21.0, 21.5],
    })
    df = ttest_table_control(residuals, data_before, data_after, n_groups=14)
    row_res = df[(df['group'] == 'a') & df['residual']].iloc[0]
    assert np.isclose(row_res['tstat'], ttest_ind([1, 2, 3], [4, 5, 6]).statistic)
    row_ll = df[(df['group'] == 'a') & ~df['residual']].iloc[0]
    assert np.isclose(row_ll['tstat'], ttest_ind([10.0, 10.5], [11.0, 11.5]).statistic)


def test_ttest_table_control_bonferroni_uses_n_groups():
    # Constant samples (e.g. [0]*50) have zero variance -> scipy returns
    # statistic=-inf, pvalue=0.0. Use non-degenerate samples only.
    strong_b, strong_a = [0, 0.1] * 25, [10, 10.1] * 25      # p ~ 8e-198
    disc_b, disc_a = [0, 1] * 25, [0.25, 1.25] * 25          # p ~ 0.015
    p_strong = ttest_ind(strong_b, strong_a).pvalue
    p_disc = ttest_ind(disc_b, disc_a).pvalue
    residuals = {'g1': make_cell(strong_b, strong_a), 'g2': make_cell(disc_b, disc_a)}
    db = pd.DataFrame({'group': ['g1', 'g1', 'g2', 'g2'], 'log_likes': [1.0, 1.2, 2.0, 2.2]})
    da = pd.DataFrame({'group': ['g1', 'g1', 'g2', 'g2'], 'log_likes': [5.0, 5.2, 6.0, 6.2]})

    df14 = ttest_table_control(residuals, db, da, n_groups=14)
    df2 = ttest_table_control(residuals, db, da, n_groups=2)

    s14 = df14[(df14['group'] == 'g2') & df14['residual']].iloc[0]['signif']
    s2 = df2[(df2['group'] == 'g2') & df2['residual']].iloc[0]['signif']
    assert s14 == (p_disc * 14 < 0.05)   # False
    assert s2 == (p_disc * 2 < 0.05)     # True

    s14_strong = df14[(df14['group'] == 'g1') & df14['residual']].iloc[0]['signif']
    s2_strong = df2[(df2['group'] == 'g1') & df2['residual']].iloc[0]['signif']
    assert s14_strong == (p_strong * 14 < 0.05)  # True
    assert s2_strong == (p_strong * 2 < 0.05)    # True


def test_ttest_table_control_missing_cell_nan():
    residuals = {'a': (), 'b': make_cell([1, 2], [3, 4])}
    db = pd.DataFrame({'group': ['a', 'a', 'b', 'b'], 'log_likes': [1.0, 1.2, 2.0, 2.2]})
    da = pd.DataFrame({'group': ['a', 'a', 'b', 'b'], 'log_likes': [5.0, 5.2, 6.0, 6.2]})
    df = ttest_table_control(residuals, db, da, n_groups=14)
    row = df[(df['group'] == 'a') & df['residual']].iloc[0]
    assert np.isnan(row['tstat'])
    assert np.isnan(row['pval'])
    row_ll = df[(df['group'] == 'a') & ~df['residual']].iloc[0]
    assert not np.isnan(row_ll['tstat'])  # log-likes row still computed


# --- ttest_table_by_before ---

def _by_before_df():
    return pd.DataFrame({
        'date': pd.to_datetime(['2023-09-15', '2023-10-15', '2023-11-15', '2024-01-15']),
        'group': ['a'] * 4,
        'log_likes': [10.0, 11.0, 12.0, 13.0],
    })


def test_ttest_table_by_before_rows():
    residuals = {'a': {
        '2023-10-01': make_cell([1, 2, 3], [4, 5, 6]),
        '2023-11-01': make_cell([7, 8, 9], [0, 1, 2]),
    }}
    out = ttest_table_by_before(residuals, _by_before_df(),
                                policy_date=pd.to_datetime('2024-02-09'), n_groups=14)
    assert list(out.columns) == ['group', 'before', 'tstat', 'pval', 'residual', 'signif']
    assert len(out) == 4  # 1 group x 2 befores x 2 residual flags
    assert set(out['before']) == {'2023-10-01', '2023-11-01'}


def test_ttest_table_by_before_missing_cell_nan():
    residuals = {'a': {
        '2023-10-01': (),
        '2023-11-01': make_cell([1, 2], [3, 4]),
    }}
    out = ttest_table_by_before(residuals, _by_before_df(),
                                policy_date=pd.to_datetime('2024-02-09'), n_groups=14)
    row = out[(out['before'] == '2023-10-01') & out['residual']].iloc[0]
    assert np.isnan(row['tstat'])
    row2 = out[(out['before'] == '2023-11-01') & out['residual']].iloc[0]
    assert not np.isnan(row2['tstat'])


def test_ttest_table_by_before_ll_window():
    # Poison rows between before-date and policy_date must be excluded from
    # both log-likes windows.
    residuals = {'a': {'2024-01-01': make_cell([1, 2], [3, 4])}}
    dates = ['2023-12-01'] * 3 + ['2024-01-15'] * 2 + ['2024-03-01'] * 3
    df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'group': ['a'] * len(dates),
        'log_likes': [1.0, 2.0, 3.0] + [100.0, 100.0] + [4.0, 5.0, 6.0],
    })
    out = ttest_table_by_before(residuals, df,
                                policy_date=pd.to_datetime('2024-02-09'), n_groups=14)
    row = out[(~out['residual']) & (out['before'] == '2024-01-01')].iloc[0]
    expected = ttest_ind([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]).statistic
    assert np.isclose(row['tstat'], expected)


def test_ttest_table_by_before_empty_after_window_nan():
    # No posts on/after policy_date -> log-likes after-window empty -> NaN row.
    residuals = {'a': {'2024-01-01': make_cell([1, 2], [3, 4])}}
    df = pd.DataFrame({
        'date': pd.to_datetime(['2023-12-01', '2023-12-15']),
        'group': ['a', 'a'],
        'log_likes': [10.0, 11.0],
    })
    out = ttest_table_by_before(residuals, df,
                                policy_date=pd.to_datetime('2024-02-09'), n_groups=14)
    row_ll = out[~out['residual']].iloc[0]
    assert np.isnan(row_ll['tstat'])
    assert np.isnan(row_ll['pval'])
    row_res = out[out['residual']].iloc[0]
    assert not np.isnan(row_res['tstat'])  # residual row still computed


# --- figure builders ---

def _control_table():
    rows = []
    for g in group_order:
        rows.append({'group': g, 'tstat': 5.0, 'pval': 0.001, 'residual': True})
        rows.append({'group': g, 'tstat': 1.0, 'pval': 0.3, 'residual': False})
    df = pd.DataFrame(rows)
    df['signif'] = (df['pval'] * 14) < 0.05
    return df


def test_plot_control_figure_renders():
    from visualizations import plot_control_figure
    residuals = {g: make_cell([1, 2], [3, 4]) for g in group_order}
    fig = plot_control_figure(_control_table(), residuals)
    assert fig is not None
    # 1 bar panel + 15 histogram panels - 1 delaxes'd = 15 axes
    assert len(fig.axes) == 15
    plt.close(fig)


def test_plot_barchart_renders():
    from visualizations import plot_barchart
    befores = ['2023-10-01', '2023-11-01', '2023-12-01', '2024-01-01']
    rows = []
    for g in group_order:
        for b in befores:
            rows.append({'group': g, 'before': b, 'tstat': 5.0, 'pval': 0.001, 'residual': True})
            rows.append({'group': g, 'before': b, 'tstat': 1.0, 'pval': 0.3, 'residual': False})
    df = pd.DataFrame(rows)
    df['signif'] = (df['pval'] * 14) < 0.05
    fig = plot_barchart(df)
    assert fig is not None
    assert len(fig.axes) == 1
    plt.close(fig)


def test_plot_barchart_partial_groups():
    from visualizations import plot_barchart
    befores = ['2023-10-08', '2023-10-15', '2023-10-22']
    groups = ['palestine', 'zionist']  # group_order order
    rows = []
    for g in groups:
        for b in befores:
            rows.append({'group': g, 'before': b, 'tstat': 5.0, 'pval': 0.001, 'residual': True})
            rows.append({'group': g, 'before': b, 'tstat': 1.0, 'pval': 0.3, 'residual': False})
    df = pd.DataFrame(rows)
    df['signif'] = (df['pval'] * 2) < 0.05
    fig = plot_barchart(df)
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == [group_titles[g] for g in groups]
    plt.close(fig)


def test_plot_barchart_weekly_befores_have_distinct_legend_labels():
    # split1a: three weekly befores in one month -> a '%b %Y' legend would
    # show the same label three times; bar labels must distinguish befores.
    from visualizations import plot_barchart
    befores = ['2023-10-08', '2023-10-15', '2023-10-22']
    rows = []
    for g in ['palestine', 'zionist']:
        for b in befores:
            rows.append({'group': g, 'before': b, 'tstat': 5.0, 'pval': 0.001,
                         'residual': True})
    df = pd.DataFrame(rows)
    df['signif'] = (df['pval'] * 2) < 0.05
    fig = plot_barchart(df)
    bar_labels = []
    for artist in fig.axes[0].get_children():
        if isinstance(artist, matplotlib.legend.Legend):
            bar_labels += [t.get_text() for t in artist.get_texts()]
    bar_labels = [t for t in bar_labels if t not in ('Significant', 'Insignificant')]
    assert len(bar_labels) == 3
    assert len(set(bar_labels)) == 3
    plt.close(fig)


def test_plot_control_figure_missing_group_panel():
    from visualizations import plot_control_figure
    # 12 of 14 groups present -> no crash; missing panels show 'not enough data'
    residuals = {g: make_cell([1, 2], [3, 4]) for g in group_order[:12]}
    fig = plot_control_figure(_control_table(), residuals)
    assert len(fig.axes) == 15
    plt.close(fig)