import pandas as pd

import data_io


def make_df():
    rows = []
    # User a: 20 posts inside the after window (2024-08-01 .. 2024-11-01)
    for i in range(20):
        rows.append({"username": "a", "date": pd.Timestamp("2024-08-01") + pd.Timedelta(days=i), "group": "x"})
    # User b: 10 posts in the after window (fewer than REACHBACK=14)
    for i in range(10):
        rows.append({"username": "b", "date": pd.Timestamp("2024-09-01") + pd.Timedelta(days=i), "group": "x"})
    # Before window rows (2024-02-01 < date < 2024-07-01)
    rows.append({"username": "a", "date": pd.Timestamp("2024-03-01"), "group": "x"})
    rows.append({"username": "b", "date": pd.Timestamp("2024-06-01"), "group": "x"})
    # Outside both windows — must be dropped
    rows.append({"username": "a", "date": pd.Timestamp("2024-07-15"), "group": "x"})
    return pd.DataFrame(rows)


def test_get_control_split_keeps_all_columns():
    # pandas 3.x groupby.apply drops the grouping column; data_after must keep it.
    data_before, data_after = data_io.get_control_split(make_df())
    assert "username" in data_after.columns
    assert "username" in data_before.columns


def test_get_control_split_drops_first_reachback_rows_per_user():
    _, data_after = data_io.get_control_split(make_df())
    a_rows = data_after[data_after["username"] == "a"]
    b_rows = data_after[data_after["username"] == "b"]
    assert len(a_rows) == 20 - 14  # first 14 dropped per user
    assert len(b_rows) == 0        # fewer than REACHBACK rows -> user contributes nothing


def test_get_control_split_window_bounds():
    data_before, data_after = data_io.get_control_split(make_df())
    assert len(data_before) == 2  # the two before-window rows only
    assert all(data_after["date"] >= pd.Timestamp("2024-08-01"))
    assert all(data_after["date"] <= pd.Timestamp("2024-11-01"))
