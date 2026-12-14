import pickle
from math import log1p

import pandas as pd
import pytest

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


def make_timedelta_df():
    # rows already sorted by post time within each user, users interleaved
    rows = [
        {"username": "a", "post_times": pd.Timestamp("2024-01-01 10:00:00")},
        {"username": "a", "post_times": pd.Timestamp("2024-01-02 12:00:00")},  # 26h gap
        {"username": "a", "post_times": pd.Timestamp("2024-01-02 15:30:00")},  # 3.5h gap
        {"username": "b", "post_times": pd.Timestamp("2024-01-01 23:00:00")},
        {"username": "b", "post_times": pd.Timestamp("2024-01-03 00:30:00")},  # 25.5h gap
    ]
    return pd.DataFrame(rows)


def test_add_timedelta_does_not_wrap_at_24_hours():
    # the stored pickle column used .dt.components.hours, which wraps gaps
    # >= 24h (a 26h gap looked like 2h); values must be log1p of true hours
    df = data_io.add_timedelta(make_timedelta_df())
    a = df[df["username"] == "a"]["timedelta"].tolist()
    assert a == pytest.approx([-1.0, log1p(26), log1p(3.5)])


def test_add_timedelta_first_post_per_user_is_minus_one():
    df = data_io.add_timedelta(make_timedelta_df())
    assert df.groupby("username")["timedelta"].first().tolist() == [-1.0, -1.0]


def test_add_timedelta_does_not_leak_across_users():
    df = data_io.add_timedelta(make_timedelta_df())
    b = df[df["username"] == "b"]["timedelta"].tolist()
    assert b == pytest.approx([-1.0, log1p(25.5)])


def test_load_df_bypost_drops_nonpositive_likes(tmp_path):
    # likes <= 0 makes the log(likes+1) target -inf/0 and corrupts training
    # (NaN loss); the intended query('likes > 0') filter was dead code
    df = pd.DataFrame(
        {
            "username": ["a", "a", "a", "b"],
            "post_times": pd.to_datetime([
                "2024-02-01 10:00:00",
                "2024-02-02 12:00:00",
                "2024-02-02 15:30:00",
                "2024-02-03 09:00:00",
            ]),
            "date": pd.to_datetime([
                "2024-02-01", "2024-02-02", "2024-02-02", "2024-02-03",
            ]),
            "likes": [100, -1, 0, 50],
            "group": ["x", "x", "x", "y"],
        }
    )
    collected = tmp_path / "collected"
    collected.mkdir()
    with open(collected / "df_bypost_all.pkl", "wb") as f:
        pickle.dump(df, f)

    out = data_io.load_df_bypost(tmp_path)
    assert out["likes"].tolist() == [100, 50]


def test_load_df_bypost_ignores_stored_timedelta(tmp_path):
    # stored timedelta is garbage (wrapped / wrong); load_df_bypost must
    # recompute it from post_times instead of trusting the pickle column
    df = pd.DataFrame(
        {
            "username": ["a", "a"],
            "post_times": [
                pd.Timestamp("2024-02-01 10:00:00"),
                pd.Timestamp("2024-02-02 12:00:00"),  # 26h gap
            ],
            "date": [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")],
            "likes": [5, 10],
            "group": ["x", "x"],
            "timedelta": [99.0, 2.0],
        }
    )
    collected = tmp_path / "collected"
    collected.mkdir()
    with open(collected / "df_bypost_all.pkl", "wb") as f:
        pickle.dump(df, f)

    out = data_io.load_df_bypost(tmp_path)
    assert out["timedelta"].tolist() == pytest.approx([-1.0, log1p(26)])
