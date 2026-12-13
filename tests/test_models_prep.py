import numpy as np
import pandas as pd
import pytest

from models import TwoBranchPrepData
from variables import REACHBACK

R = 14  # reachback_length used below; equals REACHBACK
N_PER_USER = 17  # -> N_PER_USER - R = 3 windows per user


def make_df(nan_at=None):
    """Two users, rows interleaved by date. likes for target positions
    (14,15,16 within each user's own sequence): user a -> 14,15,16; user b -> 114,115,116."""
    rows = []
    for seq_pos in range(N_PER_USER):
        for user, likes_off in [("a", 0), ("b", 100)]:
            emb = np.zeros(384, dtype=np.float64)
            if nan_at is not None and (user, seq_pos) == nan_at:
                emb[0] = np.nan
            rows.append({
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=2 * len(rows)),
                "username": user,
                "likes": seq_pos + likes_off,
                "caption_embedding": emb,
                "hour_sin": float(seq_pos), "hour_cos": 0.0,
                "day_sin": 0.0, "day_cos": 0.0,
                "month_sin": 0.0, "month_cos": 0.0,
                "rolling_likes": float(seq_pos), "timedelta": 1.0,
                "deriv1": 0.0, "deriv2": 0.0,
            })
    return pd.DataFrame(rows)


def targets_of(df):
    prep = TwoBranchPrepData(df, reachback_length=R)
    return [float(t) for _, t in prep.get_dataset()]


def expected(user_likes):
    return [float(np.log(l + 1)) for l in user_likes]


def test_targets_match_own_user():
    assert sorted(targets_of(make_df())) == sorted(
        expected([14, 15, 16]) + expected([114, 115, 116])
    )


def test_window_count():
    assert len(targets_of(make_df())) == (N_PER_USER - R) * 2


def test_interleaved_order():
    got = targets_of(make_df())
    assert got == expected([14, 15, 16]) + expected([114, 115, 116])


def test_nan_row_skips_only_touching_windows():
    # NaN embedding on user b's 16th row (seq_pos 15): only window i=2 covers it
    got = targets_of(make_df(nan_at=("b", 15)))
    assert sorted(got) == sorted(expected([14, 15, 16]) + expected([114, 115]))
