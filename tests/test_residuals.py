import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models import TwoBranchPrepData
from residuals import make_loaders, get_residuals
from variables import REACHBACK

R = REACHBACK  # 14


def make_df(users_rows):
    """users_rows: list of (username, n_rows). Rows interleaved by date."""
    rows = []
    max_n = max(n for _, n in users_rows)
    for seq_pos in range(max_n):
        for user, n in users_rows:
            if seq_pos >= n:
                continue
            rows.append({
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=2 * len(rows)),
                "username": user,
                "likes": float(seq_pos),
                "caption_embedding": np.zeros(384, dtype=np.float64),
                "hour_sin": float(seq_pos), "hour_cos": 0.0,
                "day_sin": 0.0, "day_cos": 0.0,
                "month_sin": 0.0, "month_cos": 0.0,
                "rolling_likes": float(seq_pos), "timedelta": 1.0,
                "deriv1": 0.0, "deriv2": 0.0,
            })
    return pd.DataFrame(rows)


def expected_windows(df):
    return len(list(TwoBranchPrepData(df, reachback_length=R).get_dataset()))


class ZeroModel(nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], 1)


def loader_targets(loader):
    return [float(t) for t in loader.dataset.tensors[1]]


def test_make_loaders_lengths():
    before = make_df([("a", 30), ("b", 30)])
    after = make_df([("a", 20), ("b", 20)])
    train_loader, val_loader, after_loader = make_loaders(
        before, after, num_workers=0)
    assert len(train_loader.dataset) + len(val_loader.dataset) == expected_windows(before)
    assert len(after_loader.dataset) == expected_windows(after)
    assert after_loader.batch_size == 512


def test_get_residuals_matches_targets_with_zero_model():
    before = make_df([("a", 30), ("b", 30)])
    after = make_df([("a", 20), ("b", 20)])
    loaders = make_loaders(before, after, num_workers=0)
    train_r, val_r, before_r, after_r = get_residuals(ZeroModel(), loaders, "cpu")

    assert len(train_r) == len(loaders[0].dataset)
    # zero model: residual == target, compare as multisets per loader
    assert sorted(train_r) == sorted(loader_targets(loaders[0]))
    assert sorted(val_r) == sorted(loader_targets(loaders[1]))
    assert sorted(after_r) == sorted(loader_targets(loaders[2]))
    assert before_r == train_r + val_r
    assert all(isinstance(x, float) for x in train_r + val_r + before_r + after_r)
