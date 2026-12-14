"""Characterization tests pinning TwoBranchPrepData semantics exactly.

These tests describe the CURRENT (pre-vectorization) behavior and must pass
against it; they are the safety net for the vectorization refactor in
docs/superpowers/plans/2026-12-14-pipeline-speedup.md. A naive reference
implementation (the old per-user loop) is compared sample-by-sample against
the class on randomized frames with NaN features, interleaved users, and
users shorter than the reachback window.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from models import TwoBranchPrepData

TIME_COLS = ["hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos"]
HIST_COLS = ["rolling_likes", "timedelta", "deriv1", "deriv2"]


def reference_samples(df, reachback_length):
    """The old implementation, verbatim in spirit: per-user loop, pandas iloc,
    then get_dataset's NaN skip. Independent of TwoBranchPrepData internals."""
    samples = []
    for _, user_df in df.groupby("username", sort=False):
        for i in range(len(user_df) - reachback_length):
            seq = user_df.iloc[i:i + reachback_length]
            target = np.log(user_df.iloc[i + reachback_length]["likes"] + 1)
            X = torch.cat([
                torch.tensor(np.stack(seq["caption_embedding"].values), dtype=torch.float32),
                torch.tensor(seq[TIME_COLS].values, dtype=torch.float32),
                torch.tensor(seq[HIST_COLS].values, dtype=torch.float32),
            ], dim=1)
            samples.append((X, float(target)))
    return [(X, y) for X, y in samples if not X.isnan().any()]


def make_random_frame(rng, n_users, max_len, p_nan_emb=0.05, p_nan_feat=0.05):
    """Interleaved users (a,b,a,b,...), random lengths, NaNs sprinkled in
    embeddings and in time/historical features."""
    usernames = [f"u{i}" for i in range(n_users)]
    lengths = rng.integers(1, max_len + 1, size=n_users)
    rows = []
    for u, n in zip(usernames, lengths):
        for _ in range(n):
            emb = rng.normal(size=384).astype(np.float64)
            if rng.random() < p_nan_emb:
                emb[rng.integers(0, 384)] = np.nan
            row = {
                "username": u,
                "caption_embedding": emb,
                "likes": int(rng.integers(1, 1000)),
            }
            for c in TIME_COLS + HIST_COLS:
                v = float(rng.normal())
                if rng.random() < p_nan_feat:
                    v = np.nan
                row[c] = v
            rows.append(row)
    # interleave: round-robin across users so user rows are NOT contiguous
    df = pd.DataFrame(rows)
    by_user = {u: g.reset_index(drop=True) for u, g in df.groupby("username", sort=False)}
    interleaved = []
    i = 0
    while True:
        added = False
        for u in usernames:
            g = by_user[u]
            if i < len(g):
                interleaved.append(g.iloc[i])
                added = True
        if not added:
            break
        i += 1
    return pd.DataFrame(interleaved).reset_index(drop=True)


def test_parity_random_frames():
    rng = np.random.default_rng(7)
    for trial in range(6):
        df = make_random_frame(rng, n_users=int(rng.integers(2, 6)), max_len=int(rng.integers(3, 20)))
        reachback = 3
        expected = reference_samples(df, reachback)
        prep = TwoBranchPrepData(df, reachback_length=reachback)
        got = [(X, float(y)) for X, y in prep.get_dataset()]
        assert len(got) == len(expected), f"trial {trial}: {len(got)} != {len(expected)}"
        for j, ((Xg, yg), (Xe, ye)) in enumerate(zip(got, expected)):
            assert Xg.shape == Xe.shape, f"trial {trial} sample {j}: shape {Xg.shape} != {Xe.shape}"
            torch.testing.assert_close(Xg, Xe, rtol=1e-6, atol=1e-6)
            assert yg == pytest.approx(ye, rel=1e-6, abs=1e-6), f"trial {trial} sample {j}: target"


def test_parity_all_nan_frame_yields_nothing():
    df = make_random_frame(np.random.default_rng(1), n_users=2, max_len=8, p_nan_emb=1.0)
    prep = TwoBranchPrepData(df, reachback_length=3)
    assert list(prep.get_dataset()) == []


def test_parity_users_shorter_than_reachback():
    df = make_random_frame(np.random.default_rng(2), n_users=3, max_len=2)
    prep = TwoBranchPrepData(df, reachback_length=5)
    assert list(prep.get_dataset()) == []
    assert reference_samples(df, 5) == []


def test_sample_feature_layout():
    """Pin the exact feature layout the model consumes: [text(384), time(6),
    hist(4)] per timestep, windows sliced in row order, target = log(likes+1)
    of the row right after the window."""
    n = 16
    rows = []
    for r in range(n):
        rows.append({
            "username": "solo",
            "caption_embedding": np.full(384, float(r)),
            "likes": r + 1,
            "hour_sin": 10.0 * (r + 1), "hour_cos": 20.0 * (r + 1),
            "day_sin": 30.0 * (r + 1), "day_cos": 40.0 * (r + 1),
            "month_sin": 50.0 * (r + 1), "month_cos": 60.0 * (r + 1),
            "rolling_likes": 100.0 * (r + 1), "timedelta": 200.0 * (r + 1),
            "deriv1": 300.0 * (r + 1), "deriv2": 400.0 * (r + 1),
        })
    df = pd.DataFrame(rows)
    prep = TwoBranchPrepData(df, reachback_length=4)
    samples = [(X, float(y)) for X, y in prep.get_dataset()]
    assert len(samples) == n - 4  # 12 windows

    for w, (X, y) in enumerate(samples):
        assert X.shape == (4, 394)
        # text block: rows w..w+3, value = row index
        assert torch.allclose(X[:, :384], torch.tensor([[float(w + k)] * 384 for k in range(4)]))
        # time block columns in fixed order
        for col_off, mult in zip(range(384, 390), [10, 20, 30, 40, 50, 60]):
            expect = torch.tensor([mult * float(w + k + 1) for k in range(4)])
            assert torch.allclose(X[:, col_off], expect)
        # hist block
        for col_off, mult in zip(range(390, 394), [100, 200, 300, 400]):
            expect = torch.tensor([mult * float(w + k + 1) for k in range(4)])
            assert torch.allclose(X[:, col_off], expect)
        # target: log(likes+1) at row w+4
        assert y == pytest.approx(np.log(w + 4 + 1 + 1), rel=1e-6)