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


def test_make_loaders_prepared_sides_match_built():
    """Hoisting: passing prebuilt TwoBranchPrepData instances must produce
    identical loader datasets (same tensors, same train/val split) as
    building them from the DataFrames."""
    before = make_df([("a", 20), ("b", 20)])
    after = make_df([("a", 20), ("b", 20)])
    plain = make_loaders(before, after, num_workers=0)
    pb = TwoBranchPrepData(before, reachback_length=R)
    pa = TwoBranchPrepData(after, reachback_length=R)
    hoisted = make_loaders(before, after, num_workers=0,
                           prepared_before=pb, prepared_after=pa)
    for (pl, hl) in zip(plain, hoisted):
        assert torch.equal(pl.dataset.tensors[0], hl.dataset.tensors[0])
        assert torch.equal(pl.dataset.tensors[1], hl.dataset.tensors[1])


def test_train_and_dump_accepts_prepared_after(tmp_path):
    """End-to-end: train_and_dump with a hoisted after-prep trains, writes
    both artifacts, and returns loss histories."""
    before = make_df([("a", 120), ("b", 120)])
    after = make_df([("a", 120), ("b", 120)])
    pa = TwoBranchPrepData(after, reachback_length=R)
    model, tr, va = train_and_dump(
        "hoisted", "2024-01-01", before, after, tmp_path, "cpu",
        num_epochs=1, min_rows=10, num_workers=0, prepared_after=pa)
    assert model is not None
    assert len(tr) == 1 and len(va) == 1
    assert (tmp_path / "models" / "hoisted_2024-01-01.pt").exists()
    assert (tmp_path / "residuals" / "hoisted_2024-01-01.pkl").exists()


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


import pickle

from residuals import train_and_dump


def test_train_and_dump_writes_files(tmp_path):
    before = make_df([("a", 20), ("b", 20)])
    after = make_df([("a", 20), ("b", 20)])
    out = train_and_dump(
        group="cat", before="2024-01-05 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path,
        device="cpu", num_epochs=1, suffix="", min_rows=2, num_workers=0,
    )
    model, train_hist, val_hist = out
    assert isinstance(model, torch.nn.Module)
    assert len(train_hist) == len(val_hist) == 1
    pkl_path = tmp_path / "residuals" / "cat_2024-01-05 00:00:00.pkl"
    pt_path = tmp_path / "models" / "cat_2024-01-05 00:00:00.pt"
    assert pkl_path.exists() and pt_path.exists()

    train_r, val_r, before_r, after_r = pickle.loads(pkl_path.read_bytes())
    assert all(isinstance(x, float) for lst in (train_r, val_r, before_r, after_r) for x in lst)
    assert len(before_r) == len(train_r) + len(val_r) == expected_windows(before)
    assert len(after_r) == expected_windows(after)


def test_train_and_dump_skips_small_group(tmp_path, caplog):
    before = make_df([("a", 30)])
    after = make_df([("a", 30)])
    out = train_and_dump(
        group="cat", before="2024-01-05 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path,
        device="cpu", num_epochs=1,
    )
    assert out is None
    assert not list(tmp_path.iterdir())
    assert any("cat" in r.message for r in caplog.records)


def test_residual_pickle_is_plain_floats(tmp_path):
    before = make_df([("a", 20), ("b", 20)])
    after = make_df([("a", 20), ("b", 20)])
    train_and_dump(
        group="dog", before="2024-01-05 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path,
        device="cpu", num_epochs=1, min_rows=2, num_workers=0,
    )
    data = pickle.loads((tmp_path / "residuals" / "dog_2024-01-05 00:00:00.pkl").read_bytes())
    assert isinstance(data, tuple) and len(data) == 4
    assert all(type(x) is float for lst in data for x in lst)


from residuals import split_dates, load_residuals


def test_split_dates_control_dates():
    got = split_dates(pd.Timestamp('2023-10-01'), pd.Timestamp('2024-02-09'))
    assert got[0] == pd.Timestamp('2023-10-01')
    assert list(got) == [pd.Timestamp('2023-10-01'), pd.Timestamp('2023-11-01'),
                         pd.Timestamp('2023-12-01'), pd.Timestamp('2024-01-01')]


def test_split_dates_7d_split1a_style():
    got = split_dates(pd.Timestamp('2023-10-01'), pd.Timestamp('2024-02-09'), freq='7D')[:4][1:]
    assert got[0] == pd.Timestamp('2023-10-08')  # slicing stays in the caller


def test_load_residuals_roundtrip(tmp_path):
    before = make_df([("a", 20), ("b", 20)])
    after = make_df([("a", 20), ("b", 20)])
    train_and_dump(
        group="cat", before="2024-01-05 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path,
        device="cpu", num_epochs=1, min_rows=2, num_workers=0,
    )
    out = load_residuals(["cat"], ["2024-01-05 00:00:00"], tmp_path)
    got = out["cat"]["2024-01-05 00:00:00"]
    expected = pickle.loads((tmp_path / "residuals" / "cat_2024-01-05 00:00:00.pkl").read_bytes())
    assert len(got) == 4 and all(a == b for a, b in zip(got, expected))


def test_load_residuals_missing_warns_and_empty(tmp_path, caplog):
    out = load_residuals(["cat"], ["2024-01-05 00:00:00"], tmp_path / "nope")
    assert out["cat"]["2024-01-05 00:00:00"] == ()
    assert any("MISSING" in r.message and "cat" in r.message for r in caplog.records)


def test_load_residuals_corrupt_file(tmp_path, caplog):
    d = tmp_path / "r"
    d.mkdir()
    (d / "cat_2024-01-05 00:00:00.pkl").write_bytes(b"garbage-not-a-pickle")
    out = load_residuals(["cat"], ["2024-01-05 00:00:00"], d)
    assert out["cat"]["2024-01-05 00:00:00"] == ()
    assert any("MISSING" in r.message for r in caplog.records)


from residuals import count_usable_samples


def test_count_usable_samples_counts_windows():
    df = make_df([("a", 20)])
    assert count_usable_samples(df) == 20 - R  # one window per position


def test_count_usable_samples_zero_when_histories_shorter_than_reachback():
    # tradwife pathology: 42 raw rows, but no user reaches REACHBACK posts
    df = make_df([("a", 14), ("b", 14), ("c", 14)])
    assert len(df) == 42
    assert count_usable_samples(df) == 0


def test_count_usable_samples_zero_when_all_windows_nan():
    # rows pass a raw-count guard but every window carries a NaN feature
    df = make_df([("a", 25), ("b", 25)])
    df["rolling_likes"] = np.nan
    assert len(df) == 50
    assert count_usable_samples(df) == 0
    assert count_usable_samples(df) == expected_windows(df)


def test_count_usable_samples_matches_get_dataset_with_partial_nan():
    df = make_df([("a", 30), ("b", 20)])
    df.loc[df["username"] == "b", "rolling_likes"] = np.nan
    assert count_usable_samples(df) == expected_windows(df)


def test_train_and_dump_skips_rows_but_no_usable_windows(tmp_path, caplog):
    # regression for the torch.cat([]) crash: 50 raw rows (>= min_rows=30)
    # but every window is NaN-poisoned -> zero usable samples on both sides
    before = make_df([("a", 25), ("b", 25)])
    after = make_df([("a", 25), ("b", 25)])
    before["rolling_likes"] = np.nan
    after["rolling_likes"] = np.nan
    out = train_and_dump(
        group="tradwife", before="2024-07-01 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path, device="cpu", num_epochs=1,
        min_rows=30, num_workers=0,
    )
    assert out is None
    assert any("tradwife" in r.message for r in caplog.records)
    assert not list(tmp_path.iterdir())


def test_train_and_dump_skip_removes_stale_artifacts(tmp_path):
    # a skipped cell must not leave old residuals behind: load_residuals
    # would silently read them instead of reporting MISSING
    before = make_df([("a", 14), ("b", 14)])  # 28 raw rows, 0 windows
    after = make_df([("a", 14), ("b", 14)])
    stale_pkl = tmp_path / "residuals" / "cat_2024-01-05 00:00:00.pkl"
    stale_pt = tmp_path / "models" / "cat_2024-01-05 00:00:00.pt"
    stale_pkl.parent.mkdir(parents=True)
    stale_pt.parent.mkdir(parents=True)
    stale_pkl.write_bytes(b"stale")
    stale_pt.write_bytes(b"stale")
    out = train_and_dump(
        group="cat", before="2024-01-05 00:00:00",
        data_before_group=before, data_after_group=after,
        DATA_DIR=tmp_path, device="cpu", num_epochs=1,
        min_rows=2, num_workers=0,
    )
    assert out is None
    assert not stale_pkl.exists() and not stale_pt.exists()
