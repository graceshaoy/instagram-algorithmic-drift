"""Ablation: raw vs log1p timedelta feature for TwoBranchLikesPredictor.

Trains the same architecture/seed/split twice on identical data, differing
only in the scale of the 'timedelta' feature, and reports val MSE per epoch.

Usage: .venv/bin/python ablation_timedelta.py [num_users] [num_epochs]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / 'src' / 'algorithmic_drift'))

import data_io
from models import (
    TwoBranchLikesPredictor,
    TwoBranchPrepData,
    df_to_traintest,
    train_model,
)


def make_raw_arm(df):
    """Recover true elapsed hours from log1p timedelta, keeping -1 sentinel."""
    df = df.copy()
    td = df['timedelta']
    df['timedelta'] = np.where(td < 0, -1.0, np.expm1(td))
    return df


def train_arm(df_arm, name, num_epochs):
    torch.manual_seed(0)  # identical init for both arms
    model = TwoBranchLikesPredictor()
    train_loader, val_loader = df_to_traintest(df_arm, TwoBranchPrepData)
    t0 = time.time()
    _, train_hist, val_hist = train_model(
        model, train_loader, val_loader, lr=0.001, num_epochs=num_epochs
    )
    elapsed = time.time() - t0
    print(f'[{name}] train sequences: {len(train_loader.dataset)}, '
          f'val: {len(val_loader.dataset)}', flush=True)
    for i, (tr, va) in enumerate(zip(train_hist, val_hist)):
        print(f'[{name}] epoch {i + 1}: train MSE {tr:.4f} | val MSE {va:.4f}',
              flush=True)
    print(f'[{name}] elapsed {elapsed:.0f}s', flush=True)
    return val_hist


def main():
    num_users = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    num_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    df = data_io.load_df_bypost(Path('data'))
    df_raw = make_raw_arm(df)

    users = sorted(df['username'].unique())
    rng = np.random.RandomState(42)
    sel = rng.choice(users, size=min(num_users, len(users)), replace=False)
    df_sub = df[df['username'].isin(sel)].reset_index(drop=True)
    df_raw_sub = df_raw[df_raw['username'].isin(sel)].reset_index(drop=True)

    print(f'subsample: {len(sel)} users, {len(df_sub)} rows')
    print(f'log arm timedelta: min {df_sub["timedelta"].min():.2f}, '
          f'max {df_sub["timedelta"].max():.2f}')
    print(f'raw arm timedelta: min {df_raw_sub["timedelta"].min():.2f}, '
          f'max {df_raw_sub["timedelta"].max():.2f}', flush=True)

    val_log = train_arm(df_sub, 'log1p', num_epochs)
    val_raw = train_arm(df_raw_sub, 'raw', num_epochs)

    print()
    print(f'final val MSE  log1p: {val_log[-1]:.4f}  raw: {val_raw[-1]:.4f}')


if __name__ == '__main__':
    main()