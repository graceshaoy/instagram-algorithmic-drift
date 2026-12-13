"""Residual extraction pipeline for the algorithmic drift study.

Replaces the copy-pasted cells in get_residuals.ipynb. All loaders and
residual lists produced here use the fixed TwoBranchPrepData from models.py.
"""

import logging
import os
import pickle
from pathlib import Path

import pandas as pd
import torch

from models import TwoBranchPrepData, df_to_traintest, data_loader, TwoBranchLikesPredictor, train_model
from variables import REACHBACK


def make_loaders(data_before_group, data_after_group, reachback_length=REACHBACK,
                 inference_batch_size=512, num_workers=12):
    """Build (train_loader, val_loader, after_loader) for one (group, before-date) cell.

    The after loader is constructed here so callers hoist it out of before-date
    loops; it does not depend on `before`. Loader order does not affect results:
    residuals are returned as lists and `before = train + val` is a list
    concatenation, not a third forward pass.
    """
    train_loader, val_loader = df_to_traintest(data_before_group, TwoBranchPrepData)
    after_loader = data_loader(
        data_after_group, TwoBranchPrepData,
        reachback_length=reachback_length,
        batch_size=inference_batch_size,
        num_workers=num_workers,
    )
    return train_loader, val_loader, after_loader


def _forward_residuals(model, loader, device):
    """Per-sample residuals (target - prediction) for one loader, as Python floats."""
    parts = []
    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs.to(device))
            residual = targets.to(device).float() - outputs.view(-1)
            parts.append(residual)
    if not parts:
        return []
    return torch.cat(parts).cpu().tolist()


def train_and_dump(group: str, before: str, data_before_group: pd.DataFrame,
                   data_after_group: pd.DataFrame, DATA_DIR: Path,
                   device, num_epochs: int = 20, lr: float = 0.001, suffix: str = '',
                   min_rows: int = 100, num_workers: int = 12):
    """Train one (group, before-date) cell end-to-end and persist its artifacts.

    Order matches the notebook: checkpoint saved *before* the residual pass.
    Returns (model, train_loss_history, val_loss_history), or None (with a
    warning) when either side has fewer than `min_rows` rows — under-sized
    groups are skipped rather than producing fake zeros.
    Pickles contain plain Python floats, so `pickle.load` works on CPU-only
    machines without the old CPU_Unpickler workaround.
    """
    if len(data_before_group) < min_rows or len(data_after_group) < min_rows:
        logging.warning(
            f"skipping {group} at {before}: "
            f"{len(data_before_group)} before-rows / {len(data_after_group)} after-rows "
            f"(min {min_rows})"
        )
        return None

    loaders = make_loaders(data_before_group, data_after_group, num_workers=num_workers)
    os.makedirs(DATA_DIR / "models", exist_ok=True)
    os.makedirs(DATA_DIR / "residuals", exist_ok=True)
    model = TwoBranchLikesPredictor(sbert_dim=384, reachback_length=REACHBACK).to(device)
    model, train_hist, val_hist = train_model(model, loaders[0], loaders[1],
                                              lr=lr, num_epochs=num_epochs)

    torch.save(model.state_dict(), DATA_DIR / "models" / f"{group}_{before}{suffix}.pt")

    model.eval()
    residuals = get_residuals(model, loaders, device)
    with open(DATA_DIR / "residuals" / f"{group}_{before}{suffix}.pkl", 'wb') as f:
        pickle.dump(residuals, f)
    return model, train_hist, val_hist


def split_dates(earliest_before: pd.Timestamp, policy_date: pd.Timestamp, freq: str = '1ME') -> pd.DatetimeIndex:
    """Reproduce the notebook's before_dates for one split (cells 19/33).

    Slicing (split 1a's `[:4]`/`[1:]`) and freq='7D' stay in the caller.
    """
    return pd.date_range(
        start=earliest_before - pd.Timedelta(days=1),
        end=policy_date - pd.Timedelta(days=14),
        freq=freq,
    ) + pd.Timedelta(days=1)


def load_residuals(groups, befores, DATA_DIR: Path, suffix: str = '') -> dict:
    """Load dumped residual pickles into {group: {before: (train, val, before, after)}}.

    A missing or corrupt pickle logs a MISSING warning and stores `()` —
    never the old `[[0],[0],[0],[0]]` fake zeros. Plain pickle.load suffices
    because dump stores Python floats (CPU-portable).
    """
    results = {}
    for group in groups:
        results[group] = {}
        for before in befores:
            path = DATA_DIR / "residuals" / f"{group}_{before}{suffix}.pkl"
            try:
                with open(path, 'rb') as f:
                    results[group][before] = pickle.load(f)
            except Exception as e:
                logging.warning(f"MISSING residuals {group} {before}: {e}")
                results[group][before] = ()
    return results


def get_residuals(model, loaders, device):
    """Return (residuals_train, residuals_val, residuals_before, residuals_after).

    `residuals_before` is `residuals_train + residuals_val` (list concat) —
    the 'before' period is exactly the train+val split of the same data, so
    no third forward pass is needed. Values are plain Python floats, which
    makes pickles CPU-portable (no CPU_Unpickler needed downstream).
    """
    train_loader, val_loader, after_loader = loaders
    residuals_train = _forward_residuals(model, train_loader, device)
    residuals_val = _forward_residuals(model, val_loader, device)
    residuals_after = _forward_residuals(model, after_loader, device)
    return residuals_train, residuals_val, residuals_train + residuals_val, residuals_after