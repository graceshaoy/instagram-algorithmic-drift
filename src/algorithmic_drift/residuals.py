"""Residual extraction pipeline for the algorithmic drift study.

Replaces the copy-pasted cells in get_residuals.ipynb. All loaders and
residual lists produced here use the fixed TwoBranchPrepData from models.py.
"""

import logging
import pickle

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
