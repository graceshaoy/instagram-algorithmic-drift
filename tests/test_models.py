"""Unit tests for models.py beyond the pipeline-level tests."""
import warnings

import torch
from torch.utils.data import DataLoader, TensorDataset

from models import TwoBranchLikesPredictor, train_model


def test_train_model_batch_size_one_no_warning():
    """Regression: a single-sample batch used to collapse (1,1) -> scalar via
    outputs.squeeze(), so MSELoss warned 'Using a target size (torch.Size([1]))
    that is different to the input size (torch.Size([]))'. The loss on such a
    batch is also computed against the wrong shape. Fix: outputs.view(-1)."""
    torch.manual_seed(0)
    model = TwoBranchLikesPredictor(sbert_dim=384, reachback_length=4)
    X = torch.randn(1, 4 * 394)
    y = torch.randn(1)
    loader = DataLoader(TensorDataset(X, y), batch_size=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        model, train_hist, val_hist = train_model(model, loader, loader, num_epochs=1)
    assert len(train_hist) == 1
    assert train_hist[0] == train_hist[0]  # not NaN
    assert val_hist[0] == val_hist[0]