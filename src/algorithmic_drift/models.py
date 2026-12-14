import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import Tensor
from tqdm.auto import tqdm

from variables import REACHBACK

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _as_prep(x, PrepData=None, reachback_length=REACHBACK):
  """Return a TwoBranchPrepData: `x` itself if it already is one, otherwise
  build one from the DataFrame. Lets loader helpers accept either input so
  callers can hoist prep out of loops."""
  if isinstance(x, TwoBranchPrepData):
    return x
  cls = PrepData if PrepData is not None else TwoBranchPrepData
  return cls(x, reachback_length=reachback_length)


def df_to_traintest(df, PrepData=None):
  """Train/val loaders for one group's before-window.

  `df` may be a DataFrame or a prebuilt TwoBranchPrepData instance (so
  callers can hoist prep out of loops). The 80/20 split is seeded
  (torch.manual_seed(42)) so reruns are reproducible.
  """
  prep = _as_prep(df, PrepData)
  X, y = prep.usable_tensors()  # (N, R*F) flat per sample, (N,) float32
  n = len(y)

  torch.manual_seed(42)
  n_train = int(0.8 * n)
  train_idx, val_idx = torch.utils.data.random_split(
      range(n), [n_train, n - n_train]) # type: ignore

  batch_size = 64
  train_loader = torch.utils.data.DataLoader(
      torch.utils.data.TensorDataset(X[train_idx], y[train_idx]), # type: ignore
      batch_size=batch_size, shuffle=True, num_workers=0)
  val_loader = torch.utils.data.DataLoader(
      torch.utils.data.TensorDataset(X[val_idx], y[val_idx]), # type: ignore
      batch_size=batch_size, shuffle=True, num_workers=0)

  return train_loader, val_loader

def data_loader(df, PrepData=None, reachback_length=REACHBACK, batch_size=64, num_workers=0):
  """Inference loader for one group's after-window.

  `df` may be a DataFrame or a prebuilt TwoBranchPrepData (hoisting). The
  dataset is fully materialized in-process, so num_workers defaults to 0:
  worker processes would only add spawn/IPC overhead.
  """
  prep = _as_prep(df, PrepData, reachback_length=reachback_length)
  X, y = prep.usable_tensors()
  dataset = torch.utils.data.TensorDataset(X, y)
  loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
  return loader

class TwoBranchPrepData():
    """Reachback-window dataset for one group's posts.

    Vectorized construction: caption embeddings are stacked once into an
    (n, 384) array and the time/history features into (n, 10); reachback
    windows are index arithmetic over user-sorted rows — no per-user pandas
    slicing. Usable samples (windows with no NaN in any feature) are
    filtered in bulk via a cumulative invalid-row prefix, so len(prep) and
    count_usable_samples are O(n) with no tensor materialization.

    Semantics match the original per-user loop implementation exactly: one
    sample per user position with a full reachback history, target
    log(likes + 1) of the same user's next row, ordered by user
    first-appearance then post order, windows touching a NaN row skipped.
    """

    TIME_COLS = ["hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos"]
    HIST_COLS = ["rolling_likes", "timedelta", "deriv1", "deriv2"]

    def __init__(self, df, reachback_length=REACHBACK):
        self.df = df
        self.reachback_length = reachback_length
        R = reachback_length
        self.users = df["username"].unique()

        # Sort rows by user, preserving first-appearance user order and
        # within-user row order (matches groupby('username', sort=False)).
        codes, _ = pd.factorize(df["username"], sort=False)
        order = np.argsort(codes, kind="stable")
        df_s = df.iloc[order].reset_index(drop=True)
        codes_s = codes[order]

        # One contiguous block of rows per user. A window starting at s
        # covers rows s..s+R-1 and targets row s+R, with s <= e-R-1 inside
        # block [s, e) — so windows never cross user boundaries and the
        # target is always the same user's next post.
        bounds = np.flatnonzero(np.r_[True, codes_s[1:] != codes_s[:-1]])
        ends = np.r_[bounds[1:], len(codes_s)]
        counts = np.maximum(ends - bounds - R, 0)
        total = int(counts.sum())

        # Ragged arange: global window index -> first row of each window.
        cum = np.cumsum(counts)
        pos = np.arange(total) - np.repeat(cum - counts, counts)
        w_start = np.repeat(bounds, counts) + pos
        w_target = w_start + R

        # Stack features once (float32), then filter windows in bulk.
        # (np.stack fails on an empty column; an empty df yields zero
        # samples either way, so a width-0 placeholder is fine.)
        emb_rows = df_s["caption_embedding"].to_numpy()
        self._emb = np.stack(emb_rows).astype(np.float32) if len(emb_rows) \
            else np.empty((0, 0), dtype=np.float32)
        self._feats = np.concatenate([
            df_s[self.TIME_COLS].to_numpy(dtype=np.float32),
            df_s[self.HIST_COLS].to_numpy(dtype=np.float32),
        ], axis=1)
        likes = df_s["likes"].to_numpy(dtype=np.float64)

        row_bad = np.isnan(self._emb).any(axis=1) | np.isnan(self._feats).any(axis=1)
        csum = np.r_[0, np.cumsum(row_bad)]  # csum[k]: bad rows before k
        usable = (csum[w_target] - csum[w_start]) == 0
        self._starts = w_start[usable]
        self._targets = w_target[usable]
        # float64 targets: get_dataset/__getitem__ expose the exact values
        # the original loop produced; float32 happens at tensor build time.
        self._y = np.log(likes[self._targets] + 1.0)

    def __len__(self):
        """Number of usable (non-NaN) samples get_dataset() would yield."""
        return len(self._starts)

    def __getitem__(self, idx):
        """(X, target) for the idx-th usable sample; X is (R, F) float32
        laid out [embedding | time | history] per timestep."""
        R = self.reachback_length
        s = self._starts[idx]
        X = torch.from_numpy(np.concatenate(
            [self._emb[s:s + R], self._feats[s:s + R]], axis=1))
        return X, float(self._y[idx])

    def get_dataset(self):
        for idx in range(len(self)):
            yield self[idx]

    def usable_tensors(self) -> tuple[Tensor, Tensor]:
        """(X, y) over every usable sample at once: X (N, R*F) with each
        sample's (R, F) window flattened row-major (what the model's
        forward expects), y (N,) float32. One strided gather into a
        preallocated buffer — no per-sample Python loop, no torch.cat."""
        R = self.reachback_length
        n = len(self._starts)
        F = self._emb.shape[1] + self._feats.shape[1]
        if n == 0:
            return torch.empty(0, R * F), torch.empty(0)
        rows = self._starts[:, None] + np.arange(R)[None, :]  # (N, R)
        X = np.empty((n, R, F), dtype=np.float32)
        X[:, :, :self._emb.shape[1]] = self._emb[rows]
        X[:, :, self._emb.shape[1]:] = self._feats[rows]
        return (torch.from_numpy(X.reshape(n, R * F)),
                torch.from_numpy(self._y.astype(np.float32)))

class TwoBranchLikesPredictor(nn.Module):
    def __init__(self, sbert_dim=384, time_dim=6, historical_dim=4,
                 hidden_dim=64, reachback_length=REACHBACK,
                 verobose=False):
        super().__init__()
        self.reachback_length = reachback_length
        self.sbert_dim = sbert_dim
        self.time_dim = time_dim
        self.historical_dim = historical_dim

        self.verbose = verobose

        # Text processing
        self.text_fc = nn.Linear(sbert_dim, 128) # play with output dimension
        self.text_lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            batch_first=True
        )

        # LSTM for temporal/historical patterns
        self.lstm = nn.LSTM(
            input_size=time_dim + historical_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Final prediction
        self.fc = nn.Sequential(
            nn.Linear(64 + hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # Reshape input: (batch_size, reachback_length * total_features) ->
        # (batch_size, reachback_length, total_features)
        x = x.view(-1, self.reachback_length, self.sbert_dim + self.time_dim + self.historical_dim)

        # Split features
        text_features = x[:, :, :self.sbert_dim]
        time_features = x[:, :, self.sbert_dim:self.sbert_dim+self.time_dim]
        historical_features = x[:, :, self.sbert_dim+self.time_dim:self.sbert_dim+self.time_dim + self.historical_dim]

        if self.verbose:
            print(f"Text features shape: {text_features.shape}")
            print(f"Time features shape: {time_features.shape}")
            print(f"Historical features shape: {historical_features.shape}")

        # Process text (batch_size, reachback_length, 128)
        text_emb = self.text_fc(text_features)
        text_lstm = self.text_lstm(text_emb)
        text_last = text_lstm[0][:, -1, :]  # Last timestep
        # text_agg = torch.mean(text_emb, dim=1)  # Average over sequence

        if self.verbose:
            print(f"text fc: {text_emb.shape}")
            print(f"Text agg shape: {text_last.shape}")

        # Process temporal features (batch_size, reachback_length, 6)
        temporal_input = torch.cat([time_features, historical_features], dim=2)
        lstm_out, _ = self.lstm(temporal_input)
        lstm_last = lstm_out[:, -1, :]  # Last timestep

        if self.verbose:
            print(f"LSTM output shape: {lstm_last.shape}")

        # Combine features
        combined = torch.cat([text_last, lstm_last], dim=1)

        if self.verbose:
            print(f"Combined shape: {combined.shape}")

        return self.fc(combined)

def train_model(model, train_loader, val_loader, lr=0.001, num_epochs= 10, verbose = False):
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  criterion = nn.MSELoss()

  train_loss_history = []
  val_loss_history = []
  for epoch in tqdm(range(num_epochs)):
      # Training phase
      model.train()
      train_loss = 0.0
      for inputs, targets in train_loader:
          inputs = inputs.to(DEVICE)
          targets = targets.to(DEVICE).float()
          optimizer.zero_grad()

          outputs = model(inputs)
          # view(-1), not squeeze(): squeeze() collapses a (1, 1) batch to a
          # scalar and MSELoss then warns about mismatched target size
          loss = criterion(outputs.view(-1), targets)
          loss.backward()
          optimizer.step()

          train_loss += loss.item() * inputs.size(0)

      # Calculate average training loss
      train_loss = train_loss / len(train_loader.dataset)

      # Validation phase
      model.eval()
      val_loss = 0.0
      with torch.no_grad():
          for inputs, targets in val_loader:
              inputs = inputs.to(DEVICE)
              targets = targets.to(DEVICE).float()
              outputs = model(inputs)
              loss = criterion(outputs.view(-1), targets)
              val_loss += loss.item() * inputs.size(0)

      val_loss = val_loss / len(val_loader.dataset)

      train_loss_history.append(train_loss)
      val_loss_history.append(val_loss)

      if verbose:
        print(f'Epoch {epoch+1}/{num_epochs}')
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        print('-' * 50)
  return model, train_loss_history, val_loss_history