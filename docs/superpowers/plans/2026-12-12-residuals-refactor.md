# Residuals Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move residual extraction out of `get_residuals.ipynb` into a tested `residuals.py` module, fix the `TwoBranchPrepData.get_dataset` window-allocation bug, and make `runner.ipynb` the driver that calls it.

**Architecture:** `variables.py` gains the single `REACHBACK` constant. `models.py` gets the corrected `TwoBranchPrepData` (per-user windows via `groupby`) plus small parameter additions. `residuals.py` holds four functions: `make_loaders`, `get_residuals`, `train_and_dump`, `load_residuals` (+ `split_dates`). `runner.ipynb` imports them; `get_residuals.ipynb` is never touched.

**Tech Stack:** Python ≥3.12 <3.14, torch (CPU for tests), pandas, pytest (add as dev dep via `uv add --dev pytest`), tests in `tests/` with a `conftest.py` that puts `src/algorithmic_drift` on `sys.path`.

**Spec:** `docs/superpowers/specs/2026-12-12-residuals-refactor-design.md`

## Global Constraints

- On-disk formats unchanged: model checkpoints `{group}_{before}{suffix}.pt` state dicts; per-cell residuals `{group}_{before}{suffix}.pkl` = `pickle` of `(train, val, before, after)` tuples of Python `float` lists (this also makes pickles CPU-portable, replacing the `CPU_Unpickler` workaround).
- `REACHBACK = 14` defined exactly once, in `src/algorithmic_drift/variables.py`; `models.py` and `residuals.py` import it.
- `torch.manual_seed(42)` stays exactly where it is in `df_to_traintest`.
- Model architecture, optimizer (Adam), `num_epochs=20` / `lr=0.001` defaults, batch size 64 for training — unchanged.
- `get_residuals.ipynb` must not be modified.
- Each task ends with a commit; run tests with `uv run pytest <path> -v` (or `.venv/bin/python -m pytest`).
- `before` is passed around as a **string** (`str(Timestamp)`, e.g. `'2024-03-31 00:00:00'`) so file names match the notebook's existing f-strings exactly.

## Review Focus

1. **Interleaved users:** rows of different users alternate in `data` (sorted by date, not user). Expected: windows respect each user's own row order. Owning task: 1.
2. **NaN feature rows:** a row with a NaN embedding must drop only the windows that contain it. Owning task: 1.
3. **Missing/corrupt residual pickle on load:** expected: `logging.warning` + empty tuple `()` — never `[[0],[0],[0],[0]]` zeros, never a crash. Owning task: 4.
4. **Cross-device pickles:** residual pickles saved from a GPU run must load with plain `pickle.load` on a CPU-only machine (floats on disk, no tensors). Owning task: 3.
5. **Under-sized groups:** `len(data_before_group) < 100` → skipped with a warning, returns `None`, no crash and no fake zeros. Owning task: 3.

---

### Task 1: Fix `TwoBranchPrepData` and pin `REACHBACK`

**Files:**
- Modify: `src/algorithmic_drift/variables.py` (add `REACHBACK = 14` at top)
- Modify: `src/algorithmic_drift/models.py` (import `REACHBACK`; rewrite `TwoBranchPrepData.__init__` and `get_dataset`)
- Create: `tests/conftest.py` (insert `src/algorithmic_drift` into `sys.path`)
- Create: `tests/test_models_prep.py`

**Interfaces:**
- Consumes: nothing prior.
- Produces: `TwoBranchPrepData(df, reachback_length)` whose `get_dataset()` yields `(X: float32 tensor [reachback_length, 394], target: float)` — exactly one window per (user, position), in per-user row order; `REACHBACK` importable from `variables`.

- [ ] **Step 1: Write the failing tests** in `tests/test_models_prep.py`:
  - `make_df()` helper: two users `a`, `b`, 17 rows each, **interleaved** by date; `likes` = `15..17` (and `115..117` for `b`) for the target positions; columns needed by `__getitem__`: `username, likes, caption_embedding` (`np.zeros(384)`), `hour_sin, hour_cos, day_sin, day_cos, month_sin, month_cos, rolling_likes, timedelta, deriv1, deriv2` (any floats). Targets are compared after `np.log(likes + 1)`, or `make_df` sets `likes = exp(t) - 1` so targets are the plain `t` values — pick one and pin it here.
  - `test_targets_match_own_user`: `[(float(t)) for _, t in list(prep.get_dataset())]` compared as a sorted list equals `sorted([15, 16, 17, 115, 116, 117])`. This fails today (user `b` yields user `a`'s targets).
  - `test_window_count`: `len(dataset) == (17 - 14) * 2`.
  - `test_interleaved_order`: within each user, targets ascend (`15, 16, 17`), proving per-user row order survives the date-interleaving.
  - `test_nan_row_skips_only_touching_windows`: set `caption_embedding[0][0] = np.nan` in user `b`'s 5th row; expect `18 - 1 = 17` samples (only 1 of b's 3 windows contains it).
  - Add a tiny accessor or use the existing `__getitem__`/`reachback` list to compare targets — the test may read `prep.reachback[i][1]` after `list(prep.get_dataset())` filtering, but the primary assertions must go through `get_dataset()`.
- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_models_prep.py -v` — expect FAIL (`test_targets_match_own_user` mismatch; `test_nan_row...` count wrong or crash).
- [ ] **Step 3: Implement.** `__init__` stores `self.reachback: list[tuple[pd.DataFrame, float]]` built with:
  ```python
  for _, user_df in df.groupby('username', sort=False):
      for i in range(len(user_df) - self.reachback_length):
          seq = user_df.iloc[i:i + self.reachback_length]
          target = float(np.log(user_df.iloc[i + self.reachback_length]['likes'] + 1))
          self.reachback.append((seq, target))
  ```
  `__getitem__(idx)` builds tensors from `self.reachback[idx]` exactly as today. `get_dataset()` iterates `range(len(self.reachback))`, calls `__getitem__`, skips `value[0].isnan().any()`, yields `(X, target)` — no pandas re-looping. Note for the test: target in `__getitem__` must come from the tuple's float, not from `user_df.iloc[...]` again, and `likes+1` log is done once in `__init__` (the `make_df` test targets above are therefore raw `likes` values, not logs — either have `make_df` set likes to `exp(t)-1`, or make the tests assert on `np.log(likes+1)`; pick one and pin it in the test).
- [ ] **Step 4: Add `REACHBACK = 14` to `variables.py`; add `from variables import REACHBACK` to `models.py` imports.** `models.py` currently references `REACHBACK` at import time (default args) without it — this makes `import models` work standalone.
- [ ] **Step 5: Run tests, verify pass** — all `test_models_prep.py` PASS.
- [ ] **Step 6: Commit** — `git add src/algorithmic_drift/variables.py src/algorithmic_drift/models.py tests/ && git commit -m "Fix TwoBranchPrepData per-user windows; define REACHBACK in variables"`

---

### Task 2: `residuals.py` — `make_loaders` and `get_residuals`

**Files:**
- Create: `src/algorithmic_drift/residuals.py`
- Modify: `src/algorithmic_drift/models.py` (`data_loader` gains `batch_size: int = 64` and `num_workers: int = 12` parameters with today's values as defaults)
- Create: `tests/test_residuals.py`

**Interfaces:**
- Consumes: Task 1's `TwoBranchPrepData.get_dataset` correctness; `models.df_to_traintest(df, PrepData)`, `models.data_loader(df, PrepData, reachback_length, batch_size, num_workers)`.
- Produces:
  - `make_loaders(data_before_group: pd.DataFrame, data_after_group: pd.DataFrame, reachback_length: int = REACHBACK, inference_batch_size: int = 512, num_workers: int = 12) -> tuple[DataLoader, DataLoader, DataLoader]` = `(train_loader, val_loader, after_loader)`; `after_loader` uses `inference_batch_size`, `shuffle=False` is **not** used (keep `shuffle=True` — residuals carry their own order via lists; note in docstring that before = train + val concatenation, loader order does not matter).
  - `get_residuals(model, loaders: tuple[DataLoader, DataLoader, DataLoader], device) -> tuple[list[float], list[float], list[float], list[float]]` = `(residuals_train, residuals_val, residuals_before, residuals_after)`; `before = train + val` (list concat — no third forward pass); all values are Python floats obtained via `torch.cat(batch_residuals).cpu().tolist()`.

- [ ] **Step 1: Write failing tests** in `tests/test_residuals.py`:
  - `test_make_loaders_lengths`: build Task-1-style df (30 rows per user), call `make_loaders`; `len(train_loader.dataset) + len(val_loader.dataset) == expected_windows(data_before_group)` and `len(after_loader.dataset) == expected_windows(data_after_group)`; `after_loader.batch_size == 512`.
  - `test_get_residuals_matches_targets_with_zero_model`: dummy `model` = `nn.Module` returning `torch.zeros(batch, 1)`; with `device='cpu'`, residual lists == targets from the loaders; `residuals_before == residuals_train + residuals_val`; all elements are `float` (not tensors) — `isinstance(x, float)`.
- [ ] **Step 2: Run, verify fail** (`ModuleNotFoundError: residuals` / NameError).
- [ ] **Step 3: Implement** `make_loaders` (wraps `df_to_traintest` + two `data_loader` calls, hoisting the after loader out of per-date loops by design) and `get_residuals` (one private helper `_forward_residuals(model, loader, device) -> list[float]` wrapping `torch.no_grad()`, `targets - outputs.squeeze()` per batch, `torch.cat` at the end).
- [ ] **Step 4: Run, verify pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add residuals.make_loaders and get_residuals"`.

---

### Task 3: `train_and_dump` (train → checkpoint → residual pickles)

**Files:**
- Modify: `src/algorithmic_drift/residuals.py`
- Modify: `tests/test_residuals.py`

**Interfaces:**
- Consumes: `make_loaders`, `get_residuals` (Task 2); `models.TwoBranchLikesPredictor`, `models.train_model`.
- Produces:
  ```python
  def train_and_dump(group: str, before: str, data_before_group: pd.DataFrame,
                     data_after_group: pd.DataFrame, model_dir: str, residual_dir: str,
                     device, num_epochs: int = 20, lr: float = 0.001, suffix: str = '',
                     min_rows: int = 100)
      -> tuple[nn.Module, list[float], list[float]] | None
  ```
  Saves `f'{model_dir}/{group}_{before}{suffix}.pt'` (state dict, before the residual pass — matches notebook order) and `f'{residual_dir}/{group}_{before}{suffix}.pkl'` (pickle of the 4-list tuple from `get_residuals`). Returns `None` after `logging.warning` when `len(data_before_group) < min_rows` or `len(data_after_group) < min_rows`.

- [ ] **Step 1: Write failing tests** (append to `tests/test_residuals.py`, use `tmp_path`, `device='cpu'`, `num_epochs=1`, `min_rows=2`):
  - `test_train_and_dump_writes_files`: returns `(model, train_hist, val_hist)`; both files exist; reloading the pkl gives 4 lists, all `float`, lengths equal Task-1-style expected window counts, and `len(before_list) == len(train_list) + len(val_list)`.
  - `test_train_and_dump_skips_small_group`: `min_rows=100` on 30-row input → returns `None`, no files written, caplog warning contains group name (Review Focus #5).
  - `test_residual_pickle_is_plain_floats`: `pickle.load` of the written pkl in-process needs no torch — every leaf is `float` (Review Focus #4).
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** per the signature; body order: guard → `make_loaders` → `TwoBranchLikesPredictor(sbert_dim=384, reachback_length=REACHBACK)` → `.to(device)` → `train_model(...)` → `torch.save(model.state_dict(), ...)` → `model.eval()` then `get_residuals` → `pickle.dump`.
- [ ] **Step 4: Run, verify pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add train_and_dump with skip guard and float-only pickles"`.

---

### Task 4: `split_dates` and `load_residuals`

**Files:**
- Modify: `src/algorithmic_drift/residuals.py`
- Modify: `tests/test_residuals.py`

**Interfaces:**
- Produces:
  - `split_dates(earliest_before: pd.Timestamp, policy_date: pd.Timestamp, freq: str = '1ME') -> pd.DatetimeIndex` — body is exactly `pd.date_range(start=earliest_before - pd.Timedelta(days=1), end=policy_date - pd.Timedelta(days=14), freq=freq) + pd.Timedelta(days=1)` (reproduces cells 19 and 33; split 1a's `freq='7D'` + `[:4]`/`[1:]` slicing stays in the caller).
  - `load_residuals(groups: list[str], befores: list[str], pkl_dir: str, suffix: str = '') -> dict[str, dict[str, tuple]]` — for each `(group, before)` loads `{group}_{before}{suffix}.pkl`; on missing/corrupt file: `logging.warning(f"MISSING residuals {group} {before}")` and store `()` (Review Focus #3). `before` is the same string used when dumping.

- [ ] **Step 1: Write failing tests:**
  - `test_split_dates_control_dates`: `split_dates(pd.Timestamp('2023-10-01'), pd.Timestamp('2024-02-09'))` first element == `pd.Timestamp('2023-10-01')`, all elements at month starts.
  - `test_load_residuals_roundtrip`: after Task-3 dump, `load_residuals` returns identical tuple contents for that `(group, before)`.
  - `test_load_residuals_missing_warns_and_empty`: nonexistent dir → entry `== ()` and caplog has `MISSING` (Review Focus #3).
  - `test_load_residuals_corrupt_file`: write garbage bytes to the pkl path → same `()` + warning behavior.
- [ ] **Step 2: Run, verify fail. Step 3: Implement** (plain `pickle.load` — floats on disk make `CPU_Unpickler` unnecessary). **Step 4: Run, verify pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add split_dates and load_residuals with warning-on-miss"`.

---

### Task 5: Wire `runner.ipynb` to drive all four splits

**Files:**
- Modify: `src/algorithmic_drift/runner.ipynb` (append cells; leave existing 4 cells intact)

**Interfaces:**
- Consumes: `data_io.load_df_bypost`, `data_io.get_control_split`, `residuals.make_loaders/get_residuals/train_and_dump/load_residuals/split_dates`, `models.TwoBranchLikesPredictor/train_model`, `variables.groups/group_order`, `REACHBACK` from `variables`.
- Produces: runnable driver cells (executed by the partner in a future GPU session, not in this plan):
  - Cell A (imports): `import residuals, data_io, models, variables` + `from residuals import ...`.
  - Cell B (control split): `data_io.get_control_split(data)` → per group: `train_and_dump(group, str(split_before), data_before_group, data_after_group, f'{predir}/models', f'{predir}/residuals', device)`; reload via `load_residuals`.
  - Cell C (split 1): `split_dates('2023-10-01', '2024-02-09')` × `group_order` → `train_and_dump(..., model_dir=f'{predir}/models', residual_dir=f'{predir}/residuals')`.
  - Cell D (split 1a): `split_dates(..., freq='7D')[:4]` then `[1:]`, groups `['zionist','palestine']`, `suffix='_a'`.
  - Cell E (split 2): per before-date, `data_before_group` filtered with **both** bounds: `data_group[(data_group['date'] < before) & (data_group['date'] > date_policy1)]` (spec resolution: include the lower bound), `model_dir=f'{predir}/models2'`.
  - No cell calls `df_to_traintest`/`data_loader`/`train_model` directly — everything goes through `residuals.py`.

- [ ] **Step 1: Append the cells** (cell source strings; `predir` defined as a new markdown+code cell pair at the top of the new block, defaulting to the repo's `predir` path used by the notebooks — copy the value from the partner's original notebook if recoverable, else leave a clearly-marked placeholder the partner edits once).
- [ ] **Step 2: Verify the notebook is valid JSON and cell count grew:** `python3 -c "import json; nb=json.load(open('src/algorithmic_drift/runner.ipynb')); print(len(nb['cells']))"`.
- [ ] **Step 3: Verify every symbol the new cells import exists:** `cd src/algorithmic_drift && python3 -c "import residuals, models, data_io; from residuals import make_loaders, get_residuals, train_and_dump, load_residuals, split_dates; print('ok')"` → `ok` (this also exercises the Task-1 `REACHBACK` import fix).
- [ ] **Step 4: Confirm `get_residuals.ipynb` unchanged:** `git diff --stat src/algorithmic_drift/get_residuals.ipynb` is empty (it is already marked deleted in git status — do not restore or touch it; only runner changes get committed).
- [ ] **Step 5: Commit** — `git add src/algorithmic_drift/runner.ipynb && git commit -m "runner.ipynb drives all four splits via residuals module"`.

---

## Notes for the implementer

- `uv add --dev pytest` before Task 1 if pytest still missing.
- The repo's git history has a corrupt loose object; `git log` beyond HEAD fails. Commits with explicit pathspecs (`git add -- <path>`) work; do not run `git gc`/`fsck` repairs uninvited.
- Tasks 1–4 tests run on CPU with tiny synthetic frames; nothing touches `data/` or GPU.
- Regeneration of the real models/residuals (all four splits, GPU) is explicitly **out of scope** — runner cells are written ready-to-run only.
