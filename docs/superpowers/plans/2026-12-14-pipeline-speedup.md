# Pipeline speedup: vectorize prep, share datasets, hoist after-loader

**Goal:** cut `runner.ipynb` wall time by removing redundant dataset
materialization (4x per cell today) and repeated per-group after-side prep
(~4-5x per group across before-dates), without changing numerical results.

**Measured baseline (CPU, group 'brands', control split):** prep ≈ 17.7 s per
cell vs ≈ 1.2 s/epoch training; count_usable_samples duplicates the dataset
builds that immediately follow (≈ 8.4 s pure waste per cell); after-side prep
rebuilds identically for every before-date.

**Constraints:**
- Existing tests in `tests/` pin the public API: `TwoBranchPrepData.get_dataset()`
  semantics (user-first-appearance order, window order, NaN skipping),
  `make_loaders` → `TensorDataset` loaders, `train_and_dump` behavior,
  `count_usable_samples` == usable window count. Keep them green.
- Sample ordering and NaN-filter semantics must stay byte-identical so
  re-trained models/residuals remain comparable to earlier runs.
- No GPU in this shell; verify on CPU. `num_workers>0` crashes in this sandbox
  (read-only fs SemLock), so verification uses `num_workers=0`.

## Task 1: Parity characterization test for TwoBranchPrepData (safety net)

- [ ] Add `tests/test_prep_parity.py`: naive reference implementation (per-user
  loop, pandas iloc) vs `TwoBranchPrepData` on randomized small frames
  (interleaved users, varied lengths, NaN embeddings, NaN time/hist features,
  users shorter than reachback). Compare per-sample X and target, order,
  and count. Must pass against current code before any refactor.

## Task 2: Fix `train_model` batch-size-1 warning (RED → GREEN)

- [ ] RED: `tests/test_models.py::test_train_model_batch_size_one_no_warning` —
  single-sample batch must not raise MSELoss "target size" warning; loss finite.
- [ ] GREEN: `models.py` — `criterion(outputs.squeeze(), targets)` →
  `criterion(outputs.view(-1), targets)` in both train and val loops.

## Task 3: Hoistable prepared preps (RED → GREEN)

- [ ] RED: `tests/test_residuals.py::test_make_loaders_prepared_after_matches_built`
  — `make_loaders(before, after, prepared_after=prep)` yields identical loader
  dataset tensors as `make_loaders(before, after)`; also
  `train_and_dump(..., prepared_after=prep)` runs end-to-end.
- [ ] GREEN: `models.py` — `df_to_traintest`/`data_loader` accept a prebuilt
  `TwoBranchPrepData` instance or a DataFrame (isinstance check);
  `residuals.py` — `make_loaders` and `train_and_dump` gain optional
  `prepared_before`/`prepared_after` params, passed through.

## Task 4: Vectorize TwoBranchPrepData internals

- [ ] Replace per-user Python loop + per-sample pandas conversion with:
  factorize users (first-appearance order), stable argsort into user blocks,
  vectorized window start/target position arrays, bulk numpy feature matrices
  (text/time/hist), cumulative-sum NaN mask for usable windows.
- [ ] `get_dataset()` keeps yielding `(X_i, y_i)` per usable sample (materialized
  lazily from the flat arrays); add `usable_tensors()` returning flat
  `(N, L*F)` X + `(N,)` y for loaders; add `__len__` = usable count.
- [ ] All Task 1 parity tests + existing tests stay green.

## Task 5: Cheap counting + num_workers=0 defaults

- [ ] `residuals.count_usable_samples` → build prep (cheap, no full materialization
  walk) and return `len(prep)`; semantics unchanged (tests pin it).
- [ ] `train_and_dump` builds preps once, uses `len(prep)` for the guard, and
  passes them into `make_loaders` (no rebuild). Default `num_workers` 12 → 0
  in `train_and_dump`/`make_loaders`/`data_loader` (TensorDataset is fully
  materialized in-process; workers are pure spawn+IPC overhead).

## Task 6: runner.ipynb — hoist after-prep per group

- [ ] Splits 1/1a/2: build `prepared_after = TwoBranchPrepData(ag, ...)` once
  per group, pass to `train_and_dump` for every before-date.
- [ ] Control split cell unchanged in behavior (single before-date).
- [ ] Add `from models import TwoBranchPrepData` to the imports cell.

## Task 7: Verify

- [ ] `pytest tests/` fully green.
- [ ] End-to-end smoke: control-split loop over all 14 groups to a tmp DATA_DIR
  with `num_epochs=2` on real data; confirm skips (tradwife) and artifact writes.
- [ ] Timing comparison (brands + cat, control split) before vs after.
- [ ] Confirm no stale-artifact behavior change (skip deletes .pt/.pkl).