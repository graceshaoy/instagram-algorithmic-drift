# Design: refactor residual extraction into residuals.py, with correctness fixes (Option B)

Date: 2026-12-12

## Intent / why

`get_residuals.ipynb` copy-pastes the same "build dataloaders → train → dump model →
collect residuals → pickle" block four times (control split, split 1, split 1a, split 2)
and the same "load pickles → float-convert → dump combined pickle" trio three times.
Refactoring into `src/algorithmic_drift/residuals.py` as a module of small functions makes
each future split a ~5-line call. Option B was chosen by our partner: fix the correctness
bugs discovered in review and **regenerate** all models/residuals, because the current
`TwoBranchPrepData.get_dataset` bug corrupts every dataset it produces.

## The bug being fixed (root cause)

`models.py::TwoBranchPrepData.get_dataset` loops per user over
`range(len(user_df) - reachback_length)` but calls `self.__getitem__(i)`, which indexes
the **global** `self.reachback` list. Every user after the first yields duplicated windows
taken from the first user's posts. The per-user windows precomputed in `__init__` are
never consumed. Fix: build windows per user in `__init__` via `groupby('username')` (this
also removes the O(users × rows) boolean-mask scans), and have `get_dataset` iterate
`self.reachback` with the NaN filter — no second pandas pass at all.

## Goals

- `residuals.py` exposes small functions; each split becomes a thin config-level call.
- Fix `get_dataset` window-allocation bug; remove quadratic pandas loops.
- Remove bare `except:` placeholders that hide failures.
- Speed: hoist `after_loader` out of the `for before in before_dates` loop; larger
  inference batch size; `torch.cat(...).cpu().numpy().tolist()` instead of per-element
  `float(x)` loops.
- Keep the on-disk formats identical (`{group}_{date}.pkl` residual tuples of float lists,
  `.pt` state_dicts) so downstream analysis notebooks keep working. Missing cells load as
  empty tuples with a logged warning instead of `[[0],[0],[0],[0]]` placeholders; analysis
  code that assumes every (group, date) key exists will need a one-line guard (not audited).

## Non-goals

- Warm-starting each model from the previous checkpoint (big speed win but changes the
  scientific meaning of each model — not chosen; flag to our partner separately).
- Changing model architecture, training hyperparameters, or seed behavior.
- Changing pickle serialization format (still pickle of tuple-of-float-lists).

## Approaches considered

- **A. Fidelity refactor** — behavior-identical, bug preserved, old pickles stay valid.
  Rejected by our partner.
- **B. Fix-and-rerun (chosen)** — correctness fix + refactor, regenerate all artifacts.
  Trades old results for defensible ones.
- **C. Rewrite notebook-driven pipeline as separate per-split scripts** — more files,
  less reuse; rejected: the four splits differ only by dates/dirs/groups, which is exactly
  what function arguments are for.

## Target module shape

```
residuals.py
  split_dates(earliest, policy_date, freq)      # replaces the date_range cells
  make_loaders(data_before_group, data_after_group)  # train/val/after loaders, after hoisted
  get_residuals(model, loaders, device)         # the 3 no_grad loops -> (train, val, before, after)
  train_and_dump(group, before, data_group, out_dirs, device)
  load_residuals(groups, before_dates, pkl_dir, suffix)   # no bare excepts; explicit miss handling
```

Split 2 body currently in `residuals.py` becomes one call to `train_and_dump` inside the
group/date loop; control/split1/split1a blocks move the same way.

## Calls I'm making (our partner should check these while approving)

1. **`get_dataset` semantics:** one sliding window per (user, position) — i.e. the windows
   `__init__` already builds. The global-index behavior was a bug, not a design.
2. **Split 2 date filter (our partner's call, resolved):** the lower bound `date > date_policy1`
   on split 2's `data_before_group` is included in the refactor — the notebook's
   overwritten line was the intent, so split 2 results will differ from the old run beyond
   the `get_dataset` fix.
3. **Miss handling on load:** log a warning and store empty tuples instead of
   `[[0],[0],[0],[0]]` placeholders, so downstream code can detect missing splits.
   (Placeholder zeros would pollute any statistic.)
4. **Seed:** keep `torch.manual_seed(42)` exactly where it is in `df_to_traintest`.

## Partner answers (resolved 2026-12-12)

1. **Regeneration:** all four splits will be rerun, but not in this session. This
   plan produces code ready to run; execution is the partner's future job.
2. **Source of truth:** `get_residuals.ipynb` stays untouched; `runner.ipynb` is
   the driver — it already loads data via `data_io.load_df_bypost()` and will import
   `residuals.py` and call its per-split functions.
3. **Split 2 filter:** include the `date > date_policy1` lower bound.

## Where things stand

- Repo hygiene: git history has a corrupt loose object (69121df0…), `git log` past the
  first commit fails. Commit of this doc may still work; flag if it doesn't.
- `residuals.py` currently holds a verbatim copy of the split-2 block (starting point only).
