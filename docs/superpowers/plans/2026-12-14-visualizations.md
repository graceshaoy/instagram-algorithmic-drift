# Visualizations Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the lost residual-analysis plotting code into a tested `visualizations.py` module plus a driver notebook that regenerates the three split t-test figures (and a new split-1a barchart) from the freshly computed residual pickles.

**Architecture:** Pure functions in `src/algorithmic_drift/visualizations.py` (t-test table builders returning DataFrames; figure builders returning matplotlib Figures — no I/O in the module). `src/algorithmic_drift/visualizations.ipynb` is a thin driver: loads `df_bypost` + `load_residuals` per split, calls the functions, saves PNGs. Visualization is CPU-only; no model loading.

**Tech Stack:** Python 3.13 (repo `.venv`), pandas 3.1, scipy 1.18 (ttest_ind), matplotlib 3.11, seaborn 0.13 (mako palette), pytest 9.2.

**Spec:** `docs/superpowers/specs/2026-12-14-visualizations-design.md`

## Global Constraints

- Work on branch `residuals-refactor`; commit each task.
- `visualizations.py` must not do file I/O (no `savefig`, no pickle reads) — figures and tables are return values only.
- No torch/model imports in `visualizations.py` (CPU-only path; residuals are plain float lists).
- Flat imports only (`from variables import ...`), matching `residuals.py`/`data_io.py`; `tests/conftest.py` already puts `src/algorithmic_drift/` on `sys.path`.
- Run tests with `.venv/bin/python -m pytest` (system python lacks seaborn).
- Figures saved with `bbox_inches='tight', dpi=800` (old notebook's exact savefig args).
- Bonferroni flag: `signif = (pval * n_groups) < 0.05`, where `n_groups` = number of groups in that table (14 for control/split1/split2, 2 for split1a).
- Notebook: kernel `python3`, `DATA_DIR = Path.cwd().parent.parent / "data"` (run from `src/algorithmic_drift/`), same conventions as `runner.ipynb`.
- Archive the April 2025 originals to `figs/archive_2025-04/` before anything overwrites them (Task 3, Step 1). `figs/` is gitignored — git will not protect these files.

## Review Focus

Failure modes the spec implies that no single task's happy path exercises:

1. **Missing residual pickles** — `load_residuals` stores `()` for missing/corrupt cells (split2 has 48 of 56 files). Expected: NaN t-test rows, never a crash. → pinned by `test_ttest_table_control_missing_cell_nan` and `test_ttest_table_by_before_missing_cell_nan` (Task 1); `test_plot_control_figure_handles_missing_group` (Task 2).
2. **Empty log-likes windows** — a group with no posts before a before-date or after the policy date makes `ttest_ind` raise. Expected: NaN row. → pinned by `test_ttest_table_by_before_empty_after_window_nan` (Task 1).
3. **Bonferroni factor must track table size** — old code hardcoded ×14; split1a has 2 groups, so ×2 is the correct correction there. Expected: `n_groups` parameter drives `signif`, and the split1a notebook cell passes 2. → pinned by `test_ttest_table_control_bonferroni_uses_n_groups` (Task 1).
4. **Before-date keys are strings** (`'2023-10-01'`, matching pickle filenames) but must be compared against Timestamp `date` columns. Expected: `pd.Timestamp(before)` conversion, no silent string/Timestamp comparison bugs. → pinned by `test_ttest_table_by_before_ll_window` using string befores (Task 1).
5. **Partial group coverage in figures** — split1a has 2 of 14 groups; control figure may get `()` cells. Expected: barchart shows only groups present (in `group_order` order); control histogram panels render "not enough data" text. → pinned by `test_plot_barchart_shows_only_present_groups` and the missing-group control test (Task 2).

---

### Task 1: t-test table builders

**Files:**
- Create: `src/algorithmic_drift/visualizations.py`
- Create: `tests/test_visualizations.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces (Task 2 and the notebook rely on these exact names/signatures):
  - `_safe_ttest(before_vals, after_vals) -> tuple[float, float]` — `(tstat, pval)`, or `(nan, nan)` when a sample is empty or `ttest_ind` raises.
  - `ttest_table_control(residuals: dict, data_before: pd.DataFrame, data_after: pd.DataFrame, n_groups: int) -> pd.DataFrame` — `residuals` is `{group: (train, val, before, after)}` for ONE before-date (notebook flattens `load_residuals` output one level). Returns DataFrame with columns `[group, tstat, pval, residual, signif]`; two rows per group (`residual=True`: t-test on `cell[2]` vs `cell[3]`; `residual=False`: log-likes baseline from `data_before`/`data_after` filtered by `group`). `signif = (pval * n_groups) < 0.05`.
  - `ttest_table_by_before(residuals: dict, df: pd.DataFrame, policy_date, n_groups: int) -> pd.DataFrame` — `residuals` is `{group: {before: (train, val, before, after)}}`; `df` needs `date`, `group`, `log_likes`. Rows per `(group, before)`: `residual=True` t-test on `cell[2]` vs `cell[3]` (`()` → NaN row); `residual=False` log-likes t-test with before-window `df[date < Timestamp(before) & group]`, after-window `df[date >= policy_date & group]`. Columns `[group, before, tstat, pval, residual, signif]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_visualizations.py`:

```python
import matplotlib
matplotlib.use("Agg")  # before importing visualizations (imports pyplot)

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind

from visualizations import ttest_table_control, ttest_table_by_before

def make_cell(before_vals, after_vals):
    return ([], [], list(before_vals), list(after_vals))

def make_ll_df(rows):
    return pd.DataFrame(rows)  # columns: date, group, log_likes

# --- ttest_table_control ---
# 1. test_ttest_table_control_columns_and_rows:
#    residuals={'a': make_cell([1,2,3],[4,5,6]), 'b': make_cell([7,8],[0,1])};
#    data_before/after with groups a,b and distinct log_likes.
#    Assert: columns == ['group','tstat','pval','residual','signif']; len == 4;
#    signif dtype bool.
# 2. test_ttest_table_control_tstat_matches_scipy:
#    For group 'a', residual=True row tstat == ttest_ind([1,2,3],[4,5,6]).statistic
#    (assert np.isclose), and log-likes row tstat == ttest_ind(before_ll, after_ll).statistic.
# 3. test_ttest_table_control_bonferroni_uses_n_groups:
#    WARNING: constant samples (e.g. [0]*50) have zero variance → ttest_ind
#    returns statistic=-inf, pvalue=0.0 in scipy 1.18 (degenerate, and it would
#    silently pass signif checks). Use non-degenerate samples:
#    strong: before=[0, 0.1]*25, after=[10, 10.1]*25 → p ≈ 8e-198 → signif True
#    for both n_groups=14 and n_groups=2.
#    discriminating: before=[0, 1]*25, after=[0.25, 1.25]*25 → p ≈ 0.015, i.e.
#    in [0.05/14, 0.05/2): signif False at n_groups=14 but True at n_groups=2.
#    Assert by calling the builder twice and comparing against the scipy p-value:
#    df14['signif'].iloc[0] == (p*14 < 0.05) and df2['signif'].iloc[0] == (p*2 < 0.05),
#    where p = ttest_ind(before, after).pvalue computed inside the test.
# 4. test_ttest_table_control_missing_cell_nan:
#    residuals={'a': ()} → one residual=True row with NaN tstat/pval, no exception;
#    log-likes row still computed.

# --- ttest_table_by_before ---
# 5. test_ttest_table_by_before_rows:
#    residuals={'a': {'2023-10-01': cell1, '2023-11-01': cell2}} (string keys),
#    df with dates spanning both. Assert columns == ['group','before','tstat',
#    'pval','residual','signif']; len == 2 groups? no: 1 group × 2 befores × 2 = 4 rows;
#    'before' column values are the string keys.
# 6. test_ttest_table_by_before_missing_cell_nan:
#    cell () for one (group, before) → NaN row, others fine, no exception.
# 7. test_ttest_table_by_before_ll_window:
#    Group 'a', before='2024-01-01', policy_date=Timestamp('2024-02-09').
#    df rows: date 2023-12-01 ll=[1,2,3] (three rows); date 2024-01-15 ll=100 (two
#    rows, POISON between before and policy); date 2024-03-01 ll=[4,5,6] (three rows).
#    Assert residual=False row tstat == ttest_ind([1,2,3],[4,5,6]).statistic
#    (poison rows excluded from both windows).
# 8. test_ttest_table_by_before_empty_after_window_nan:
#    Group with no rows on/after policy_date → residual=False row NaN tstat/pval,
#    no exception; residual=True row still computed.
```

Assertions in each test must use `np.isclose` / `np.isnan` as appropriate.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_visualizations.py -v`
Expected: collection error / ImportError — `visualizations` does not exist.

- [ ] **Step 3: Implement `src/algorithmic_drift/visualizations.py`**

Module docstring: port of the plotting cells from the old `residual_analysis.ipynb` (truncated May 2025), see git `e6a5a96`.

Imports: `numpy as np`, `pandas as pd`, `from scipy.stats import ttest_ind`. (matplotlib/seaborn come in Task 2 — do NOT add them yet.)

Implementation notes (the tests pin behavior, not bodies):
- `_safe_ttest`: wrap `ttest_ind(before_vals, after_vals)` in try/except; return `(nan, nan)` on empty samples or any exception.
- Both table builders build rows as dicts and concatenate into one DataFrame at the end (old code did row-by-row concat; one build is equivalent and faster). Use `pd.DataFrame(rows, columns=[...])` so empty results still have columns.
- `signif` computed after all rows exist: `df['signif'] = (df['pval'] * n_groups) < 0.05`. NaN pval → False (fine).
- Convert before-date keys with `pd.Timestamp(before)` before comparing to `df['date']` (Review Focus #4).
- `ttest_table_control` iterates `residuals.items()`; a `()` cell yields a NaN `residual=True` row (mirror old cell 13's try/except behavior).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_visualizations.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/algorithmic_drift/visualizations.py tests/test_visualizations.py
git commit -m "feat: add t-test table builders to visualizations module"
```

---

### Task 2: figure builders

**Files:**
- Modify: `src/algorithmic_drift/visualizations.py` (append)
- Modify: `tests/test_visualizations.py` (append)

**Interfaces:**
- Consumes: Task 1 table output shapes — `df_ttest` columns `[group, tstat, pval, residual, signif]` (control) or `[group, before, tstat, pval, residual, signif]` (by-before); `residuals` `{group: (train, val, before, after)}` cells where before-residuals = `cell[2]`, after-residuals = `cell[3]` (`()` = missing).
- Produces (the notebook relies on these exact names/signatures):
  - `plot_control_figure(df_ttest: pd.DataFrame, residuals: dict) -> matplotlib.figure.Figure`
  - `plot_barchart(df_ttest: pd.DataFrame) -> matplotlib.figure.Figure`

Both functions import `group_order` / `group_titles` from `variables` at module top (add `import matplotlib.pyplot as plt`, `import seaborn as sns`, `from variables import group_order, group_titles` to the module imports in this task).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_visualizations.py`):

```python
from visualizations import plot_control_figure, plot_barchart
from variables import group_order  # 14 groups

# Helper: build a minimal valid df_ttest for N groups (optionally M befores):
# rows: for each group: residual=True/False rows with tstat/pval/signif values
# (signif from (pval * n_groups) < 0.05 — just set pval small/large deliberately).

# 1. test_plot_barchart_returns_figure:
#    df_ttest with 3 groups × 2 string befores ('2023-10-01','2023-11-01'),
#    both residual flags, mixed signif → plot_barchart(df) is a
#    matplotlib.figure.Figure, no exception.
# 2. test_plot_barchart_shows_only_present_groups:
#    df_ttest with only 2 groups (both in group_order) → figure's x-axis has
#    exactly 2 tick labels (assert len(ax.get_xticklabels()) == 2 after
#    fig.canvas.draw() or via fig.axes[0]).
# 3. test_plot_control_figure_returns_figure:
#    residuals for ALL 14 group_order groups (make_cell with 40-point lists),
#    df_ttest = ttest_table_control(...) output → Figure, no exception.
# 4. test_plot_control_figure_handles_missing_group:
#    Same but one group's cell is () → Figure returned, no exception
#    (exercises the "not enough data" text branch).
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_visualizations.py -v`
Expected: ImportError — `plot_control_figure`/`plot_barchart` not defined.

- [ ] **Step 3: Implement the two figure functions in `visualizations.py`**

Reference source (read before writing the bodies): `git show e6a5a96:residual_analysis.ipynb` — old cell 8 = `plot_control_figure`, old cells 14+15 (and 19/20, identical pattern) = `plot_barchart`. Reproduce the layout faithfully:

- `plot_control_figure`: `fig = plt.figure(figsize=(10, 4))`, `GridSpec(1, 2, width_ratios=[1, 3], wspace=0.35)`.
  - Left panel: horizontal bar chart of residual t-stats per group (`tab:blue`, signif groups solid); dashed light hlines for ALL log-likes t-stats, solid black hlines for signif-only (`signif_values = np.where(signif, tstat, 0)`); red/green `axvspan` halves for significant-positive/negative; legend (Significant / Insufficient).
  - Right panel: 3×5 grid of before/after residual histograms over `group_order` (14 panels, last flat cell removed); `xlim(-12, 12)`, `bins=np.arange(-10.5, 10.5, 1)`, `density=True`, `alpha=0.5`, before=`tab:blue` after=`tab:red`, `ylim(0, 0.47)`, vline at 0 (`alpha=0.25`); panel titles = `group_titles[g]`; groups whose cell is `()` (or missing) get centered "not enough data" text instead; legend on panel index 12 (`i == len(axL.flat) - 2`); y-tick labels only on first column (`i % 5 == 0`), x-tick labels only on last row (`i > 9`).
  - `fig.suplabel`-style superscripts: add `(a)`/`(b)` via `fig.text` or `ax.set_ylabel` position as in the old cell — copy old code.
  - Residual lists are plain floats: skip the old `.cpu().numpy()` calls.
- `plot_barchart`: `fig, ax = plt.subplots(layout='constrained', figsize=(8, 4))`.
  - `befores = sorted(df_ttest['before'].unique())`; `width = 0.8 / len(befores)` (for the old 4-befores splits this equals the old hardcoded 0.2); `colors = sns.color_palette("mako", len(befores) + 1)[1:]`.
  - X positions: `groups = [g for g in group_order if g in set(df_ttest['group'])]`, `x = np.arange(len(groups))` (Review Focus #5).
  - Per before: residual bars (color, `alpha=0.75`, white-hatch overlay bar for all values, solid bar for `signif_values`), log-likes dashed black vlines (all t-stats, `alpha=0.25`) + solid black vlines (signif-only); red/green `fill_betweenx` background spans at `±20`; x tick labels = `group_titles[g]` rotated 45°, ha right; `ylim(-25, 25)`, `xlim(-0.5, len(groups))`; two legends: befores (`"%b %Y" % before` labels, mako colors) and Significant/Insufficient (black patches); `grid(True, zorder=0, axis='y', alpha=0.25)`; axis labels `t-statistic` / `group`; title: copy old cell 14's title if present (check; if none, omit).
- Both functions return `fig` and never call `savefig`/`plt.show` (Global Constraints).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_visualizations.py -v`
Expected: 12 passed (8 from Task 1 + 4 new).

- [ ] **Step 5: Commit**

```bash
git add src/algorithmic_drift/visualizations.py tests/test_visualizations.py
git commit -m "feat: add control/barchart figure builders to visualizations module"
```

---

### Task 3: archive April figures, driver notebook, end-to-end verification

**Files:**
- Create: `src/algorithmic_drift/visualizations.ipynb`
- (Filesystem, not committed: `figs/archive_2025-04/`, regenerated `figs/*.png`)

**Interfaces:**
- Consumes: Task 1–2 functions (`ttest_table_control`, `ttest_table_by_before`, `plot_control_figure`, `plot_barchart`); `residuals.load_residuals`, `residuals.split_dates`; `data_io.load_df_bypost`, `data_io.get_control_split`; `variables.group_order, date_policy1, date_policy2, earliest_before1, earliest_before2`.
- Produces: four PNGs — `figs/ttest_control.png`, `figs/ttest_split1.png`, `figs/ttest_split1a.png` (new), `figs/ttest_split2.png`.

- [ ] **Step 1: Archive the April 2025 originals (one-time, idempotent)**

```bash
cd /home/grace/Desktop/thesis/instagram-algorithmic-drift
if [ ! -d figs/archive_2025-04 ]; then
  mkdir -p figs/archive_2025-04
  cp figs/ttest_control.png figs/ttest_split1.png figs/ttest_split2.png figs/residuals_compared.png figs/archive_2025-04/
fi
ls figs/archive_2025-04/   # expect 4 PNGs
```

- [ ] **Step 2: Create `src/algorithmic_drift/visualizations.ipynb`**

Kernel `python3` (match `runner.ipynb` metadata). Cells:

Cell 0 (markdown): title "Residual visualizations" + note: run top-to-bottom from `src/algorithmic_drift/`; CPU-only; regenerates `figs/ttest_{control,split1,split1a,split2}.png`; plotting logic lives in `visualizations.py` (tests in `tests/test_visualizations.py`).

Cell 1 (code) — imports and paths:

```python
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

import data_io, variables, residuals, visualizations
from data_io import load_df_bypost, get_control_split
from variables import group_order, date_policy1, date_policy2, earliest_before1, earliest_before2
from residuals import load_residuals, split_dates
from visualizations import (ttest_table_control, ttest_table_by_before,
                            plot_control_figure, plot_barchart)

DATA_DIR = Path.cwd().parent.parent / "data"
FIGS_DIR = DATA_DIR.parent / "figs"
```

Cell 2 (code): `df_bypost = load_df_bypost(DATA_DIR)`

Cell 3 (code) — control split:

```python
data_before, data_after = get_control_split(df_bypost)
split_before = str(pd.to_datetime('2024-07-01'))
control_residuals = load_residuals(group_order, [split_before], DATA_DIR)
res_control = {g: cell[split_before] for g, cell in control_residuals.items()}

df_ttest_control = ttest_table_control(res_control, data_before, data_after,
                                       n_groups=len(group_order))
fig = plot_control_figure(df_ttest_control, res_control)
fig.savefig(FIGS_DIR / "ttest_control.png", bbox_inches='tight', dpi=800)
```

Cell 4 (code) — split 1:

```python
befores1 = [str(b) for b in split_dates(earliest_before1, date_policy1)]
residuals1 = load_residuals(group_order, befores1, DATA_DIR)

df_ttest1 = ttest_table_by_before(residuals1, df_bypost,
                                  policy_date=date_policy1, n_groups=len(group_order))
fig = plot_barchart(df_ttest1)
fig.savefig(FIGS_DIR / "ttest_split1.png", bbox_inches='tight', dpi=800)
```

Cell 5 (code) — split 1a (2 groups → Bonferroni ×2, Review Focus #3):

```python
befores1a = [str(b) for b in split_dates(earliest_before1, date_policy1, freq='7D')[:4][1:]]
residuals1a = load_residuals(['zionist', 'palestine'], befores1a, DATA_DIR, suffix='_a')

df_ttest1a = ttest_table_by_before(residuals1a, df_bypost,
                                   policy_date=date_policy1, n_groups=2)
fig = plot_barchart(df_ttest1a)
fig.savefig(FIGS_DIR / "ttest_split1a.png", bbox_inches='tight', dpi=800)
```

Cell 6 (code) — split 2 (pickles live under `DATA_DIR/"split2"`):

```python
befores2 = [str(b) for b in split_dates(earliest_before2, date_policy2)]
residuals2 = load_residuals(group_order, befores2, DATA_DIR / "split2")

df_ttest2 = ttest_table_by_before(residuals2, df_bypost,
                                  policy_date=date_policy2, n_groups=len(group_order))
fig = plot_barchart(df_ttest2)
fig.savefig(FIGS_DIR / "ttest_split2.png", bbox_inches='tight', dpi=800)
```

- [ ] **Step 3: Verify the notebook is valid JSON** (the original GitHub failure mode)

```bash
.venv/bin/python -c "
import json
nb = json.load(open('src/algorithmic_drift/visualizations.ipynb'))
assert nb['nbformat'] == 4 and len(nb['cells']) == 7
print('notebook JSON valid,', len(nb['cells']), 'cells')
"
```

Expected: prints `notebook JSON valid, 7 cells`.

- [ ] **Step 4: Execute the notebook end-to-end via an exec harness** (no nbconvert in `.venv`; the harness runs the exact cell sources)

Write `/tmp/run_vis_notebook.py`:

```python
import json, os, sys
os.environ.setdefault("MPLBACKEND", "Agg")
os.chdir("src/algorithmic_drift")          # run from repo root
sys.path.insert(0, os.getcwd())           # notebooks put their dir on sys.path
nb = json.load(open("visualizations.ipynb"))
ns = {}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    exec(compile("".join(cell["source"]), f"cell{i}", "exec"), ns)
print("notebook executed OK")
```

Run: `.venv/bin/python /tmp/run_vis_notebook.py` (from repo root)
Expected: `notebook executed OK` (a few `MISSING residuals ...` warnings are expected for split2's missing cells).

- [ ] **Step 5: Verify the figures**

```bash
ls -la figs/*.png
.venv/bin/python -c "
from PIL import Image
for f in ['ttest_control', 'ttest_split1', 'ttest_split1a', 'ttest_split2']:
    im = Image.open(f'figs/{f}.png')
    print(f, im.size)
" 2>/dev/null || file figs/*.png
```

Expected: all four PNGs exist, timestamps are today, sizes are plausible (control ≈ wide 2-panel; barcharts ≈ 8×4in @ 800dpi → several thousand px wide). If PIL is unavailable, `file figs/*.png` is enough. Then visually spot-check `figs/ttest_split1.png` against `figs/archive_2025-04/ttest_split1.png` (same layout; t-stats will differ slightly because the residuals were recomputed with the fixed pipeline).

- [ ] **Step 6: Commit**

```bash
git add src/algorithmic_drift/visualizations.ipynb
git commit -m "feat: add visualizations driver notebook regenerating split t-test figures"
```

(Do NOT commit `figs/` — gitignored by design; the archived originals stay local.)

---

## Out of scope (per spec)

- `figs/residuals_compared.png` — generation code never existed in the repo.
- EDA figures — `eda.ipynb` keeps that code.
- Changes to `get_residuals.ipynb` or the extraction pipeline.