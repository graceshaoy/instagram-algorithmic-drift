# Instagram Shadowbans: Testing for Algorithmic Changes in Treatment of 'Political' Content

This repository contains analysis code for _Instagram Shadowbans: Testing for Algorithmic Changes in Treatment of ‘Political’ Content_.

## Python files
**variables**: contains constants imported across notebooks
## Notebooks
**eda**: Exploratory data analysis of preliminary and final dataset <br>
**model_comparison**: Comparison of model architectures <br>
**src/algorithmic_drift/get_residuals** and **src/algorithmic_drift/runner**: Data drift and model drift tests and results (residual extraction lives in the tested `residuals` module; `runner.ipynb` drives all four splits) <br>
- The runner includes supplemental analysis of the second policy change, which was not included in the paper due to less data in the `after` set and closer time to data collection (so likes may not be stable).
- (The old root-level `residual_analysis.ipynb` was emptied in May 2025 and removed; its original content remains in git history at commit `e6a5a96`.)
