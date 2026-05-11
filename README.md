# Decompose–Learn–Revise: Robust Univariate Time Series Forecasting

This repository contains the reference implementation for our forecasting framework that integrates:

- **BRDL (Padding-free Robust Decomposition Learning)**: series-level adaptive decomposition with boundary-free supervision to avoid padding-induced distortions.
- **Selective Learning (SL)**: timestep-level masking to reduce overfitting to uncertain/anomalous steps.
- **PIR-style Revision (PIR)**: post-inference residual revision via similarity-guided retrieval from a residual bank.

The codebase is built on top of the **Time-Series-Library** style project structure and provides end-to-end pipelines for:
data curation → NPZ generation (+ proxy) → training/testing → evaluation/plots.

---

## Project Structure

Key directories and scripts:

- `dataset/`
  - `data_sample_npz/<DATASET_NAME>/{train.npz,val.npz,test.npz,meta.json}`
  - `data_sample_npz/<DATASET_NAME>/proxy/` (e.g., Lasso proxy `.npz`)
- `models/`
  - Baselines: `Autoformer.py`, `iTransformer.py`, `PatchTST.py`, `DLinear.py`, etc.
  - Ours: `ProposedModel.py`, `Our_iTransformer.py`
- `utils/`
  - Decomposition: `ewt_tools.py`, `decompose_precompute.py`
  - Proxy: `lasso_proxy.py`
  - PIR: `pir_module.py`
  - Loss/mask: `losses.py`, `masking.py`, `uncertainty_estimator.py`
- `selective_learning/`
  - `uncertainty_mask.py`
- `scripts/`
  - Training/testing: `train_ours.py`, `test_ours.py`, `test_lasso.py`, `run_step5_pir.py`
  - Evaluation: `eval_runs.py`, `eval_runs_dataset.py`, `rebuild_metrics_norm_and_plots.py`
  - Data: `gen_npz_and_check.py`, `gen_npz_and_check.py`
- Repro orchestration (Windows):
  - `master_run_all.bat`, `run_all_*.bat`, `_runlist_all.txt`
- Plotting for paper:
  - `plots_for_section5_datasets.py`, `plots_for_writing.py`
- Environment:
  - `requirements.txt`, `Dockerfile`, `docker-compose.yml`

---

## Installation

### Option A: Conda / venv (recommended)

```bash
pip install -r requirements.txt