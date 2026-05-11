# from __future__ import annotations
#
# import os
# import json
# import glob
# from dataclasses import dataclass
# from typing import Dict, List, Tuple, Optional
#
# import numpy as np
#
# # matplotlib only
# import matplotlib.pyplot as plt
#
#
# # =========================
# # User-configurable paths
# # =========================
# RUNS_ROOT = r"D:\TsLib\Time-Series-Library-main\runs"
# NPZ_META_ROOT = r"D:\TsLib\Time-Series-Library-main\dataset\data_sample_npz"
#
# SPLIT = "test"  # only test requested
# SEED = 20260222
# N_PLOTS_PER_DATASET = 10
# MAX_MODELS_IN_LEGEND = 30  # safety
#
#
# # =========================
# # Meta reading / normalization
# # =========================
# def _load_json(path: str) -> dict:
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)
#
#
# def _find_dataset_meta(dataset_name: str) -> str:
#     """
#     Expected: <NPZ_META_ROOT>/<dataset_name>/meta.json
#     """
#     meta_path = os.path.join(NPZ_META_ROOT, dataset_name, "meta.json")
#     if not os.path.exists(meta_path):
#         raise FileNotFoundError(f"meta.json not found: {meta_path}")
#     return meta_path
#
#
# def _extract_scaler_params(meta: dict) -> Tuple[float, float]:
#     """
#     We need mean/std used by Dataset_Custom scaling (train-fitted).
#     Your meta.json format may differ across your precompute pipeline.
#     This function tries multiple common keys.
#
#     Returns:
#       (mean, std) as float
#     "scaler": {
#         "mean": 6656.538289226787,
#         "std": 1324.0310760580628
#     },
#     """
#     # Try common patterns
#     # candidates = [
#     #     ()
#     #     ("mean", "std"),
#     #     ("data_mean", "data_std"),
#     #     ("scaler_mean", "scaler_std"),
#     #     ("train_mean", "train_std"),
#     #     ("mu", "sigma"),
#     # ]
#     # for mk, sk in candidates:
#     #     if mk in meta and sk in meta:
#     #         m, s = meta[mk], meta[sk]
#     #         if np.isscalar(m) and np.isscalar(s):
#     #             s = float(s)
#     #             if s <= 0:
#     #                 raise ValueError(f"Invalid std in meta: {sk}={s}")
#     #             return float(m), s
#     # meta
#     # Sometimes saved as nested scaler object
#     # e.g. meta["scaler"] = {"mean":..., "std":...}
#     sc = meta["scaler"]
#     m, s = sc['mean'], sc['std']
#
#     return float(m), float(s)
#
#
# def to_normalized(x: np.ndarray, mean: float, std: float) -> np.ndarray:
#     return (x - mean) / std
#
#
# # =========================
# # Metrics
# # =========================
# def mae(a: np.ndarray, b: np.ndarray) -> float:
#     return float(np.mean(np.abs(a - b)))
#
#
# def mse(a: np.ndarray, b: np.ndarray) -> float:
#     d = a - b
#     return float(np.mean(d * d))
#
#
# # =========================
# # IO helpers
# # =========================
# @dataclass
# class ModelResult:
#     dataset: str
#     model: str
#     split: str
#     npz_path: str
#     pred: np.ndarray  # inverse-space (raw)
#     gt: np.ndarray    # inverse-space (raw)
#
#
# def load_test_outputs(npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Expect keys:
#       pred_pir, gt
#     Shapes: [N, H, 1] (or [N,H])
#     """
#     pack = np.load(npz_path, allow_pickle=False)
#     if "pred_pir" not in pack or "gt" not in pack:
#         raise KeyError(f"Missing keys in {npz_path}. Need 'pred_pir' and 'gt'.")
#     pred = pack["pred_pir"].astype(np.float32)
#     gt = pack["gt"].astype(np.float32)
#
#     # Ensure shape [N,H,1] for plotting
#     if pred.ndim == 2:
#         pred = pred[:, :, None]
#     if gt.ndim == 2:
#         gt = gt[:, :, None]
#
#     if pred.shape != gt.shape:
#         raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape} in {npz_path}")
#
#     return pred, gt
#
#
# def scan_runs(runs_root: str, split: str = "test") -> List[ModelResult]:
#     """
#     Find: runs/<dataset>/<model>/<split>_outputs.npz
#     """
#     pattern = os.path.join(runs_root, "*", "*", f"{split}_outputs.npz")
#     paths = sorted(glob.glob(pattern))
#     out: List[ModelResult] = []
#     for p in paths:
#         model_dir = os.path.dirname(p)                 # runs/<dataset>/<model>
#         model_name = os.path.basename(model_dir)
#         dataset_name = os.path.basename(os.path.dirname(model_dir))
#         pred, gt = load_test_outputs(p)
#         out.append(ModelResult(
#             dataset=dataset_name,
#             model=model_name,
#             split=split,
#             npz_path=p,
#             pred=pred,
#             gt=gt
#         ))
#     return out
#
#
# # =========================
# # Plotting
# # =========================
# def plot_random_samples_one_dataset(
#     dataset: str,
#     items: List[ModelResult],
#     mean: float,
#     std: float,
#     out_dir: str,
#     n_samples: int,
#     seed: int,
# ):
#     """
#     For a dataset, draw n_samples random sample idx (fixed seed),
#     plot gt + all models' pred_pir on normalized scale.
#     """
#     os.makedirs(out_dir, exist_ok=True)
#
#     # assume all have same N,H
#     N = items[0].gt.shape[0]
#     H = items[0].gt.shape[1]
#
#     rng = np.random.RandomState(seed)
#     if N <= n_samples:
#         idxs = list(range(N))
#     else:
#         idxs = rng.choice(N, size=n_samples, replace=False).tolist()
#
#     x_axis = np.arange(H)
#
#     # Sort models for stable legend ordering
#     items_sorted = sorted(items, key=lambda z: z.model)
#
#     for rank, idx in enumerate(idxs):
#         plt.figure(figsize=(12, 6))
#         # GT
#         gt = to_normalized(items_sorted[0].gt[idx, :, 0], mean, std)
#         plt.plot(x_axis, gt, label="GT", linewidth=2.5)
#
#         # preds
#         # (avoid enormous legend if too many)
#         for j, it in enumerate(items_sorted):
#             pred = to_normalized(it.pred[idx, :, 0], mean, std)
#             plt.plot(x_axis, pred, label=it.model if j < MAX_MODELS_IN_LEGEND else None, linewidth=1.2)
#
#         plt.title(f"{dataset} | normalized | sample_idx={idx}")
#         plt.xlabel("Horizon step")
#         plt.ylabel("Value (normalized)")
#         plt.grid(True, alpha=0.3)
#
#         if len(items_sorted) <= MAX_MODELS_IN_LEGEND:
#             plt.legend(loc="best", fontsize=8)
#         else:
#             plt.legend(loc="best", fontsize=8, ncol=2)
#
#         out_path = os.path.join(out_dir, f"sample_{rank:02d}_idx{idx}.png")
#         plt.tight_layout()
#         plt.savefig(out_path, dpi=150)
#         plt.close()
#
#
# # =========================
# # Main
# # =========================
# def main():
#     print(f"[scan] runs_root={RUNS_ROOT} split={SPLIT}")
#     all_items = scan_runs(RUNS_ROOT, split=SPLIT)
#     if not all_items:
#         raise FileNotFoundError(f"No {SPLIT}_outputs.npz found under: {RUNS_ROOT}")
#
#     # group by dataset
#     by_ds: Dict[str, List[ModelResult]] = {}
#     for it in all_items:
#         by_ds.setdefault(it.dataset, []).append(it)
#
#     # build metrics table rows
#     rows: List[Dict[str, object]] = []
#
#     for ds, items in sorted(by_ds.items(), key=lambda x: x[0]):
#         meta_path = _find_dataset_meta(ds)
#         meta = _load_json(meta_path)
#         mean, std = _extract_scaler_params(meta)
#
#         print(f"\n[dataset] {ds}")
#         print(f"  meta={meta_path}")
#         print(f"  scaler mean/std = {mean:.6f} / {std:.6f}")
#         print(f"  models = {len(items)}")
#
#         # metrics for each model
#         for it in sorted(items, key=lambda z: z.model):
#             pred_n = to_normalized(it.pred, mean, std)
#             gt_n = to_normalized(it.gt, mean, std)
#
#             row = {
#                 "dataset": ds,
#                 "model": it.model,
#                 "split": it.split,
#                 "MAE_norm": mae(pred_n, gt_n),
#                 "MSE_norm": mse(pred_n, gt_n),
#                 "N": int(it.gt.shape[0]),
#                 "H": int(it.gt.shape[1]),
#                 "npz_path": it.npz_path,
#             }
#             rows.append(row)
#
#         # plots: 10 random samples / dataset, normalized
#         plots_dir = os.path.join(RUNS_ROOT, ds, "_plots_norm")
#         plot_random_samples_one_dataset(
#             dataset=ds,
#             items=items,
#             mean=mean,
#             std=std,
#             out_dir=plots_dir,
#             n_samples=N_PLOTS_PER_DATASET,
#             seed=SEED,
#         )
#         print(f"  [plot] saved -> {plots_dir} (n={N_PLOTS_PER_DATASET}, seed={SEED})")
#
#     # save big table
#     out_csv = os.path.join(RUNS_ROOT, f"metrics_{SPLIT}_normalized.csv")
#     # stable column order
#     cols = ["dataset", "model", "split", "MAE_norm", "MSE_norm", "N", "H", "npz_path"]
#     with open(out_csv, "w", encoding="utf-8") as f:
#         f.write(",".join(cols) + "\n")
#         for r in rows:
#             f.write(",".join(str(r[c]) for c in cols) + "\n")
#
#     print(f"\n[done] metrics saved: {out_csv}")
#     print(f"[done] plots saved under: runs/<dataset>/_plots_norm/")
#
#
# if __name__ == "__main__":
#     main()


# -*- coding: utf-8 -*-
"""
Evaluate normalized MAE/RMSE (normalize by global mean/std from meta.json),
and plot per-dataset 10 random test samples (1D horizon curves).

Assumptions (confirmed):
- runs/<dataset>/<model>/test_outputs.npz contains keys: pred_pir, gt
- pred_pir, gt are 1D forecasts (H horizon). Shapes may vary; we will coerce to [N,H,1].
- normalization: global mean/std from dataset/data_sample_npz/<dataset>/meta.json
- metrics computed AFTER normalizing pred and gt by (x-mean)/std
"""

from __future__ import annotations

import os
import json
import csv
import math
import random
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# User config
# -----------------------------
RUNS_ROOT = r"D:\TsLib\Time-Series-Library-main\runs_big"
NPZ_ROOT  = r"D:\TsLib\Time-Series-Library-main\dataset\data_sample_npz"

SEED = 42
N_PLOTS_PER_DATASET = 20

# If you have too many models, you can limit plotted models:
#   None => plot all models
#   int  => plot top-K (by MAE_norm) + always include models whose names contain "ours"
PLOT_TOPK: Optional[int] = 12   # e.g. 12

# Always include these model name substrings in plots even if not in topK:
ALWAYS_INCLUDE_SUBSTR = ["ours"]

# Plot style
FIG_DPI = 200
FIGSIZE = (12, 5)


# -----------------------------
# Helpers
# -----------------------------
def _safe_mkdir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_global_mean_std(meta: Dict, meta_path: str) -> Tuple[float, float]:
    """
    Robust extraction of global mean/std from meta.json.
    You confirmed it's global mean. We still add fallbacks.
    """
    # Common patterns
    # 1) meta["scaler"]["mean"], meta["scaler"]["std"]
    if isinstance(meta.get("scaler", None), dict):
        sc = meta["scaler"]
        if "mean" in sc and "std" in sc:
            mean = float(sc["mean"])
            std  = float(sc["std"])
            if std <= 0:
                raise ValueError(f"Invalid std<=0 in {meta_path}: {std}")
            return mean, std

    # 2) meta["mean"], meta["std"]
    if "mean" in meta and "std" in meta:
        mean = float(meta["mean"])
        std  = float(meta["std"])
        if std <= 0:
            raise ValueError(f"Invalid std<=0 in {meta_path}: {std}")
        return mean, std

    # 3) meta["global_mean"], meta["global_std"]
    if "global_mean" in meta and "global_std" in meta:
        mean = float(meta["global_mean"])
        std  = float(meta["global_std"])
        if std <= 0:
            raise ValueError(f"Invalid std<=0 in {meta_path}: {std}")
        return mean, std

    raise KeyError(
        f"Cannot find global mean/std in meta.json: {meta_path}. "
        f"Available keys: {list(meta.keys())}"
    )


def _coerce_to_NH1(x: np.ndarray, name: str, npz_path: str) -> np.ndarray:
    """
    Coerce array to shape [N,H,1] for consistent metrics/plotting.
    Acceptable inputs:
      - [N,H] -> [N,H,1]
      - [N,H,1] -> keep
      - [N,H,C] with C==1 -> keep
      - [H] -> [1,H,1] (rare; but handle)
    """
    if x.ndim == 1:
        x = x[None, :, None]
    elif x.ndim == 2:
        x = x[:, :, None]
    elif x.ndim == 3:
        if x.shape[-1] != 1:
            raise ValueError(
                f"{name} last dim must be 1 for 1D forecast, got {x.shape} in {npz_path}"
            )
    else:
        raise ValueError(f"{name} has unsupported ndim={x.ndim}, shape={x.shape} in {npz_path}")
    return x.astype(np.float32)


def _load_pred_gt(test_outputs_path: str) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(test_outputs_path, allow_pickle=True)
    if "pred_pir" not in data or "gt" not in data:
        raise KeyError(f"Missing pred_pir/gt in {test_outputs_path}. Keys={list(data.keys())}")
    pred = _coerce_to_NH1(data["pred_pir"], "pred_pir", test_outputs_path)
    gt   = _coerce_to_NH1(data["gt"], "gt", test_outputs_path)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch pred {pred.shape} vs gt {gt.shape} in {test_outputs_path}")
    return pred, gt


def _compute_norm_metrics(pred: np.ndarray, gt: np.ndarray, mean: float, std: float) -> Dict[str, float]:
    """
    Normalize pred/gt by global mean/std, then compute MAE, MSE, RMSE.
    """
    pred_n = (pred - mean) / std
    gt_n   = (gt   - mean) / std
    err = pred_n - gt_n
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(math.sqrt(mse))
    return {"MAE_norm": mae, "MSE_norm": mse, "RMSE_norm": rmse}


def _scan_runs(runs_root: str) -> Dict[str, Dict[str, str]]:
    """
    Return mapping:
      datasets[dataset][model] = path_to_test_outputs_npz
    """
    datasets: Dict[str, Dict[str, str]] = {}
    if not os.path.isdir(runs_root):
        raise FileNotFoundError(f"RUNS_ROOT not found: {runs_root}")

    for ds in sorted(os.listdir(runs_root)):
        ds_dir = os.path.join(runs_root, ds)
        if not os.path.isdir(ds_dir):
            continue
        models: Dict[str, str] = {}
        for model in sorted(os.listdir(ds_dir)):
            model_dir = os.path.join(ds_dir, model)
            if not os.path.isdir(model_dir):
                continue
            npz_path = os.path.join(model_dir, "test_outputs.npz")
            if os.path.isfile(npz_path):
                models[model] = npz_path
        if models:
            datasets[ds] = models
    return datasets


def _select_models_for_plot(
    ds: str,
    per_model_metrics: Dict[str, Dict[str, float]],
    topk: Optional[int],
    always_substr: List[str],
) -> List[str]:
    all_models = list(per_model_metrics.keys())
    if topk is None or topk >= len(all_models):
        return sorted(all_models)

    # rank by MAE_norm ascending
    ranked = sorted(all_models, key=lambda m: per_model_metrics[m]["MAE_norm"])
    selected = ranked[:topk]

    # ensure always include "ours" etc.
    for m in all_models:
        low = m.lower()
        if any(s in low for s in [x.lower() for x in always_substr]):
            if m not in selected:
                selected.append(m)

    # keep stable order: first ranked, then appended extras in alpha order
    extras = [m for m in selected if m not in ranked[:topk]]
    selected = ranked[:topk] + sorted(extras)
    return selected


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    datasets = _scan_runs(RUNS_ROOT)
    if not datasets:
        raise RuntimeError(f"No datasets found under runs root: {RUNS_ROOT}")

    all_rows: List[Dict[str, object]] = []

    for ds, models in datasets.items():
        meta_path = os.path.join(NPZ_ROOT, ds, "meta.json")
        if not os.path.isfile(meta_path):
            # If your dataset naming differs between runs and NPZ_ROOT, you must unify it.
            raise FileNotFoundError(
                f"meta.json not found for dataset '{ds}'. Expected: {meta_path}"
            )
        meta = _load_json(meta_path)
        mean, std = _extract_global_mean_std(meta, meta_path)

        # Compute per-model metrics
        per_model_metrics: Dict[str, Dict[str, float]] = {}
        per_model_predgt: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        for model, npz_path in models.items():
            pred, gt = _load_pred_gt(npz_path)
            mets = _compute_norm_metrics(pred, gt, mean, std)
            per_model_metrics[model] = mets
            per_model_predgt[model] = (pred, gt)

            all_rows.append({
                "dataset": ds,
                "model": model,
                "MAE_norm": mets["MAE_norm"],
                "RMSE_norm": mets["RMSE_norm"],
                "MSE_norm": mets["MSE_norm"],
                "N": int(pred.shape[0]),
                "H": int(pred.shape[1]),
                "test_outputs_path": npz_path,
                "meta_path": meta_path,
                "mean": mean,
                "std": std,
            })

        # Save per-dataset metrics CSV
        eval_dir = os.path.join(RUNS_ROOT, ds, "_eval")
        _safe_mkdir(eval_dir)
        out_csv = os.path.join(eval_dir, f"metrics_norm_seed{SEED}.csv")
        ds_rows = [r for r in all_rows if r["dataset"] == ds]
        ds_rows_sorted = sorted(ds_rows, key=lambda r: float(r["MAE_norm"]))

        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset","model","MAE_norm","RMSE_norm","MSE_norm","N","H",
                    "mean","std","meta_path","test_outputs_path"
                ],
            )
            w.writeheader()
            for r in ds_rows_sorted:
                w.writerow(r)

        # Plot 10 random samples (H curve)
        plot_dir = os.path.join(eval_dir, "plots_norm")
        _safe_mkdir(plot_dir)

        # Choose models to plot
        models_for_plot = _select_models_for_plot(ds, per_model_metrics, PLOT_TOPK, ALWAYS_INCLUDE_SUBSTR)

        # Pick sample indices from test set
        # use gt from any model (all aligned)
        any_model = models_for_plot[0]
        _, gt_any = per_model_predgt[any_model]
        n_test = gt_any.shape[0]
        n_pick = min(N_PLOTS_PER_DATASET, n_test)
        idxs = np.random.choice(n_test, size=n_pick, replace=False)

        for rank_i, idx in enumerate(idxs):
            plt.figure(figsize=FIGSIZE)
            # Use gt normalized
            gt_curve = (gt_any[idx, :, 0] - mean) / std
            plt.plot(np.arange(1, gt_curve.shape[0] + 1), gt_curve, label="gt_norm")

            for m in models_for_plot:
                pred_m, _ = per_model_predgt[m]
                pred_curve = (pred_m[idx, :, 0] - mean) / std
                plt.plot(np.arange(1, pred_curve.shape[0] + 1), pred_curve, label=m)

            plt.xlabel("Horizon (t+1 ... t+H)")
            plt.ylabel("Value (normalized)")
            title = f"{ds} | sample_idx={int(idx)} | models={len(models_for_plot)}"
            plt.title(title)
            plt.legend(loc="best", fontsize=8)
            plt.tight_layout()
            fig_path = os.path.join(plot_dir, f"sample_{int(idx):05d}.png")
            plt.savefig(fig_path, dpi=FIG_DPI)
            plt.close()

        print(f"[OK] {ds}: saved metrics -> {out_csv}")
        print(f"[OK] {ds}: saved plots   -> {plot_dir}")

    # Save global summary CSV
    global_csv = os.path.join(RUNS_ROOT, "_metrics_norm_all_datasets.csv")
    all_rows_sorted = sorted(all_rows, key=lambda r: (r["dataset"], float(r["MAE_norm"])))

    with open(global_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset","model","MAE_norm","RMSE_norm","MSE_norm","N","H",
                "mean","std","meta_path","test_outputs_path"
            ],
        )
        w.writeheader()
        for r in all_rows_sorted:
            w.writerow(r)

    print(f"\n[OK] Global metrics saved -> {global_csv}")


if __name__ == "__main__":
    main()