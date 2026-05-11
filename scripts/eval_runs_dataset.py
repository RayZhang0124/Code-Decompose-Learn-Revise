# scripts/eval_runs_dataset.py
import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs_dir",
        type=str,
        required=True,
        help="runs/<dataset> directory"
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test"
    )

    parser.add_argument(
        "--n_plots",
        type=int,
        default=N_PLOTS
    )

    return parser.parse_args()

# =========================
# User config (edit only these)
# =========================
RUNS_DATASET_DIR = r"runs/AEMO_NSW"   # e.g., runs/AEMO_NSW, runs/ETTh1, ...
SPLIT = "test"                        # "test" or "val"
N_PLOTS = 10
RANDOM_SEED = 42
PRED_KEY = "pred_pir"                 # IMPORTANT: always read pred_pir
GT_KEY = "gt"
# =========================


def smape(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-8) -> float:
    """
    sMAPE (%) = mean( 2*|p-g| / (|p|+|g|+eps) ) * 100
    """
    num = 2.0 * np.abs(pred - gt)
    den = (np.abs(pred) + np.abs(gt) + eps)
    return float(np.mean(num / den) * 100.0)


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))


def to_n_h(pred: np.ndarray) -> np.ndarray:
    """
    accept [N,H,1] or [N,H] and return [N,H]
    """
    pred = np.asarray(pred)
    if pred.ndim == 3:
        pred = pred[:, :, 0]
    elif pred.ndim != 2:
        raise ValueError(f"Unsupported array shape: {pred.shape}")
    return pred.astype(np.float64)


def find_npz_files(runs_dataset_dir: str, split: str) -> list:
    pattern = os.path.join(runs_dataset_dir, "*", f"{split}_outputs.npz")
    files = sorted(glob.glob(pattern))
    return files


# def load_one(npz_path: str) -> tuple[str, np.ndarray, np.ndarray]:
def load_one(npz_path):
    model_name = os.path.basename(os.path.dirname(npz_path))
    pack = np.load(npz_path, allow_pickle=False)
    if PRED_KEY not in pack or GT_KEY not in pack:
        raise KeyError(f"{npz_path} missing keys: need {PRED_KEY} and {GT_KEY}, got {list(pack.keys())}")
    pred = to_n_h(pack[PRED_KEY])
    gt = to_n_h(pack[GT_KEY])
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch in {model_name}: pred {pred.shape} vs gt {gt.shape}")
    return model_name, pred, gt


def evaluate_all(runs_dataset_dir: str, split: str) -> pd.DataFrame:
    files = find_npz_files(runs_dataset_dir, split)
    if len(files) == 0:
        raise FileNotFoundError(f"No {split}_outputs.npz found under: {runs_dataset_dir}")

    # load reference gt (first model)
    ref_name, _, ref_gt = load_one(files[0])
    N, H = ref_gt.shape

    rows = []
    for fp in files:
        name, pred, gt = load_one(fp)

        # alignment sanity
        mse_to_ref = float(np.mean((gt - ref_gt) ** 2))
        rows.append({
            "model": name,
            "N": int(N),
            "H": int(H),
            "RMSE": rmse(pred, gt),
            "MAE": mae(pred, gt),
            "sMAPE(%)": smape(pred, gt),
            "gt_mse_to_ref": mse_to_ref,
            "npz_path": fp,
        })

    df = pd.DataFrame(rows).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    return df


def plot_samples(runs_dataset_dir: str, split: str, sample_indices: np.ndarray):
    files = find_npz_files(runs_dataset_dir, split)
    loaded = []
    ref_gt = None

    # load all once (N,H) arrays
    for fp in files:
        name, pred, gt = load_one(fp)
        loaded.append((name, pred))
        if ref_gt is None:
            ref_gt = gt

    plots_dir = os.path.join(runs_dataset_dir, f"plots_{split}")
    os.makedirs(plots_dir, exist_ok=True)

    # save sampled indices for reproducibility
    with open(os.path.join(plots_dir, "sample_indices.json"), "w", encoding="utf-8") as f:
        json.dump(sample_indices.tolist(), f, indent=2)

    H = ref_gt.shape[1]
    x = np.arange(H)

    for idx in sample_indices:
        plt.figure(figsize=(12, 5))
        plt.plot(x, ref_gt[idx], linewidth=2.0, label="GT")

        for name, pred in loaded:
            plt.plot(x, pred[idx], linewidth=1.2, label=name)

        plt.title(f"{split} sample_idx={idx}")
        plt.xlabel("horizon step")
        plt.ylabel("value (inverse-aligned)")
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()

        out_path = os.path.join(plots_dir, f"sample_{idx}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()

    print(f"[plots] saved {len(sample_indices)} figures -> {plots_dir}")


def main():

    args = parse_args()

    runs_dataset_dir = args.runs_dir
    split = args.split

    global N_PLOTS
    N_PLOTS = args.n_plots
    # runs_dataset_dir = RUNS_DATASET_DIR

    split = SPLIT

    print(f"[eval] runs_dataset_dir={runs_dataset_dir} split={split}")
    df = evaluate_all(runs_dataset_dir, split)

    # write metrics to dataset folder
    csv_path = os.path.join(runs_dataset_dir, f"metrics_{split}.csv")
    npy_path = os.path.join(runs_dataset_dir, f"metrics_{split}.npy")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    np.save(npy_path, df.to_dict(orient="list"))
    print(f"[save] {csv_path}")
    print(f"[save] {npy_path}")

    # print a compact leaderboard
    show_cols = ["model", "RMSE", "MAE", "sMAPE(%)", "gt_mse_to_ref"]
    print("\n== Leaderboard ==")
    print(df[show_cols].to_string(index=False))

    # plot random samples
    # use reference gt length
    first_npz = find_npz_files(runs_dataset_dir, split)[0]
    _, _, gt = load_one(first_npz)
    N = gt.shape[0]

    rng = np.random.default_rng(RANDOM_SEED)
    n_plots = min(N_PLOTS, N)
    sample_indices = rng.choice(np.arange(N), size=n_plots, replace=False)
    plot_samples(runs_dataset_dir, split, sample_indices)


if __name__ == "__main__":
    main()
