# scripts/convert_baseline_to_runs.py
"""
Convert TS-Lib baseline results into unified runs/<dataset>/<model>/ format.

Only edit TWO variables below:
    BASELINE_FOLDER_PATH
    OUTPUT_FOLDER_PATH
"""

import os
import re
import numpy as np
import argparse
from pathlib import Path
import shutil

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw_results",
        type=str,
        required=True,
        help="TS-Lib results folder"
    )

    parser.add_argument(
        "--baseline_runs",
        type=str,
        required=True,
        help="Where moved baseline folders are stored"
    )

    parser.add_argument(
        "--output_runs",
        type=str,
        required=True,
        help="Unified runs output folder"
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test"
    )

    return parser.parse_args()


# raw_BASELINE_FOLDER_PATH = Path(r"D:\TsLib\Time-Series-Library-main\results")
# new_baseline_folder_path = Path(r"D:\TsLib\Time-Series-Library-main\baseline_runs\AEMO_NSW")
# OUTPUT_FOLDER_PATH = r"D:\TsLib\Time-Series-Library-main\runs\AEMO_NSW"
# SPLIT = "test"   # usually test


# =========================================================
# helpers
# =========================================================

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def to_n_h_1(x: np.ndarray) -> np.ndarray:
    """
    Normalize baseline arrays to [N,H,1]
    """
    x = np.asarray(x)

    if x.ndim == 2:
        x = x[:, :, None]

    elif x.ndim == 3:
        if x.shape[-1] != 1:
            # use last channel for safety (S setting)
            x = x[:, :, -1:]

    else:
        raise ValueError(f"Unsupported shape {x.shape}")

    return x.astype(np.float32)


def infer_model_name(folder_name: str) -> str:
    """
    Extract model name from TS-Lib folder.

    Example:
    long_term_forecast_DLinear_...
    → DLinear
    """
    m = re.match(r"long_term_forecast_([^_]+)_", folder_name)
    if m:
        return m.group(1)
    return folder_name


def infer_LH(folder_name: str):
    """
    Extract L/H from sl96_pl96
    """
    m = re.search(r"sl(\d+)_pl(\d+)", folder_name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def save_all(out_dir: str, pred: np.ndarray, true: np.ndarray):
    ensure_dir(out_dir)

    pred = to_n_h_1(pred)
    true = to_n_h_1(true)

    # unified npz
    np.savez_compressed(
        os.path.join(out_dir, f"{SPLIT}_outputs.npz"),
        pred_base=pred,
        pred_pir=pred,
        gt=true,
    )

    # raw files for alignment check
    np.save(os.path.join(out_dir, "pred.npy"), pred)
    np.save(os.path.join(out_dir, "true.npy"), true)

    print(f"[save] {out_dir}")
    print(f"       pred {pred.shape}  true {true.shape}  mean={pred.mean():.3f}")


# =========================================================
# main
# =========================================================

def main():

    args = parse_args()

    raw_BASELINE_FOLDER_PATH = Path(args.raw_results)
    new_baseline_folder_path = Path(args.baseline_runs)
    OUTPUT_FOLDER_PATH = args.output_runs

    new_baseline_folder_path.mkdir(parents=True, exist_ok=True)

    for item in raw_BASELINE_FOLDER_PATH.iterdir():
        dest = new_baseline_folder_path / item.name
        shutil.move(str(item), str(dest))

    print("Move finished.")

    global SPLIT
    SPLIT = args.split

    if not os.path.isdir(new_baseline_folder_path):
        raise FileNotFoundError(new_baseline_folder_path)

    subdirs = [
        os.path.join(new_baseline_folder_path, d)
        for d in os.listdir(new_baseline_folder_path)
        if os.path.isdir(os.path.join(new_baseline_folder_path, d))
    ]

    print(f"[scan] {len(subdirs)} baseline folders")

    converted = 0

    for d in sorted(subdirs):

        name = os.path.basename(d)

        pred_path = os.path.join(d, "pred.npy")
        true_path = os.path.join(d, "true.npy")

        if not os.path.exists(pred_path) or not os.path.exists(true_path):
            print(f"[skip] {name} (missing pred/true)")
            continue

        pred = np.load(pred_path)
        true = np.load(true_path)

        if pred.shape[0] != true.shape[0]:
            print(f"[skip] {name} shape mismatch")
            continue

        model = infer_model_name(name)

        lh = infer_LH(name)
        if lh:
            L, H = lh
            model = f"{model}_L{L}H{H}"

        out_dir = os.path.join(OUTPUT_FOLDER_PATH, model)

        save_all(out_dir, pred, true)

        converted += 1

    print(f"\n[done] converted {converted} models → {OUTPUT_FOLDER_PATH}")


if __name__ == "__main__":
    main()
