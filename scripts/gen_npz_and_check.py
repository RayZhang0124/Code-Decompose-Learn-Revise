# scripts/gen_npz_and_check.py
from __future__ import annotations

import os
import random
import numpy as np

from utils.decompose_precompute import PrecomputeNPZConfig, precompute_npz

# 你确认的 dataset_custom 位置（按你 repo 实际路径修改）
from data_provider.data_loader import Dataset_Custom


def _dummy_args():
    # Dataset_Custom 在 train 时可能访问 args.augmentation_ratio
    return type("obj", (), {"augmentation_ratio": 0})()


def check_consistency(csv_root: str, csv_name: str, npz_dir: str,
                      seq_len: int, label_len: int, pred_len: int,
                      freq: str, timeenc: int,
                      target: str = "OT",
                      n_checks: int = 50,
                      seed: int = 0):
    """
    Compare Dataset_Custom (csv) vs npz (precomputed) for train/val/test.
    Checks x, y, x_mark, y_mark at sampled indices.
    """
    rng = random.Random(seed)

    for split in ["train", "val", "test"]:
        ds = Dataset_Custom(
            args=_dummy_args(),
            root_path=csv_root,
            flag=split,
            size=(seq_len, label_len, pred_len),
            features="S",
            data_path=csv_name,
            target=target,
            scale=True,
            timeenc=timeenc,
            freq=freq,
        )

        pack = np.load(os.path.join(npz_dir, f"{split}.npz"))
        x_npz = pack["x"]
        y_npz = pack["y"]
        xm_npz = pack["x_mark"]
        ym_npz = pack["y_mark"]

        assert len(ds) == x_npz.shape[0], f"[{split}] len mismatch: ds={len(ds)} vs npz={x_npz.shape[0]}"

        # sample indices
        idxs = [0, len(ds)//2, len(ds)-1] if len(ds) >= 3 else list(range(len(ds)))
        while len(idxs) < min(n_checks, len(ds)):
            idxs.append(rng.randrange(0, len(ds)))
        idxs = idxs[:min(n_checks, len(ds))]

        for idx in idxs:
            x0, y0, xm0, ym0 = ds[idx]
            x1 = x_npz[idx]
            y1 = y_npz[idx]
            xm1 = xm_npz[idx]
            ym1 = ym_npz[idx]

            # float compare (scaling + float32)
            if not np.allclose(x0, x1, atol=1e-6):
                raise AssertionError(f"[{split}] x mismatch at idx={idx}")
            if not np.allclose(y0, y1, atol=1e-6):
                raise AssertionError(f"[{split}] y mismatch at idx={idx}")
            if not np.allclose(xm0, xm1, atol=1e-6):
                raise AssertionError(f"[{split}] x_mark mismatch at idx={idx}")
            if not np.allclose(ym0, ym1, atol=1e-6):
                raise AssertionError(f"[{split}] y_mark mismatch at idx={idx}")

        print(f"[OK] {split}: checked {len(idxs)} indices, all matched.")


if __name__ == "__main__":
    # ======= CONFIG YOU EDIT HERE =======
    CSV_PATH = r"./dataset/AEMO_2021_processed/AEMO_NSW1.csv"
    OUT_DIR = r"./dataset/AEMO_2021_processed_npz/AEMO_NSW1"

    SEQ_LEN = 96
    LABEL_LEN = 48
    PRED_LEN = 96

    FREQ = "30min"
    TIMEENC = 1  # minute-level
    TARGET = "OT"
    REGION_RATIO = 0.5

    # n_comp: set to 3 if fixed, else None for auto
    N_COMP = None

    # ===================================

    cfg = PrecomputeNPZConfig(
        csv_path=CSV_PATH,
        output_dir=OUT_DIR,
        date_col="date",
        target_col="OT",
        seq_len=SEQ_LEN,
        label_len=LABEL_LEN,
        pred_len=PRED_LEN,
        timeenc=TIMEENC,
        freq=FREQ,
        region_ratio=REGION_RATIO,
        n_comp=N_COMP,
        max_comp=6,
        ewt_kwargs=None,  # keep default completion=1
    )

    meta = precompute_npz(cfg)
    print("[DONE] NPZ generated. Now checking consistency...")

    csv_root = os.path.dirname(CSV_PATH)
    csv_name = os.path.basename(CSV_PATH)

    check_consistency(
        csv_root=csv_root,
        csv_name=csv_name,
        npz_dir=OUT_DIR,
        seq_len=SEQ_LEN,
        label_len=LABEL_LEN,
        pred_len=PRED_LEN,
        freq=FREQ,
        timeenc=TIMEENC,
        target=TARGET,
        n_checks=5,
        seed=0
    )

    print("[ALL PASS] NPZ <-> Dataset_Custom consistency verified.")
