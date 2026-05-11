# scripts/test_lasso.py
import os
import json
import argparse
from typing import Tuple

import numpy as np
from sklearn.linear_model import Lasso

from data_provider.data_loader import Dataset_Custom_withDecomp


# -----------------------
# save (match your runs format)
# -----------------------
def save_outputs(save_dir: str, split: str,
                 pred_base: np.ndarray, pred_pir: np.ndarray, gt: np.ndarray):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{split}_outputs.npz")
    np.savez_compressed(out_path,
                        pred_base=pred_base.astype(np.float32),
                        pred_pir=pred_pir.astype(np.float32),
                        gt=gt.astype(np.float32))
    print(f"[save] {split}: {out_path}  "
          f"(pred_base={pred_base.shape} pred_pir={pred_pir.shape} gt={gt.shape})")


def to_n_h_1(x: np.ndarray) -> np.ndarray:
    """force shape [N,H,1]"""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x[:, :, None]
    elif x.ndim == 3:
        if x.shape[-1] != 1:
            x = x[:, :, -1:]
    else:
        raise ValueError(f"Unsupported shape {x.shape}")
    return x.astype(np.float32)


# -----------------------
# Lasso proxy (your same logic)
# -----------------------
def fit_or_load_lasso_proxy(npz_root: str, alpha: float, seq_len: int, pred_len: int):
    """
    In-sample window-level Lasso proxy.
    Save to: <npz_root>/proxy/lasso_L{L}_H{H}_a{alpha}.npz
    """
    proxy_dir = os.path.join(npz_root, "proxy")
    os.makedirs(proxy_dir, exist_ok=True)
    ckpt = os.path.join(proxy_dir, f"lasso_L{seq_len}_H{pred_len}_a{alpha}.npz")

    if os.path.exists(ckpt):
        pack = np.load(ckpt, allow_pickle=False)
        W = pack["W"].astype(np.float32)
        b = pack["b"].astype(np.float32)
        return W, b, ckpt

    ds_train = Dataset_Custom_withDecomp(npz_root=npz_root, flag="train", return_dict=True, mmap=True)
    X = ds_train.x[:, :, 0]            # [N,L]
    Y = ds_train.y[:, -pred_len:, 0]   # [N,H]

    W = np.zeros((seq_len, pred_len), dtype=np.float32)
    b = np.zeros((pred_len,), dtype=np.float32)

    for h in range(pred_len):
        m = Lasso(alpha=alpha, max_iter=5000)
        m.fit(X, Y[:, h])
        W[:, h] = m.coef_.astype(np.float32)
        b[h] = float(m.intercept_)

    meta = {
        "seq_len": seq_len, "pred_len": pred_len, "alpha": alpha,
        "note": "in-sample window-level lasso; independent per horizon"
    }
    np.savez(ckpt, W=W, b=b, meta=json.dumps(meta))
    return W, b, ckpt


# -----------------------
# inverse helper (dataset exposes inverse_transform)
# -----------------------
def inverse_like_dataset(ds: Dataset_Custom_withDecomp, arr_n_h_1: np.ndarray) -> np.ndarray:
    """
    ds.inverse_transform expects 2D [N*H, C] typically.
    We reshape and inverse, then reshape back.
    """
    arr = to_n_h_1(arr_n_h_1)  # [N,H,1]
    n, h, c = arr.shape
    flat = arr.reshape(n * h, c)
    inv = ds.inverse_transform(flat)   # -> [N*H, C]
    inv = np.asarray(inv).reshape(n, h, c)
    return inv.astype(np.float32)


# -----------------------
# predict
# -----------------------
def lasso_predict_split(ds: Dataset_Custom_withDecomp, W: np.ndarray, b: np.ndarray, do_inverse: bool):
    """
    ds.x: [N,L,1]
    ds.y: [N, L+H, 1] (or similar), take last H as gt
    """
    X = ds.x[:, :, 0].astype(np.float32)                  # [N,L]
    gt = ds.y[:, -ds.pred_len:, 0].astype(np.float32)     # [N,H]
    pred = X @ W + b.reshape(1, -1)                       # [N,H]

    pred = to_n_h_1(pred)
    gt = to_n_h_1(gt)

    if do_inverse:
        pred = inverse_like_dataset(ds, pred)
        gt = inverse_like_dataset(ds, gt)

    return pred, gt


# -----------------------
# cli
# -----------------------
def parse_args():
    p = argparse.ArgumentParser("Test Lasso baseline (inverse) and dump to runs/<dataset>/<model>/*_outputs.npz")
    p.add_argument("--npz_root", type=str, required=True)
    p.add_argument("--dataset_name", type=str, required=True)   # e.g., AEMO_NSW1
    p.add_argument("--model_name", type=str, default=None)      # e.g., Lasso_L96H96_a1e-3
    p.add_argument("--alpha", type=float, default=1e-3)
    p.add_argument("--runs_root", type=str, default="runs")
    p.add_argument("--do_val", action="store_true")
    p.add_argument("--inverse", type=int, default=1, choices=[0, 1], help="1: inverse_transform outputs")
    return p.parse_args()


def main():
    args = parse_args()
    do_inverse = bool(args.inverse)

    # get L/H
    ds_train = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="train", return_dict=True, mmap=True)
    L = int(ds_train.seq_len)
    H = int(ds_train.pred_len)

    if args.model_name is None:
        args.model_name = f"Lasso_L{L}H{H}_a{args.alpha:g}"

    save_dir = os.path.join(args.runs_root, args.dataset_name, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"[run] save_dir = {save_dir}")

    # fit/load lasso on TRAIN windows
    W, b, ckpt = fit_or_load_lasso_proxy(args.npz_root, args.alpha, L, H)
    print(f"[lasso] ready: {ckpt}  W={W.shape} b={b.shape} inverse={do_inverse}")

    # val
    if args.do_val:
        ds_val = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="val", return_dict=True, mmap=True)
        pred_v, gt_v = lasso_predict_split(ds_val, W, b, do_inverse=do_inverse)
        mse_v = float(np.mean((pred_v - gt_v) ** 2))
        print(f"[val] mse={mse_v:.6f} pred={pred_v.shape} gt={gt_v.shape}")
        save_outputs(save_dir, "val", pred_v, pred_v, gt_v)

    # test
    ds_test = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="test", return_dict=True, mmap=True)
    pred_t, gt_t = lasso_predict_split(ds_test, W, b, do_inverse=do_inverse)
    mse_t = float(np.mean((pred_t - gt_t) ** 2))
    print(f"[test] mse={mse_t:.6f} pred={pred_t.shape} gt={gt_t.shape}")
    save_outputs(save_dir, "test", pred_t, pred_t, gt_t)

    print("[done] test_lasso finished.")


if __name__ == "__main__":
    main()
