# utils/decompose_precompute.py
from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd

from utils.timefeatures import time_features
from utils.ewt_tools import EWT1D, make_valid_mask, estimate_n_comp_peak_principle


@dataclass
class PrecomputeNPZConfig:
    # data io
    csv_path: str
    output_dir: str

    # column names
    date_col: str = "date"
    target_col: str = "OT"

    # window sizes
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 96

    # split ratios (must match Dataset_Custom)
    train_ratio: float = 0.7
    test_ratio: float = 0.2

    # time encoding
    timeenc: int = 1
    freq: str = "30min"

    # decomposition (train only)
    region_ratio: float = 0.5
    n_comp: Optional[int] = None
    max_comp: int = 6
    ewt_kwargs: Optional[Dict] = None


def _split_borders(T: int, seq_len: int, train_ratio: float, test_ratio: float):
    """Identical to Dataset_Custom."""
    num_train = int(T * train_ratio)
    num_test = int(T * test_ratio)
    num_vali = T - num_train - num_test
    border1s = [0, num_train - seq_len, T - num_test - seq_len]
    border2s = [num_train, num_train + num_vali, T]
    return num_train, num_vali, num_test, border1s, border2s


def _fit_scaler(train_values: np.ndarray) -> Tuple[float, float]:
    mean = float(np.mean(train_values))
    std = float(np.std(train_values) + 1e-8)
    return mean, std


def _scale(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (values - mean) / std


def _build_stamp(df_raw: pd.DataFrame, border1: int, border2: int,
                 date_col: str, timeenc: int, freq: str) -> np.ndarray:
    """Identical to Dataset_Custom: stamp is built on [border1:border2]."""
    df_stamp = df_raw[[date_col]].iloc[border1:border2].copy()
    df_stamp[date_col] = pd.to_datetime(df_stamp[date_col])

    if timeenc == 0:
        df_stamp["month"] = df_stamp[date_col].apply(lambda x: x.month)
        df_stamp["day"] = df_stamp[date_col].apply(lambda x: x.day)
        df_stamp["weekday"] = df_stamp[date_col].apply(lambda x: x.weekday())
        df_stamp["hour"] = df_stamp[date_col].apply(lambda x: x.hour)
        data_stamp = df_stamp.drop(columns=[date_col]).values
    elif timeenc == 1:
        data_stamp = time_features(pd.to_datetime(df_stamp[date_col].values), freq=freq)
        data_stamp = data_stamp.transpose(1, 0)  # [L, d_mark]
    else:
        raise ValueError(f"Unsupported timeenc={timeenc}")

    return data_stamp.astype(np.float32)


def _make_windows(seg_1d: np.ndarray, stamp: np.ndarray,
                  seq_len: int, label_len: int, pred_len: int):
    """
    seg_1d: [L_seg]
    stamp: [L_seg, d_mark]
    """
    L = len(seg_1d)
    N = L - seq_len - pred_len + 1  # identical to Dataset_Custom __len__
    if N <= 0:
        raise ValueError(f"Segment too short: L={L}, seq_len={seq_len}, pred_len={pred_len}")

    d_mark = stamp.shape[1]
    x = np.zeros((N, seq_len, 1), dtype=np.float32)
    y = np.zeros((N, label_len + pred_len, 1), dtype=np.float32)
    x_mark = np.zeros((N, seq_len, d_mark), dtype=np.float32)
    y_mark = np.zeros((N, label_len + pred_len, d_mark), dtype=np.float32)

    for i in range(N):
        s_begin = i
        s_end = i + seq_len
        r_begin = s_end - label_len
        r_end = r_begin + label_len + pred_len

        x[i, :, 0] = seg_1d[s_begin:s_end]
        y[i, :, 0] = seg_1d[r_begin:r_end]

        x_mark[i] = stamp[s_begin:s_end]
        y_mark[i] = stamp[r_begin:r_end]

    return x, y, x_mark, y_mark


def precompute_npz(cfg: PrecomputeNPZConfig) -> Dict:
    """
    Generate:
      - train.npz: x,y,x_mark,y_mark,decomp_gt,decomp_mask
      - val.npz:   x,y,x_mark,y_mark
      - test.npz:  x,y,x_mark,y_mark
      - meta.json
    """
    os.makedirs(cfg.output_dir, exist_ok=True)

    df_raw = pd.read_csv(cfg.csv_path)
    if cfg.date_col not in df_raw.columns or cfg.target_col not in df_raw.columns:
        raise ValueError(f"CSV must contain columns [{cfg.date_col}, {cfg.target_col}], got {list(df_raw.columns)}")

    df_raw[cfg.date_col] = pd.to_datetime(df_raw[cfg.date_col])
    df_raw = df_raw.sort_values(cfg.date_col).reset_index(drop=True)

    y = df_raw[cfg.target_col].astype(np.float64).values
    T = len(y)

    num_train, num_vali, num_test, border1s, border2s = _split_borders(
        T, cfg.seq_len, cfg.train_ratio, cfg.test_ratio
    )

    mean, std = _fit_scaler(y[border1s[0]:border2s[0]])
    y_scaled = _scale(y, mean, std)

    # global train decomposition
    seg_train = y_scaled[border1s[0]:border2s[0]]  # [0:num_train]

    if cfg.n_comp is not None:
        n_comp = int(cfg.n_comp)
    else:
        n_comp = estimate_n_comp_peak_principle(seg_train, max_comp=cfg.max_comp)

    ewt_kwargs = cfg.ewt_kwargs or {
        "log": 0,
        "detect": "locmax",
        "completion": 1,
        "reg": "average",
        "lengthFilter": 10,
        "sigmaFilter": 5,
    }

    ewt_train, _, _ = EWT1D(seg_train, N=n_comp, **ewt_kwargs)
    ewt_train = ewt_train.astype(np.float32)  # [L_train, n_comp]

    mask_1d = make_valid_mask(cfg.seq_len, cfg.region_ratio).astype(np.int64)

    splits = {"train": 0, "val": 1, "test": 2}
    saved = {}

    for split_name, split_id in splits.items():
        border1 = border1s[split_id]
        border2 = border2s[split_id]

        seg = y_scaled[border1:border2]
        stamp = _build_stamp(df_raw, border1, border2, cfg.date_col, cfg.timeenc, cfg.freq)

        x, y_all, x_mark, y_mark = _make_windows(seg, stamp, cfg.seq_len, cfg.label_len, cfg.pred_len)
        out_path = os.path.join(cfg.output_dir, f"{split_name}.npz")

        if split_name == "train":
            Nw = x.shape[0]
            decomp_gt = np.zeros((Nw, cfg.seq_len, n_comp), dtype=np.float32)
            for i in range(Nw):
                decomp_gt[i] = ewt_train[i:i + cfg.seq_len, :]

            decomp_mask = np.tile(mask_1d[None, :], (Nw, 1))

            np.savez_compressed(
                out_path,
                x=x, y=y_all,
                x_mark=x_mark, y_mark=y_mark,
                decomp_gt=decomp_gt,
                decomp_mask=decomp_mask
            )
        else:
            np.savez_compressed(out_path, x=x, y=y_all, x_mark=x_mark, y_mark=y_mark)

        saved[split_name] = {
            "border1": int(border1),
            "border2": int(border2),
            "x_shape": list(x.shape),
            "y_shape": list(y_all.shape),
            "x_mark_shape": list(x_mark.shape),
            "y_mark_shape": list(y_mark.shape),
        }

    meta = {
        "csv_path": cfg.csv_path,
        "output_dir": cfg.output_dir,
        "date_col": cfg.date_col,
        "target_col": cfg.target_col,
        "seq_len": cfg.seq_len,
        "label_len": cfg.label_len,
        "pred_len": cfg.pred_len,
        "train_ratio": cfg.train_ratio,
        "test_ratio": cfg.test_ratio,
        "num_train": num_train,
        "num_val": num_vali,
        "num_test": num_test,
        "border1s": [int(x) for x in border1s],
        "border2s": [int(x) for x in border2s],
        "scaler": {"mean": mean, "std": std},
        "timeenc": cfg.timeenc,
        "freq": cfg.freq,
        "n_comp": n_comp,
        "region_ratio": cfg.region_ratio,
        "ewt_kwargs": ewt_kwargs,
        "saved": saved,
    }
    with open(os.path.join(cfg.output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta
