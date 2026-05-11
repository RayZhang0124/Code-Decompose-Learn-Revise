# utils/lasso_proxy.py
from __future__ import annotations

import os
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')
try:
    from sklearn.linear_model import Lasso
except Exception as e:
    Lasso = None


@dataclass
class LassoProxyConfig:
    alpha: float = 1e-3         # L1 regularization strength
    fit_intercept: bool = True
    max_iter: int = 5000
    tol: float = 1e-4
    random_state: int = 2021


def _build_xy_from_series(
    y: np.ndarray, seq_len: int, pred_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    y: [T] or [T,1]
    Returns:
      X: [N, seq_len]
      Y: [N, pred_len]
    """
    y = np.asarray(y).reshape(-1)
    T = y.shape[0]
    N = T - seq_len - pred_len + 1
    if N <= 0:
        raise ValueError(f"T={T} too short for seq_len={seq_len}, pred_len={pred_len}")

    X = np.zeros((N, seq_len), dtype=np.float32)
    Y = np.zeros((N, pred_len), dtype=np.float32)
    for i in range(N):
        X[i] = y[i : i + seq_len]
        Y[i] = y[i + seq_len : i + seq_len + pred_len]
    return X, Y


def fit_lasso_proxy(
    y_train: np.ndarray,
    seq_len: int,
    pred_len: int,
    cfg: Optional[LassoProxyConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit multi-horizon Lasso proxy in-sample.

    Returns:
      W: [seq_len, pred_len]
      b: [pred_len]
    """
    if cfg is None:
        cfg = LassoProxyConfig()

    if Lasso is None:
        raise ImportError("scikit-learn not available. Please install sklearn or ask for numpy-only version.")

    X, Y = _build_xy_from_series(y_train, seq_len, pred_len)

    W = np.zeros((seq_len, pred_len), dtype=np.float32)
    b = np.zeros((pred_len,), dtype=np.float32)

    # Fit horizon-wise
    for h in range(pred_len):
        model = Lasso(
            alpha=cfg.alpha,
            fit_intercept=cfg.fit_intercept,
            max_iter=cfg.max_iter,
            tol=cfg.tol,
            random_state=cfg.random_state,
        )
        model.fit(X, Y[:, h])
        W[:, h] = model.coef_.astype(np.float32)
        b[h] = float(model.intercept_) if cfg.fit_intercept else 0.0

    return W, b


def save_lasso_proxy(out_path: str, W: np.ndarray, b: np.ndarray, meta: dict):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, W=W.astype(np.float32), b=b.astype(np.float32), **meta)


def load_lasso_proxy(path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    ckpt = np.load(path, allow_pickle=True)
    W = ckpt["W"].astype(np.float32)
    b = ckpt["b"].astype(np.float32)
    meta = {k: ckpt[k].item() if ckpt[k].ndim == 0 else ckpt[k] for k in ckpt.files if k not in ["W", "b"]}
    return W, b, meta


if __name__ == "__main__":
    # Minimal sanity test with synthetic data
    rng = np.random.default_rng(2021)
    T = 3000
    t = np.arange(T)
    trend = 0.001 * t
    season = 0.5 * np.sin(2 * np.pi * t / 48)
    spike = np.zeros_like(t, dtype=np.float32)
    spike[rng.choice(T, size=10, replace=False)] = 6.0
    y = (trend + season + spike + 0.05 * rng.standard_normal(T)).astype(np.float32)

    L, H = 96, 96
    W, b = fit_lasso_proxy(y, L, H, LassoProxyConfig(alpha=1e-3))
    X, Y = _build_xy_from_series(y, L, H)
    Yhat = X @ W + b[None, :]

    mse = np.mean((Yhat - Y) ** 2)
    # import matplotlib.pyplot as plt
    # for i in range(10, 18):
    #     plt.figure()
    #     plt.plot(Yhat[i], 'r')
    #     plt.plot(Y[i], 'b')
    #     plt.show()


    print(f"[lasso_proxy] sanity mse={mse:.6f}, W_shape={W.shape}, b_shape={b.shape}")
