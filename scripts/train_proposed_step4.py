# scripts/train_proposed_step4.py
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.ProposedModel import ProposedModel, ProposedConfig
from data_provider.data_loader import Dataset_Custom_withDecomp
from selective_learning.uncertainty_mask import UncertaintyMaskController, UncertaintyMaskConfig

# sklearn for in-sample lasso proxy
from sklearn.linear_model import Lasso

@torch.no_grad()
def compute_global_tau_a(model, dl, W, b, pred_len: int, r_a: float, device, max_batches: int = None):
    """
    Compute dataset-level tau_a for dist = |pred - y| - |y - y_lb|
    using current model parameters (typically after 0 or a few warmup steps).

    Returns:
        tau_a (float), and some stats dict.
    """
    model.eval()
    dist_buf = []

    for bi, batch in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break

        # move tensors (same as step3 style)
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        out = model(
            x=batch["x"],
            x_mark=batch["x_mark"],
            y_all=batch["y"],
            y_mark=batch["y_mark"],
            decomp_gt=batch.get("decomp_gt"),
            decomp_mask=batch.get("decomp_mask"),
            return_dict=True,
        )

        pred = out["pred"]  # [B,H,1]
        y_true = batch["y"][:, -pred_len:, :]  # [B,H,1]

        # lasso lower-bound prediction
        Xb = batch["x"].squeeze(-1)            # [B,L]
        y_lb = Xb @ W + b.unsqueeze(0)         # [B,H]

        res_model = (pred - y_true).abs().squeeze(-1)       # [B,H]
        res_lb = (y_true.squeeze(-1) - y_lb).abs()          # [B,H]
        dist = (res_model - res_lb).reshape(-1)             # [B*H]

        # drop nan/inf if any
        dist = dist[torch.isfinite(dist)]
        dist_buf.append(dist.detach().cpu())

    dist_all = torch.cat(dist_buf, dim=0)  # [num_points]
    tau_a = torch.quantile(dist_all, r_a).item()

    stats = {
        "n": int(dist_all.numel()),
        "mean": float(dist_all.mean().item()),
        "std": float(dist_all.std(unbiased=False).item()),
        "q05": float(torch.quantile(dist_all, 0.05).item()),
        "q50": float(torch.quantile(dist_all, 0.50).item()),
        "q95": float(torch.quantile(dist_all, 0.95).item()),
    }
    return tau_a, stats


def masked_mse(pred, y_true, keep_mask):
    # pred,y_true: [B,H,1]; keep_mask: [B,H]
    err2 = (pred.squeeze(-1) - y_true.squeeze(-1)) ** 2  # [B,H]
    denom = keep_mask.sum().clamp_min(1.0)
    return (err2 * keep_mask).sum() / denom


def fit_or_load_lasso_proxy(npz_root: str, alpha: float, seq_len: int, pred_len: int):
    """
    Fit Lasso proxy on windowed train set (in-sample).
    Proxy predicts y_lb[t:t+H] from x[t-L:t] with a linear model per horizon.
    Saves W:[L,H], b:[H] to npz_root/proxy_lasso_*.npz
    """
    proxy_dir = os.path.join(npz_root, "proxy")
    os.makedirs(proxy_dir, exist_ok=True)
    ckpt = os.path.join(proxy_dir, f"lasso_L{seq_len}_H{pred_len}_a{alpha}.npz")

    if os.path.exists(ckpt):
        pack = np.load(ckpt, allow_pickle=False)
        W = pack["W"].astype(np.float32)  # [L,H]
        b = pack["b"].astype(np.float32)  # [H]
        return W, b, ckpt

    # load train windows from train.npz via Dataset to guarantee same preprocessing
    ds_train = Dataset_Custom_withDecomp(npz_root=npz_root, flag="train", return_dict=True, mmap=True)

    X = ds_train.x[:, :, 0]            # [N,L]
    Y = ds_train.y[:, -pred_len:, 0]   # [N,H]

    W = np.zeros((seq_len, pred_len), dtype=np.float32)
    b = np.zeros((pred_len,), dtype=np.float32)

    # independent Lasso per horizon (simple & stable)
    for h in range(pred_len):
        m = Lasso(alpha=alpha, max_iter=5000)
        m.fit(X, Y[:, h])
        W[:, h] = m.coef_.astype(np.float32)
        b[h] = float(m.intercept_)

    meta = {
        "seq_len": seq_len,
        "pred_len": pred_len,
        "alpha": alpha,
        "note": "in-sample window-level lasso; predict each horizon independently",
    }
    np.savez(ckpt, W=W, b=b, meta=json.dumps(meta))
    return W, b, ckpt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    NPZ_ROOT = "dataset/AEMO_2021_processed_npz/AEMO_NSW1"
    ds_train = Dataset_Custom_withDecomp(npz_root=NPZ_ROOT, flag="train", return_dict=True)
    dl = DataLoader(ds_train, batch_size=16, shuffle=True, num_workers=0, drop_last=True)

    CKPT_DIR = os.path.join(NPZ_ROOT, "checkpoints")
    os.makedirs(CKPT_DIR, exist_ok=True)


    n_comp = ds_train.decomp_gt.shape[-1]  # train only
    cfg = ProposedConfig(
        seq_len=ds_train.seq_len,
        pred_len=ds_train.pred_len,
        d_model=256,
        n_heads=4,
        e_layers=2,
        d_ff=512,
        dropout=0.1,
        activation="gelu",
        factor=1,
        embed="timeF",
        freq=ds_train.freq if ds_train.freq is not None else "30min",
        use_norm=True,
    )




    model = ProposedModel(cfg, n_components=n_comp, flag_BRDL=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # --- uncertainty-only controller (same as step3) ---
    um_cfg = UncertaintyMaskConfig(pred_len=ds_train.pred_len, r_u=0.2, warmup_epochs=1, device="cpu")
    controller = UncertaintyMaskController(num_samples=len(ds_train), cfg=um_cfg)

    # --- lasso anomaly proxy ---
    lasso_alpha = 1e-3
    W_np, b_np, ckpt = fit_or_load_lasso_proxy(
        npz_root=NPZ_ROOT, alpha=lasso_alpha, seq_len=ds_train.seq_len, pred_len=ds_train.pred_len
    )
    print(f"[lasso proxy] ready: {ckpt}")
    W = torch.from_numpy(W_np).to(device)  # [L,H]
    b = torch.from_numpy(b_np).to(device)  # [H]
    r_a = 0.2  # anomaly mask ratio (quantile)

    # === compute global tau_a once ===
    # Use a few batches for a fast but stable estimate; set None for full pass
    tau_a, stats = compute_global_tau_a(
        model=model,
        dl=dl,
        W=W,
        b=b,
        pred_len=ds_train.pred_len,
        r_a=r_a,
        device=device,
        max_batches=200,   # 你可以先用200；之后想更稳就None
    )
    print(f"[global tau_a] r_a={r_a} tau_a={tau_a:.6f} stats={stats}")
    lambda_decomp = 1.0
    EPOCHS = 10

    # 建议把关键超参写进文件名，方便对应
    ckpt_name = f"proposed_BRDL{int(True)}_L{ds_train.seq_len}_H{ds_train.pred_len}_dm{cfg.d_model}_ep{EPOCHS}.pth"
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

    for ep in range(EPOCHS):
        model.train()
        controller.start_epoch(ep)

        for step, batch in enumerate(dl):
            # move tensors (same style as step3)
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            out = model(
                x=batch["x"],
                x_mark=batch["x_mark"],
                y_all=batch["y"],
                y_mark=batch["y_mark"],
                decomp_gt=batch.get("decomp_gt"),
                decomp_mask=batch.get("decomp_mask"),
                return_dict=True,
            )

            pred = out["pred"]  # [B,H,1]
            y_true = batch["y"][:, -ds_train.pred_len:, :]  # [B,H,1]

            # ===== uncertainty keep mask =====
            keep_u = controller.get_batch_keep_mask(batch["sample_idx"], device=device)  # [B,H]

            # ===== anomaly keep mask via lasso lower-bound =====
            # lasso predicts horizon directly from x history
            # x: [B,L,1] -> Xb: [B,L]
            Xb = batch["x"].squeeze(-1)                  # [B,L]
            y_lb = Xb @ W + b.unsqueeze(0)               # [B,H]

            res_model = (pred - y_true).abs().squeeze(-1)         # [B,H]
            res_lb = (y_true.squeeze(-1) - y_lb).abs()            # [B,H]
            dist = res_model - res_lb                              # [B,H]， 大：表示模型与proxy差距大； 反之差距小

            # thr = torch.quantile(dist, r_a, dim=1, keepdim=True)   # per-sample threshold
            # keep_a = (dist > thr).float()                          # [B,H]
            keep_a = (dist > tau_a).float()

            keep = keep_u * keep_a

            # ===== forecast loss (masked by both) =====
            loss_forecast = masked_mse(pred, y_true, keep)

            # ===== decomp loss (unmasked, only uses decomp_mask) =====
            decomp_pred = out["decomp_pred"]
            decomp_gt = batch["decomp_gt"]
            decomp_mask = batch["decomp_mask"].float().unsqueeze(-1)  # [B,L,1]
            diff2 = (decomp_pred - decomp_gt) ** 2
            denom = decomp_mask.sum().clamp_min(1.0)
            loss_decomp = (diff2 * decomp_mask).sum() / denom

            loss = loss_forecast + lambda_decomp * loss_decomp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # update uncertainty residual history (same as step3)
            with torch.no_grad():
                controller.update_history(batch["sample_idx"], res_model.detach())


            if step % 50 == 0:
                dist_flat = dist.detach().reshape(-1)
                print(
                    f"ep={ep} step={step} loss={loss.item():.4f} "
                    f"forecast(masked)={loss_forecast.item():.4f} decomp={loss_decomp.item():.4f} "
                    f"keep_total={keep.mean().item():.3f} keep_u={keep_u.mean().item():.3f} "
                    f"keep_a={keep_a.mean().item():.3f} dist_mean={dist_flat.mean().item():.4f} tau_a={tau_a:.4f}"
                )
                res = res_model  # [B,H]
                keep = keep_a  # [B,H]
                kept_mean = (res * keep).sum() / keep.sum().clamp_min(1)
                dropped_mean = (res * (1 - keep)).sum() / (1 - keep).sum().clamp_min(1)
                print(f"... res_kept={kept_mean:.4f} res_drop={dropped_mean:.4f}")

                q10 = torch.quantile(dist_flat, 0.10).item()
                q50 = torch.quantile(dist_flat, 0.50).item()
                q90 = torch.quantile(dist_flat, 0.90).item()
                print(f"... dist_q10={q10:.4f} dist_q50={q50:.4f} dist_q90={q90:.4f}")
            '''
            | -------------- | ---------------------    |
            | tau_a          | dist 的 r_a 分位阈值       |
            | dist_mean      | 模型相对 proxy 的整体优劣   |
            | dist_q10/50/90 | dist 分布形态             |
            | keep_a         | anomaly mask 保留比例     |
            | keep_u         | uncertainty mask 保留比例 |
            | keep_total     | 两个 mask 共同保留比例      |
            | res_kept       | 被训练的点模型误差          |
            | res_drop       | 被丢弃的点模型误差             |
            '''
        controller.end_epoch()
        print(f"[epoch {ep}] updated uncertainty mask for next epoch.")

        latest_path = os.path.join(CKPT_DIR, "backbone_latest.pth")
        torch.save(
            {"model_state": model.state_dict(), "config": cfg.__dict__, "n_components": n_comp, "flag_BRDL": True},
            latest_path)

    save_obj = {
        "model_state": model.state_dict(),
        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg),
        "n_components": n_comp,
        "flag_BRDL": True,  # 或 flag_BRDL
        "npz_root": NPZ_ROOT,
    }
    torch.save(save_obj, ckpt_path)
    print(f"[ckpt] saved backbone to: {ckpt_path}")

if __name__ == "__main__":
    main()
