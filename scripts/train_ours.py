# scripts/train_ours.py
import os
import json
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.ProposedModel import ProposedModel, ProposedConfig
from data_provider.data_loader import Dataset_Custom_withDecomp
from selective_learning.uncertainty_mask import UncertaintyMaskController, UncertaintyMaskConfig

from sklearn.linear_model import Lasso


# -----------------------
# utils
# -----------------------
def masked_mse(pred, y_true, keep_mask):
    # pred,y_true: [B,H,1]; keep_mask: [B,H]
    err2 = (pred.squeeze(-1) - y_true.squeeze(-1)) ** 2  # [B,H]
    denom = keep_mask.sum().clamp_min(1.0)
    return (err2 * keep_mask).sum() / denom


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
    X = ds_train.x[-1000:, :, 0]            # [N,L]
    Y = ds_train.y[-1000:, -pred_len:, 0]   # [N,H]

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


@torch.no_grad()
def compute_global_tau_a(model, dl, W, b, pred_len: int, r_a: float, device, max_batches: int = None):
    """
    dist = |pred - y| - |y - y_lb|
    tau_a = quantile(dist, r_a) over dataset
    """
    model.eval()
    dist_buf = []

    for bi, batch in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break

        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        out = model(
            x=batch["x"], x_mark=batch["x_mark"],
            y_all=batch["y"], y_mark=batch["y_mark"],
            decomp_gt=batch.get("decomp_gt"), decomp_mask=batch.get("decomp_mask"),
            return_dict=True,
        )
        pred = out["pred"]                                 # [B,H,1]
        y_true = batch["y"][:, -pred_len:, :]              # [B,H,1]

        Xb = batch["x"].squeeze(-1)                        # [B,L]
        y_lb = Xb @ W + b.unsqueeze(0)                     # [B,H]

        res_model = (pred - y_true).abs().squeeze(-1)      # [B,H]
        res_lb = (y_true.squeeze(-1) - y_lb).abs()         # [B,H]
        dist = (res_model - res_lb).reshape(-1)

        dist = dist[torch.isfinite(dist)]
        dist_buf.append(dist.detach().cpu())

    dist_all = torch.cat(dist_buf, dim=0)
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


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


# -----------------------
# args
# -----------------------
def parse_args():
    p = argparse.ArgumentParser("Train ours backbone (Step4 final)")
    p.add_argument("--npz_root", type=str, required=True)
    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--model_name", type=str, required=True)  # runs/<dataset>/<model_name>/

    # switches
    p.add_argument("--sl", type=int, default=1, help="selective learning (uncertainty+anomaly masks)")
    p.add_argument("--dl", type=int, default=1, help="decomposition learning (decomp loss)")
    p.add_argument("--brdl", type=int, default=1)

    # train
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")

    # model cfg
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--activation", type=str, default="gelu")
    p.add_argument("--factor", type=int, default=1)
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--use_norm", type=int, default=1)

    # SL hyper
    p.add_argument("--r_u", type=float, default=0.2)
    p.add_argument("--warmup_epochs", type=int, default=1)
    p.add_argument("--r_a", type=float, default=0.2)
    p.add_argument("--lasso_alpha", type=float, default=1e-3)
    p.add_argument("--tau_a_batches", type=int, default=200, help="for fast tau_a estimate; set -1 for full pass")

    # loss weights
    p.add_argument("--lambda_decomp", type=float, default=1.0)

    # misc
    p.add_argument("--runs_root", type=str, default="runs")
    p.add_argument("--save_every_epoch", type=int, default=1)

    return p.parse_args()


# -----------------------
# main
# -----------------------
def main():
    args = parse_args()
    device = torch.device(args.device if (torch.cuda.is_available() and args.device.startswith("cuda")) else "cpu")

    run_dir = os.path.join(args.runs_root, args.dataset_name, args.model_name)
    os.makedirs(run_dir, exist_ok=True)

    ckpt_path = os.path.join(run_dir, "backbone.pth")
    meta_path = os.path.join(run_dir, "meta.json")
    log_path = os.path.join(run_dir, "train_log.jsonl")

    # dataset
    ds_train = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="train", return_dict=True)
    dl = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, drop_last=True)

    n_comp = int(ds_train.meta.get("n_comp", ds_train.decomp_gt.shape[-1]))
    cfg = ProposedConfig(
        seq_len=ds_train.seq_len,
        pred_len=ds_train.pred_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        activation=args.activation,
        factor=args.factor,
        embed=args.embed,
        freq=ds_train.freq if ds_train.freq is not None else ds_train.meta.get("freq", "h"),
        use_norm=bool(args.use_norm),
    )

    model = ProposedModel(cfg, n_components=n_comp, flag_BRDL=bool(args.brdl)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    use_sl = bool(args.sl)
    use_dl = bool(args.dl)
    lam_decomp = args.lambda_decomp if use_dl else 0.0

    # uncertainty mask controller
    um_cfg = UncertaintyMaskConfig(pred_len=ds_train.pred_len, r_u=args.r_u,
                                   warmup_epochs=args.warmup_epochs, device="cpu")
    controller = UncertaintyMaskController(num_samples=len(ds_train), cfg=um_cfg)

    # lasso proxy + global tau_a
    tau_a = None
    tau_stats = None
    lasso_ckpt = None

    if use_sl:
        W_np, b_np, lasso_ckpt = fit_or_load_lasso_proxy(
            npz_root=args.npz_root, alpha=args.lasso_alpha,
            seq_len=ds_train.seq_len, pred_len=ds_train.pred_len
        )
        print(f"[lasso proxy] ready: {lasso_ckpt}")
        W = torch.from_numpy(W_np).to(device)
        b = torch.from_numpy(b_np).to(device)

        max_batches = None if args.tau_a_batches < 0 else int(args.tau_a_batches)
        tau_a, tau_stats = compute_global_tau_a(
            model=model, dl=dl, W=W, b=b,
            pred_len=ds_train.pred_len, r_a=args.r_a,
            device=device, max_batches=max_batches
        )
        print(f"[global tau_a] r_a={args.r_a} tau_a={tau_a:.6f} stats={tau_stats}")

    # meta
    meta = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "npz_root": args.npz_root,
        "dataset_name": args.dataset_name,
        "model_name": args.model_name,
        "flags": {"BRDL": bool(args.brdl), "SL": use_sl, "DL": use_dl},
        "cfg": cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg),
        "n_components": n_comp,
        "train": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "lambda_decomp": lam_decomp
        },
        "selective_learning": {
            "uncertainty": um_cfg.__dict__,
            "anomaly": {"r_a": args.r_a, "lasso_alpha": args.lasso_alpha,
                        "tau_a": tau_a, "tau_stats": tau_stats, "lasso_ckpt": lasso_ckpt}
        },
        "dataset_meta": ds_train.meta,
    }
    save_json(meta_path, meta)

    # train loop
    for ep in range(args.epochs):
        model.train()
        if use_sl:
            controller.start_epoch(ep)

        for step, batch in enumerate(dl):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            out = model(
                x=batch["x"], x_mark=batch["x_mark"],
                y_all=batch["y"], y_mark=batch["y_mark"],
                decomp_gt=batch.get("decomp_gt"), decomp_mask=batch.get("decomp_mask"),
                return_dict=True,
            )

            pred = out["pred"]                                   # [B,H,1]
            y_true = batch["y"][:, -ds_train.pred_len:, :]       # [B,H,1]
            res_model_abs = (pred - y_true).abs().squeeze(-1)    # [B,H]

            # keep masks
            if use_sl:
                keep_u = controller.get_batch_keep_mask(batch["sample_idx"], device=device)  # [B,H]

                Xb = batch["x"].squeeze(-1)          # [B,L]
                y_lb = Xb @ W + b.unsqueeze(0)       # [B,H]
                res_lb_abs = (y_true.squeeze(-1) - y_lb).abs()
                dist = (res_model_abs - res_lb_abs).abs()
                keep_a = (dist > tau_a).float()
                keep = keep_u * keep_a
            else:
                keep_u = torch.ones((pred.size(0), ds_train.pred_len), device=device)
                keep_a = torch.ones_like(keep_u)
                keep = keep_u

            loss_forecast = masked_mse(pred, y_true, keep)

            # decomp loss
            if use_dl:
                decomp_pred = out["decomp_pred"]
                decomp_gt = batch["decomp_gt"]
                decomp_mask = batch["decomp_mask"].float().unsqueeze(-1)  # [B,L,1]
                diff2 = (decomp_pred - decomp_gt) ** 2
                denom = decomp_mask.sum().clamp_min(1.0)
                loss_decomp = (diff2 * decomp_mask).sum() / denom
            else:
                loss_decomp = torch.tensor(0.0, device=device)

            loss = loss_forecast + lam_decomp * loss_decomp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # update uncertainty history
            if use_sl:
                with torch.no_grad():
                    controller.update_history(batch["sample_idx"], res_model_abs.detach())

            if step % 50 == 0:
                msg = {
                    "ep": ep, "step": step,
                    "loss": float(loss.item()),
                    "forecast(masked)": float(loss_forecast.item()),
                    "decomp": float(loss_decomp.item()),
                    "keep_total": float(keep.mean().item()),
                    "keep_u": float(keep_u.mean().item()),
                    "keep_a": float(keep_a.mean().item()),
                }
                append_jsonl(log_path, msg)
                print(f"ep={ep} step={step} loss={msg['loss']:.4f} "
                      f"forecast(masked)={msg['forecast(masked)']:.4f} decomp={msg['decomp']:.4f} "
                      f"keep_total={msg['keep_total']:.3f} keep_u={msg['keep_u']:.3f} keep_a={msg['keep_a']:.3f}")

        if use_sl:
            controller.end_epoch()
            print(f"[epoch {ep}] updated uncertainty mask for next epoch.")

        if args.save_every_epoch:
            save_obj = {
                "model_state": model.state_dict(),
                "config": cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg),
                "n_components": n_comp,
                "flag_BRDL": bool(args.brdl),
                "npz_root": args.npz_root,
                "meta_path": meta_path,
            }
            torch.save(save_obj, ckpt_path)

    # final save (always)
    save_obj = {
        "model_state": model.state_dict(),
        "config": cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg),
        "n_components": n_comp,
        "flag_BRDL": bool(args.brdl),
        "npz_root": args.npz_root,
        "meta_path": meta_path,
    }
    torch.save(save_obj, ckpt_path)
    print(f"[ckpt] saved backbone -> {ckpt_path}")
    print(f"[meta] saved -> {meta_path}")


if __name__ == "__main__":
    main()
