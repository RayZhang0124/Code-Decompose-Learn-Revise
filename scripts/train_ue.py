# scripts/train_ue.py
import os
import argparse
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom_withDecomp
from models.ProposedModel import ProposedModel, ProposedConfig
from utils.uncertainty_estimator import UEConfig, UncertaintyEstimator1DCNN, normalize_residual


# -----------------------------
# small utils
# -----------------------------
def to_1d_cpu(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().reshape(-1).cpu().numpy()

def window_shape_key(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x: [B,L,1]
    return key: [B,L] (per-window z-normalized shape)
    """
    z = x.squeeze(-1).float()
    mu = z.mean(dim=1, keepdim=True)
    sd = z.std(dim=1, keepdim=True).clamp_min(eps)
    return (z - mu) / sd


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.sqrt((a * a).mean()) * np.sqrt((b * b).mean()))
    if denom < 1e-12:
        return float("nan")
    return float((a * b).mean() / denom)

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3:
        return float("nan")
    ra = a.argsort().argsort().astype(np.float32)
    rb = b.argsort().argsort().astype(np.float32)
    return pearson(ra, rb)

def hit_rate_topq(u: np.ndarray, r: np.ndarray, q: float = 0.2) -> float:
    m = np.isfinite(u) & np.isfinite(r)
    u, r = u[m], r[m]
    if u.size < 10:
        return float("nan")
    k = int(np.ceil(q * u.size))
    iu = np.argpartition(u, -k)[-k:]
    ir = np.argpartition(r, -k)[-k:]
    set_r = set(ir.tolist())
    return float(sum((i in set_r) for i in iu.tolist()) / max(1, k))

def mse_per_sample(y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    # y_hat,y_true: [B,H,1] -> [B]
    return ((y_hat - y_true) ** 2).mean(dim=(1, 2))

def quantile_group_gain(u: np.ndarray, gain: np.ndarray, bins=(0,0.2,0.4,0.6,0.8,1.0)) -> str:
    m = np.isfinite(u) & np.isfinite(gain)
    u, gain = u[m], gain[m]
    if u.size < 10:
        return "too_few_samples"
    qs = np.quantile(u, bins)
    out = []
    for i in range(len(bins)-1):
        lo, hi = qs[i], qs[i+1]
        sel = (u >= lo) & (u <= hi) if i == len(bins)-2 else (u >= lo) & (u < hi)
        if sel.sum() == 0:
            out.append(f"[{bins[i]:.1f},{bins[i+1]:.1f}): n=0")
        else:
            out.append(f"[{bins[i]:.1f},{bins[i+1]:.1f}): n={sel.sum()} mean_gain={gain[sel].mean():.6f}")
    return " | ".join(out)


# -----------------------------
# backbone helpers
# -----------------------------
@torch.no_grad()
def backbone_predict(backbone, batch, pred_len: int):
    out = backbone(
        x=batch["x"],
        x_mark=batch["x_mark"],
        y_all=batch["y"],
        y_mark=batch["y_mark"],
        decomp_gt=batch.get("decomp_gt", None),
        decomp_mask=batch.get("decomp_mask", None),
        return_dict=True,
    )
    y_hat = out["pred"]                          # [B,H,1]
    y_true = batch["y"][:, -pred_len:, :]        # [B,H,1]
    return y_hat, y_true


# -----------------------------
# PIR: residual bank + KNN delta
# -----------------------------
@torch.no_grad()
def build_residual_bank(backbone, ds_train, batch_size=256, device="cuda", num_workers=0):
    dl = DataLoader(ds_train, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    keys, ress = [], []
    for batch in dl:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds_train.pred_len)
        res = (y_true - y_hat).squeeze(-1)      # signed residual [B,H]

        key = window_shape_key(batch["x"])
        # key = batch["x"].squeeze(-1)            # raw x as key [B,L]
        keys.append(key.detach().float().cpu())
        ress.append(res.detach().float().cpu())

    bank_keys = torch.cat(keys, dim=0)          # [N,L]
    bank_res  = torch.cat(ress, dim=0)          # [N,H]
    return bank_keys, bank_res


@torch.no_grad()
def knn_delta(q_x: torch.Tensor, bank_keys: torch.Tensor, bank_res: torch.Tensor, k: int = 8):
    """
    q_x: [B,L,1]
    bank_keys: [N,L]  (on device)
    bank_res:  [N,H]  (on device)
    return delta: [B,H,1]
    """
    q = window_shape_key(q_x)
    # q = q_x.squeeze(-1).float()                 # [B,L]
    bk = bank_keys.float()                      # [N,L]

    # squared euclidean distance (may have tiny negatives due to fp error)
    q2  = (q * q).sum(dim=1, keepdim=True)      # [B,1]
    bk2 = (bk * bk).sum(dim=1).unsqueeze(0)     # [1,N]
    dist = q2 + bk2 - 2.0 * (q @ bk.t())        # [B,N]

    vals, idx = torch.topk(dist, k=k, dim=1, largest=False)  # [B,k]

    # --- stabilize ---
    vals = vals.clamp_min(1e-4)                 # critical
    # softmax weights (more stable than inverse-dist)
    w = torch.softmax(-vals / (vals.mean(dim=1, keepdim=True) + 1e-6), dim=1)  # [B,k]

    neigh_res = bank_res[idx]                   # [B,k,H]
    delta = (w.unsqueeze(-1) * neigh_res).sum(dim=1)  # [B,H]

    # 在 knn_delta 返回前，把 vals 也 return 出来(临时)
    print("[knn] vals min/median/max",
          vals.min().item(), vals.median().item(), vals.max().item())
    print("[knn] w max", w.max().item(), " w min", w.min().item())

    return delta.unsqueeze(-1)                  # [B,H,1]


# -----------------------------
# args
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser("Train Uncertainty Estimator (UE) post-hoc")
    p.add_argument("--npz_root", type=str, default="dataset/AEMO_2021_processed_npz/AEMO_NSW1")
    p.add_argument("--backbone_ckpt", type=str, default="dataset/AEMO_2021_processed_npz/AEMO_NSW1/checkpoints/backbone_latest.pth")
    p.add_argument("--brdl", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save_dir", type=str, default="checkpoints_ue")

    p.add_argument("--res_norm", type=str, default="global_mean",
                   choices=["per_sample_mean", "global_mean", "none"])

    p.add_argument("--ue_x_hidden", type=int, default=64)
    p.add_argument("--ue_y_hidden", type=int, default=64)
    p.add_argument("--ue_head_hidden", type=int, default=128)
    p.add_argument("--ue_dropout", type=float, default=0.1)

    # PIR eval knobs
    p.add_argument("--pir_k", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.0)
    return p.parse_args()


# -----------------------------
# main
# -----------------------------
def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    ds_train = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="train", return_dict=True)
    ds_val   = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="val", return_dict=True)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)

    for idx, (batch_train, batch_val) in enumerate(zip(dl_train, dl_val)):
        # 取同一个 batch
        if idx <= 10:
            print("x train mean/std", batch_train["x"].mean().item(), batch_train["x"].std().item())
            # 在 val loop 也打印
            print("x val mean/std", batch_val["x"].mean().item(), batch_val["x"].std().item())
        else:
            break


    # ---- load backbone ----
    ckpt = torch.load(args.backbone_ckpt, map_location=device)
    cfg_load = ckpt["config"]
    cfg = ProposedConfig(
        seq_len=cfg_load["seq_len"],
        pred_len=cfg_load["pred_len"],
        d_model=cfg_load["d_model"],
        n_heads=cfg_load["n_heads"],
        e_layers=cfg_load["e_layers"],
        d_ff=cfg_load["d_ff"],
        dropout=cfg_load["dropout"],
        activation=cfg_load["activation"],
        factor=cfg_load["factor"],
        embed=cfg_load["embed"],
        freq=cfg_load["freq"],
        use_norm=cfg_load["use_norm"],
    )
    backbone = ProposedModel(cfg, n_components=int(ds_train.meta.get("n_comp", 1)), flag_BRDL=bool(args.brdl)).to(device)
    backbone.load_state_dict(ckpt["model_state"], strict=True)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    # ---- UE ----
    ue_cfg = UEConfig(
        x_hidden=args.ue_x_hidden,
        y_hidden=args.ue_y_hidden,
        head_hidden=args.ue_head_hidden,
        dropout=args.ue_dropout,
    )
    ue = UncertaintyEstimator1DCNN(ue_cfg).to(device)
    opt = torch.optim.AdamW(ue.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    save_path = os.path.join(args.save_dir, "ue_best.pt")

    # =========================
    # train UE
    # =========================
    for ep in range(args.epochs):
        ue.train()
        tr_loss, tr_n = 0.0, 0

        for step, batch in enumerate(dl_train):
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)

            with torch.no_grad():
                y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds_train.pred_len)
                res_abs = (y_true - y_hat).abs()
                target = normalize_residual(res_abs, mode=args.res_norm)

            u_hat = ue(batch["x"], y_hat)
            loss = loss_fn(u_hat, target)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = batch["x"].size(0)
            tr_loss += loss.item() * bs
            tr_n += bs

            if step % 50 == 0:
                print(f"ep={ep} step={step} ue_loss={loss.item():.4f} u_mean={u_hat.mean().item():.4f} t_mean={target.mean().item():.4f}")

        tr_loss /= max(1, tr_n)

        # ---- val corr check ----
        ue.eval()
        val_loss, val_n = 0.0, 0
        all_u, all_r_abs, all_r_norm = [], [], []

        with torch.no_grad():
            for batch in dl_val:
                for k, v in batch.items():
                    if torch.is_tensor(v):
                        batch[k] = v.to(device)

                y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds_val.pred_len)
                res_abs = (y_true - y_hat).abs()
                res_norm = normalize_residual(res_abs, mode=args.res_norm)

                u_hat = ue(batch["x"], y_hat)
                loss = loss_fn(u_hat, res_norm)

                bs = batch["x"].size(0)
                val_loss += loss.item() * bs
                val_n += bs

                all_u.append(to_1d_cpu(u_hat))
                all_r_abs.append(to_1d_cpu(res_abs))
                all_r_norm.append(to_1d_cpu(res_norm))

        val_loss /= max(1, val_n)
        u_vec = np.concatenate(all_u, 0)
        r_abs = np.concatenate(all_r_abs, 0)
        r_norm = np.concatenate(all_r_norm, 0)

        msg = (
            f"[epoch {ep}] train_ue={tr_loss:.6f} val_ue={val_loss:.6f} | "
            f"corr(u,res_abs): pear={pearson(u_vec,r_abs):.3f} sp={spearman(u_vec,r_abs):.3f} hit@20={hit_rate_topq(u_vec,r_abs,0.2):.3f} | "
            f"corr(u,res_norm): pear={pearson(u_vec,r_norm):.3f} sp={spearman(u_vec,r_norm):.3f} hit@20={hit_rate_topq(u_vec,r_norm,0.2):.3f}"
        )
        print(msg)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "ue_state_dict": ue.state_dict(),
                    "ue_cfg": asdict(ue_cfg),
                    "res_norm": args.res_norm,
                    "backbone_ckpt": args.backbone_ckpt,
                    "npz_root": args.npz_root,
                },
                save_path,
            )
            print(f"  saved best UE -> {save_path} (val={best_val:.6f})")

    # =========================
    # PIR gain eval (VAL)
    # =========================
    print("\n[eval] building residual bank from TRAIN ...")
    bank_keys_cpu, bank_res_cpu = build_residual_bank(backbone, ds_train, batch_size=256, device=device, num_workers=args.num_workers)
    bank_keys = bank_keys_cpu.to(device)
    bank_res  = bank_res_cpu.to(device)
    print("[bank] res absmean", bank_res.abs().mean().item(),
          " absmax", bank_res.abs().max().item(),
          " mean", bank_res.mean().item(),
          " std", bank_res.std().item())

    print(f"[eval] bank built: keys={tuple(bank_keys.shape)} res={tuple(bank_res.shape)}")

    ue.eval()
    backbone.eval()

    all_u_scalar, all_gain, all_e0, all_e1 = [], [], [], []
    import matplotlib.pyplot as plt
    idx = 0
    with torch.no_grad():
        for batch in dl_val:
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(device)


            y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds_val.pred_len)
            u_hat = ue(batch["x"], y_hat)              # [B,H,1]
            # lam = u_hat                                 # simplest
            # tau = 1.0
            # lam = torch.relu(u_hat - tau)  # 只对 u>1 的部分修正

            lam = torch.ones_like(u_hat)
            # lam = (u_hat < u_hat.flatten().quantile(0.9)).float()
            delta = knn_delta(batch["x"], bank_keys, bank_res, k=args.pir_k)
            y_rev = y_hat + args.gamma * lam * delta

            e0 = mse_per_sample(y_hat, y_true)
            e1 = mse_per_sample(y_rev, y_true)
            gain = e0 - e1
            u_scalar = u_hat.mean(dim=(1,2))            # [B]
            all_u_scalar.append(u_scalar.cpu().numpy())
            all_gain.append(gain.cpu().numpy())
            all_e0.append(e0.cpu().numpy())
            all_e1.append(e1.cpu().numpy())



            if idx == 0:
                res = (y_true - y_hat)  # signed
                r = to_1d_cpu(res)
                d = to_1d_cpu(delta)
                print("[pir] corr(delta, res): pear=", pearson(r, d), " sp=", spearman(r, d))
                print("[pir] stats | res: mean/std/absmean=", r.mean(), r.std(), np.mean(np.abs(r)))
                print("[pir] stats | del: mean/std/absmean=", d.mean(), d.std(), np.mean(np.abs(d)))
                idx = 1

            # ---- add near PIR eval loop ----
            def _corr_pearson_torch(a: torch.Tensor, b: torch.Tensor, eps=1e-12) -> float:
                # a,b: [M] on same device
                a = a.float()
                b = b.float()
                a = a - a.mean()
                b = b - b.mean()
                denom = (a.pow(2).mean().sqrt() * b.pow(2).mean().sqrt()).clamp_min(eps)
                return float((a * b).mean() / denom)

            def _bucket_stats_by_u(u_scalar: torch.Tensor, x: torch.Tensor, y: torch.Tensor, gain: torch.Tensor):
                """
                u_scalar: [B]  (per-sample)
                x,y: [B,H]     (per-sample sequences, e.g. delta/res)
                gain: [B]      (per-sample)
                Print 5 buckets by u quantile.
                """
                # quantile cutpoints on current batch (good enough for debugging)
                qs = torch.quantile(u_scalar.float(),
                                    torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], device=u_scalar.device))
                out = []
                for i in range(5):
                    lo, hi = qs[i], qs[i + 1]
                    if i == 4:
                        sel = (u_scalar >= lo) & (u_scalar <= hi)
                    else:
                        sel = (u_scalar >= lo) & (u_scalar < hi)
                    n = int(sel.sum().item())
                    if n < 2:
                        out.append(f"q{i}:n={n}")
                        continue
                    # flatten within selected samples
                    xx = x[sel].reshape(-1)
                    yy = y[sel].reshape(-1)
                    corr = _corr_pearson_torch(xx, yy)
                    g = float(gain[sel].mean().item())
                    out.append(f"q{i}:n={n} corr(d,res)={corr:.3f} gain={g:.3f}")
                return " | ".join(out)

            # inside eval loop after delta,y_rev,e0,e1,gain computed:
            res = (y_true - y_hat).squeeze(-1)  # [B,H] signed
            del_ = delta.squeeze(-1)  # [B,H] signed
            u_ = u_hat.squeeze(-1)  # [B,H]
            lam_ = lam.squeeze(-1)  # [B,H]
            corr_delta_res_batch = _corr_pearson_torch(del_.reshape(-1), res.reshape(-1))

            # (1) over-correction ratio
            ratio = (lam_.abs() * del_.abs()) / (res.abs() + 1e-6)  # [B,H]
            ratio_mean = float(ratio.mean().item())
            ratio_p90 = float(torch.quantile(ratio.reshape(-1), 0.9).item())

            # (2) sign agreement
            sign_agree = (torch.sign(del_) == torch.sign(res)).float()
            sign_agree_rate = float(sign_agree.mean().item())

            # (4) corr(lam*delta, res)
            corr_fix_res = _corr_pearson_torch((lam_ * del_).reshape(-1), res.reshape(-1))

            # (3) bucketed stats by u_scalar
            u_scalar = u_.mean(dim=1)  # [B]
            bucket_msg = _bucket_stats_by_u(u_scalar, del_, res, gain)

            if step % 1 == 0:
                print(f"[pir-debug] step={step} corr(delta,res)={corr_delta_res_batch:.3f} "
                      f"corr(lam*delta,res)={corr_fix_res:.3f} "
                      f"sign_agree={sign_agree_rate:.3f} "
                      f"|lam*delta|/|res| mean={ratio_mean:.3f} p90={ratio_p90:.3f}")
                print(f"[pir-debug] buckets: {bucket_msg}")

            # plt.figure()
            # plt.plot(y_true[0].cpu(), 'b', label='GT')
            # plt.plot(y_hat[0].cpu(), 'r', label='raw pred')
            # plt.plot(y_rev[0].cpu(), 'y', label='revised')
            # plt.legend()
            # plt.show()

    u_s = np.concatenate(all_u_scalar, 0)
    g   = np.concatenate(all_gain, 0)
    e0  = np.concatenate(all_e0, 0)
    e1  = np.concatenate(all_e1, 0)

    print(f"[eval] corr(u_scalar, gain): pear={pearson(u_s,g):.3f} spearman={spearman(u_s,g):.3f}")
    print(f"[eval] mean e0={e0.mean():.6f} mean e1={e1.mean():.6f} mean gain={g.mean():.6f}")
    print("[eval] gain by u quantiles:", quantile_group_gain(u_s, g))


if __name__ == "__main__":
    main()
