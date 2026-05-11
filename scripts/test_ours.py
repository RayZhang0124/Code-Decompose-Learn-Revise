# scripts/test_ours.py
import os
import argparse
from typing import Tuple, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom_withDecomp
from models.ProposedModel import ProposedModel, ProposedConfig


# -----------------------
# helpers
# -----------------------
def pearson_corr_np(a: np.ndarray, b: np.ndarray) -> float:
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

def spearman_corr_np(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3:
        return float("nan")
    ra = a.argsort().argsort().astype(np.float32)
    rb = b.argsort().argsort().astype(np.float32)
    return pearson_corr_np(ra, rb)

def normalize_key(x: torch.Tensor, mode: str = "per_window_z") -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "center":
        return x - x.mean(dim=1, keepdim=True)
    if mode == "per_window_z":
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp_min(1e-6)
        return (x - mu) / sd
    raise ValueError(mode)

def _to_1d_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().reshape(-1).cpu().numpy()

def save_outputs(save_dir: str, split: str,
                 pred_base: np.ndarray, pred_pir: np.ndarray, gt: np.ndarray):
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{split}_outputs.npz")
    np.savez_compressed(out_path, pred_base=pred_base, pred_pir=pred_pir, gt=gt)
    print(f"[save] {split}: {out_path}  (pred_base={pred_base.shape} pred_pir={pred_pir.shape} gt={gt.shape})")


# -----------------------
# backbone
# -----------------------
def load_backbone_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt["config"]
    cfg = ProposedConfig(**cfg_dict) if isinstance(cfg_dict, dict) else ProposedConfig(cfg_dict)

    n_components = int(ckpt.get("n_components", 1))
    flag_brdl = bool(ckpt.get("flag_BRDL", True))
    model = ProposedModel(cfg, n_components=n_components, flag_BRDL=flag_brdl).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    meta = {"seq_len": cfg.seq_len, "pred_len": cfg.pred_len,
            "n_components": n_components, "flag_BRDL": flag_brdl}
    return model, meta

@torch.no_grad()
def backbone_predict(backbone: torch.nn.Module, batch: dict, pred_len: int):
    out = backbone(
        x=batch["x"], x_mark=batch["x_mark"], y_all=batch["y"], y_mark=batch["y_mark"],
        decomp_gt=batch.get("decomp_gt", None), decomp_mask=batch.get("decomp_mask", None),
        return_dict=True,
    )
    y_hat = out["pred"]                      # [B,H,1]
    y_true = batch["y"][:, -pred_len:, :]    # [B,H,1]
    return y_hat, y_true


# -----------------------
# bank + knn
# -----------------------
@torch.no_grad()
def build_residual_bank(backbone, ds_train, batch_size, device, num_workers=0,
                        use_x_repr="raw", key_norm="per_window_z"):
    dl = DataLoader(ds_train, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, drop_last=False)

    all_keys, all_res = [], []
    for batch in dl:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds_train.pred_len)
        res = (y_true - y_hat).squeeze(-1)        # [B,H] signed

        x = batch["x"]                            # [B,L,1]
        if use_x_repr == "raw":
            key = normalize_key(x.squeeze(-1).float(), mode=key_norm)  # [B,L]
        elif use_x_repr == "meanstd":
            mu = x.mean(dim=1).squeeze(-1)
            sd = x.std(dim=1).squeeze(-1)
            key = torch.stack([mu, sd], dim=1).float()
        else:
            raise ValueError(use_x_repr)

        all_keys.append(key.detach().cpu())
        all_res.append(res.detach().cpu())

    bank_keys = torch.cat(all_keys, dim=0)
    bank_res = torch.cat(all_res, dim=0)

    print(f"[bank] keys={tuple(bank_keys.shape)} res={tuple(bank_res.shape)} "
          f"|res|absmean={bank_res.abs().mean().item():.6f}")
    return bank_keys, bank_res


@torch.no_grad()
def knn_delta_from_bank(
    x_batch: torch.Tensor,
    bank_keys: torch.Tensor,
    bank_res: torch.Tensor,
    k: int,
    device: torch.device,
    use_x_repr: str = "raw",
    key_norm: str = "per_window_z",
    # alpha shrink
    tau: Optional[float] = None,
    alpha_mode: str = "linear",
    alpha_exp_scale: float = 1.0,
    eps: float = 1e-6,
    print_debug: bool = False,
    return_top1: bool = False,
):
    bk = bank_keys.to(device)
    br = bank_res.to(device)

    if use_x_repr == "raw":
        q = normalize_key(x_batch.squeeze(-1).float(), mode=key_norm)  # [B,L]
    elif use_x_repr == "meanstd":
        mu = x_batch.mean(dim=1).squeeze(-1)
        sd = x_batch.std(dim=1).squeeze(-1)
        q = torch.stack([mu, sd], dim=1).float()
    else:
        raise ValueError(use_x_repr)

    q2 = (q * q).sum(dim=1, keepdim=True)        # [B,1]
    bk2 = (bk * bk).sum(dim=1).unsqueeze(0)      # [1,N]
    dist = q2 + bk2 - 2.0 * (q @ bk.t())         # [B,N]

    vals, idx = torch.topk(dist, k=k, dim=1, largest=False)  # [B,k]
    w_base = 1.0 / (vals + eps)

    if tau is None:
        w = w_base
        all_cut = torch.zeros((w.size(0),), device=device, dtype=torch.bool)
    else:
        cut_mask = (vals <= tau)                                 # [B,k]
        if alpha_mode == "linear":
            alpha = (1.0 - vals / (tau + eps)).clamp_min(0.0)
        elif alpha_mode == "exp":
            alpha = torch.exp(-vals / (alpha_exp_scale + eps))
        else:
            raise ValueError(alpha_mode)

        alpha = alpha * cut_mask.float()
        w = w_base * alpha

        row_sum = w.sum(dim=1)                                   # [B]
        all_cut = (row_sum <= 0.0)

        # normalize (safe)
        w = w / (row_sum.unsqueeze(1) + eps)
        # if all_cut -> make weights all zero => delta becomes 0 => y_rev==y_hat
        if all_cut.any():
            w[all_cut] = 0.0

    # final normalize (still safe if row all zero)
    w = w / (w.sum(dim=1, keepdim=True) + eps)

    neigh_res = br[idx]                               # [B,k,H]
    delta = (w.unsqueeze(-1) * neigh_res).sum(dim=1)  # [B,H]
    delta = delta.unsqueeze(-1)                       # [B,H,1]

    if print_debug:
        print(f"[knn] vals(min/med/max)={vals.min().item():.3f}/{vals.median().item():.3f}/{vals.max().item():.3f} "
              f"w(max/min)={w.max().item():.3f}/{w.min().item():.3f}")
        if tau is not None:
            print(f"[alpha] tau={tau:.3f} all_cut_ratio={all_cut.float().mean().item():.3f}")

    if return_top1:
        return delta, vals[:, 0], all_cut
    return delta


# -----------------------
# run split
# -----------------------
@torch.no_grad()
def run_split(split, backbone, ds, bank_keys, bank_res,
              k, gamma, pir, use_x_repr, key_norm,
              tau, alpha_mode, alpha_exp_scale,
              batch_size, device, num_workers, inverse):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, drop_last=False)

    pred_base_list, pred_pir_list, gt_list = [], [], []
    all_delta, all_res = [], []
    e0_list, e1_list = [], []

    for step, batch in enumerate(dl):
        for kk, vv in batch.items():
            if torch.is_tensor(vv):
                batch[kk] = vv.to(device)

        y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds.pred_len)
        res = (y_true - y_hat)

        if pir:
            delta, top1, all_cut = knn_delta_from_bank(
                x_batch=batch["x"],
                bank_keys=bank_keys,
                bank_res=bank_res,
                k=k,
                device=device,
                use_x_repr=use_x_repr,
                key_norm=key_norm,
                tau=tau,
                alpha_mode=alpha_mode,
                alpha_exp_scale=alpha_exp_scale,
                print_debug=(step == 0),
                return_top1=True,
            )
            y_rev = y_hat + gamma * delta
        else:
            delta = torch.zeros_like(y_hat)
            y_rev = y_hat

        pred_base_list.append(y_hat.detach().cpu().numpy().astype(np.float32))
        pred_pir_list.append(y_rev.detach().cpu().numpy().astype(np.float32))
        gt_list.append(y_true.detach().cpu().numpy().astype(np.float32))

        all_delta.append(_to_1d_np(delta))
        all_res.append(_to_1d_np(res))

        e0 = ((y_hat - y_true) ** 2).mean(dim=(1, 2))
        e1 = ((y_rev - y_true) ** 2).mean(dim=(1, 2))
        e0_list.append(e0.detach().cpu().numpy())
        e1_list.append(e1.detach().cpu().numpy())

        if step == 0 and pir:
            # 轻量 sanity：query vs bank 均值方差、|delta|/|res|
            q = batch["x"].squeeze(-1)
            print("[debug-key] query mean/std:", float(q.mean()), float(q.std()))
            print("[debug-key] bank  mean/std:", float(bank_keys.mean()), float(bank_keys.std()))
            ratio = (delta.abs() / res.abs().clamp_min(1e-6)).detach().cpu().numpy().reshape(-1)
            print(f"[pir-debug] |delta|/|res| mean={ratio.mean():.3f} p90={np.quantile(ratio, 0.9):.3f}")

    pred_base = np.concatenate(pred_base_list, axis=0)
    pred_pir = np.concatenate(pred_pir_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)

    delta_vec = np.concatenate(all_delta, axis=0)
    res_vec = np.concatenate(all_res, axis=0)

    pear = pearson_corr_np(delta_vec, res_vec)
    spear = spearman_corr_np(delta_vec, res_vec)

    e0 = np.concatenate(e0_list, axis=0)
    e1 = np.concatenate(e1_list, axis=0)
    gain = e0 - e1

    print(f"[{split}] corr(delta,res): pear={pear:.3f} sp={spear:.3f}")
    print(f"[{split}] mean e0={e0.mean():.6f} mean e1={e1.mean():.6f} mean gain={gain.mean():.6f}")

    # --- NEW: inverse to original scale ---
    if getattr(ds, "inverse_transform", None) is not None and inverse:
        pred_base = ds.inverse_transform(pred_base)
        pred_pir = ds.inverse_transform(pred_pir)
        gt = ds.inverse_transform(gt)

    return pred_base, pred_pir, gt


# -----------------------
# args & main
# -----------------------
def parse_args():
    p = argparse.ArgumentParser("Test ours (bank+PIR) and save outputs")
    p.add_argument("--npz_root", type=str, required=True)
    p.add_argument("--backbone_ckpt", type=str, required=True)

    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--runs_root", type=str, default="runs")

    p.add_argument("--pir", type=int, default=1, help="1: apply revision, 0: no PIR (pred_pir=pred_base)")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.0)

    p.add_argument("--use_x_repr", type=str, default="raw", choices=["raw", "meanstd"])
    p.add_argument("--key_norm", type=str, default="per_window_z", choices=["per_window_z", "center", "none"])

    # alpha shrink
    p.add_argument("--tau", type=float, default=None, help="distance cutoff; None disables alpha shrink")
    p.add_argument("--alpha_mode", type=str, default="linear", choices=["linear", "exp"])
    p.add_argument("--alpha_exp_scale", type=float, default=1.0)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--bank_batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no_test", action="store_true")
    p.add_argument("--inverse", type=int, default=1, choices=[0, 1])

    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    save_dir = os.path.join(args.runs_root, args.dataset_name, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"[run] save_dir = {save_dir}")

    ds_train = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="train", return_dict=True)
    ds_val = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="val", return_dict=True)
    ds_test = None if args.no_test else Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="test", return_dict=True)

    backbone, meta = load_backbone_from_ckpt(args.backbone_ckpt, device=device)
    print(f"[backbone] seq_len={meta['seq_len']} pred_len={meta['pred_len']} "
          f"n_comp={meta['n_components']} BRDL={meta['flag_BRDL']}")

    # build bank only if PIR enabled (otherwise skip)
    if args.pir:
        print("[bank] building residual bank from TRAIN ...")
        bank_keys, bank_res = build_residual_bank(
            backbone=backbone,
            ds_train=ds_train,
            batch_size=args.bank_batch_size,
            device=device,
            num_workers=args.num_workers,
            use_x_repr=args.use_x_repr,
            key_norm=args.key_norm,
        )
    else:
        bank_keys, bank_res = None, None

    # val
    pred_base, pred_pir, gt = run_split(
        split="val",
        backbone=backbone,
        ds=ds_val,
        bank_keys=bank_keys,
        bank_res=bank_res,
        k=args.k,
        gamma=args.gamma,
        pir=bool(args.pir),
        use_x_repr=args.use_x_repr,
        key_norm=args.key_norm,
        tau=args.tau,
        alpha_mode=args.alpha_mode,
        alpha_exp_scale=args.alpha_exp_scale,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
        inverse=args.inverse
    )
    save_outputs(save_dir, "val", pred_base, pred_pir, gt)

    # test
    if ds_test is not None:
        pred_base_t, pred_pir_t, gt_t = run_split(
            split="test",
            backbone=backbone,
            ds=ds_test,
            bank_keys=bank_keys,
            bank_res=bank_res,
            k=args.k,
            gamma=args.gamma,
            pir=bool(args.pir),
            use_x_repr=args.use_x_repr,
            key_norm=args.key_norm,
            tau=args.tau,
            alpha_mode=args.alpha_mode,
            alpha_exp_scale=args.alpha_exp_scale,
            batch_size=args.batch_size,
            device=device,
            num_workers=args.num_workers,
            inverse=args.inverse
        )
        save_outputs(save_dir, "test", pred_base_t, pred_pir_t, gt_t)

    print("[done] test_ours completed.")


if __name__ == "__main__":
    main()
