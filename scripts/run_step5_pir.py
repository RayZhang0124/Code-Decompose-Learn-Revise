# scripts/run_step5_pir.py
import os
import argparse
from typing import Tuple, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom_withDecomp
from models.ProposedModel import ProposedModel, ProposedConfig


# -----------------------
# stats helpers
# -----------------------
def _to_1d_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().reshape(-1).cpu().numpy()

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

def mse_per_sample(y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    # [B,H,1] -> [B]
    return ((y_hat - y_true) ** 2).mean(dim=(1, 2))

def normalize_key(x: torch.Tensor, mode: str = "per_window_z") -> torch.Tensor:
    """
    x: [B,L] float
    return: [B,L]
    """
    if mode == "none":
        return x
    if mode == "center":  # 去均值
        return x - x.mean(dim=1, keepdim=True)
    if mode == "per_window_z":  # 去均值/除标准差
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp_min(1e-6)
        return (x - mu) / sd
    raise ValueError(mode)

# -----------------------
# KNN PIR components
# -----------------------
@torch.no_grad()
def build_residual_bank(
    backbone: torch.nn.Module,
    ds_train: Dataset_Custom_withDecomp,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    use_x_repr: str = "raw",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build bank on TRAIN split:
      bank_keys: [N_train, D]  (raw x flattened => D = seq_len)
      bank_res:  [N_train, H]  (signed residual: y_true - y_hat)
    """
    dl = DataLoader(ds_train, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, drop_last=False)

    all_keys: List[torch.Tensor] = []
    all_res: List[torch.Tensor] = []

    for batch in dl:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        out = backbone(
            x=batch["x"], x_mark=batch["x_mark"], y_all=batch["y"], y_mark=batch["y_mark"],
            decomp_gt=batch.get("decomp_gt", None), decomp_mask=batch.get("decomp_mask", None),
            return_dict=True,
        )
        y_hat = out["pred"]  # [B,H,1]
        y_true = batch["y"][:, -ds_train.pred_len:, :]  # [B,H,1]
        res = (y_true - y_hat).squeeze(-1)  # [B,H], signed

        x = batch["x"]  # [B,L,1]


        if use_x_repr == "raw":
            # key = x.squeeze(-1)  # [B,L]
            key = x.squeeze(-1).float()
            key = normalize_key(key, mode='per_window_z')  # key_norm 从参数传入

        elif use_x_repr == "meanstd":
            mu = x.mean(dim=1).squeeze(-1)
            sd = x.std(dim=1).squeeze(-1)
            key = torch.stack([mu, sd], dim=1)  # [B,2]
        else:
            raise ValueError(f"Unknown use_x_repr={use_x_repr}")

        all_keys.append(key.detach().float().cpu())
        all_res.append(res.detach().float().cpu())

    bank_keys = torch.cat(all_keys, dim=0)  # [N,D]
    bank_res = torch.cat(all_res, dim=0)    # [N,H]

    # light diagnostics
    absmean = bank_res.abs().mean().item()
    absmax = bank_res.abs().max().item()
    mean = bank_res.mean().item()
    std = bank_res.std().item()
    print(f"[bank] res absmean {absmean:.6f}  absmax {absmax:.6f}  mean {mean:.6f}  std {std:.6f}")

    return bank_keys, bank_res


@torch.no_grad()
def knn_delta_from_bank(
    x_batch: torch.Tensor,
    bank_keys: torch.Tensor,
    bank_res: torch.Tensor,
    k: int,
    device: torch.device,
    use_x_repr: str = "raw",
    print_debug: bool = False,
    return_dist: bool = False,
    # ---- new: distance-driven alpha shrink ----
    tau: float = None,                 # hard threshold on distance; if None -> no hard cutoff
    alpha_mode: str = "linear",        # "linear" or "exp"
    alpha_exp_scale: float = 1.0,      # used when alpha_mode="exp"
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Query KNN on bank_keys to get delta (weighted avg signed residual) for each sample.

    Returns:
      delta: [B,H,1]
      (optional) top1: [B]
    """
    bk = bank_keys.to(device)
    br = bank_res.to(device)

    if use_x_repr == "raw":
        q = x_batch.squeeze(-1).float()  # [B,L]
        q = normalize_key(q, mode='per_window_z')
    elif use_x_repr == "meanstd":
        mu = x_batch.mean(dim=1).squeeze(-1)
        sd = x_batch.std(dim=1).squeeze(-1)
        q = torch.stack([mu, sd], dim=1).float()  # [B,2]
    else:
        raise ValueError(f"Unknown use_x_repr={use_x_repr}")

    # squared euclidean: q^2 + bk^2 - 2 q bk^T
    q2  = (q * q).sum(dim=1, keepdim=True)           # [B,1]
    bk2 = (bk * bk).sum(dim=1).unsqueeze(0)          # [1,N]
    dist = q2 + bk2 - 2.0 * (q @ bk.t())             # [B,N]

    vals, idx = torch.topk(dist, k=k, dim=1, largest=False)  # vals: [B,k]
    # base weight (as before)
    w_base = 1.0 / (vals + eps)                      # [B,k]

    # ---------------- alpha shrink (per neighbor) ----------------
    if tau is None:
        # no cutoff, no shrink
        w = w_base
        alpha = None
        cut_mask = None
    else:
        # hard cutoff mask: True means keep
        cut_mask = (vals <= tau)                     # [B,k]

        if alpha_mode == "linear":
            # alpha = max(0, 1 - dist/tau)
            alpha = (1.0 - vals / (tau + eps)).clamp_min(0.0)  # [B,k]
        elif alpha_mode == "exp":
            # alpha = exp(-dist/scale), then hard cutoff
            alpha = torch.exp(-vals / (alpha_exp_scale + eps))  # [B,k]
        else:
            raise ValueError(f"Unknown alpha_mode={alpha_mode}")

        # apply hard cutoff
        alpha = alpha * cut_mask.float()             # [B,k]

        # combine into weights
        w = w_base * alpha                           # [B,k]

        # if some rows become all-zero after cutoff, fallback to w_base (no cutoff) for those rows
        row_sum = w.sum(dim=1, keepdim=True)  # [B,1]
        all_cut = (row_sum <= 0.0)  # [B,1]

        # 正常行归一化
        w = w / (row_sum + eps)

        # 对于 all_cut 行，直接置零（不 revision）
        if all_cut.any():
            w[all_cut.squeeze(-1)] = 0.0

    # normalize weights
    w = w / (w.sum(dim=1, keepdim=True) + eps)       # [B,k]

    if print_debug:
        vmin = vals.min().item()
        vmed = vals.median().item()
        vmax = vals.max().item()
        print(f"[knn] vals min/median/max {vmin:.6f} {vmed:.6f} {vmax:.6f}")

        if tau is not None:
            cut_ratio = (vals <= tau).float().mean().item()
            all_cut_ratio = all_cut.float().mean().item()
            print(f"[alpha] keep_ratio={cut_ratio:.3f} all_cut_ratio={all_cut_ratio:.3f}")

        if tau is not None:
            keep_ratio = (vals <= tau).float().mean().item()
            # how many queries got all neighbors cut (before fallback)
            all_cut = ((vals <= tau).sum(dim=1) == 0).float().mean().item()
            a_mean = alpha.mean().item() if alpha is not None else float("nan")
            print(f"[alpha] tau={tau:.6f} keep_ratio={keep_ratio:.3f} all_cut_ratio={all_cut:.3f} alpha_mean={a_mean:.3f}")



        print(f"[knn] w max {w.max().item():.6f}  w min {w.min().item():.6f}")

    neigh_res = br[idx]                               # [B,k,H]
    delta = (w.unsqueeze(-1) * neigh_res).sum(dim=1)  # [B,H]

    if return_dist:
        top1 = vals[:, 0]
        return delta.unsqueeze(-1), top1
    else:
        return delta.unsqueeze(-1)



# -----------------------
# backbone
# -----------------------
def load_backbone_from_ckpt(
    ckpt_path: str,
    device: torch.device,
    override_flag_brdl: Optional[bool] = None,
) -> Tuple[torch.nn.Module, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt["config"]
    cfg = ProposedConfig(**cfg_dict) if isinstance(cfg_dict, dict) else ProposedConfig(cfg_dict)

    n_components = int(ckpt.get("n_components", 1))
    flag_brdl = bool(ckpt.get("flag_BRDL", True))
    if override_flag_brdl is not None:
        flag_brdl = bool(override_flag_brdl)

    model = ProposedModel(cfg, n_components=n_components, flag_BRDL=flag_brdl).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    meta = {
        "seq_len": cfg.seq_len,
        "pred_len": cfg.pred_len,
        "n_components": n_components,
        "flag_BRDL": flag_brdl,
        "npz_root": ckpt.get("npz_root", None),
    }
    return model, meta


@torch.no_grad()
def backbone_predict(backbone: torch.nn.Module, batch: dict, pred_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    out = backbone(
        x=batch["x"], x_mark=batch["x_mark"], y_all=batch["y"], y_mark=batch["y_mark"],
        decomp_gt=batch.get("decomp_gt", None), decomp_mask=batch.get("decomp_mask", None),
        return_dict=True,
    )
    y_hat = out["pred"]  # [B,H,1]
    y_true = batch["y"][:, -pred_len:, :]  # [B,H,1]
    return y_hat, y_true


# -----------------------
# main run
# -----------------------
def parse_args():
    p = argparse.ArgumentParser("Step5: PIR inference (lambda=1,gamma=1) and save outputs")
    p.add_argument("--npz_root", type=str, default="dataset/AEMO_2021_processed_npz/AEMO_NSW1")
    p.add_argument("--backbone_ckpt", type=str, required=True)

    p.add_argument("--dataset_name", type=str, default="AEMO_NSW1",
                   help="used only for runs/<dataset_name>/<model_name>/")
    p.add_argument("--model_name", type=str, required=True,
                   help="e.g., ours_L96H96_BRDL1_SL1_PIR1 or ours_L96H96_BRDL1_SL1_PIR0")

    p.add_argument("--k", type=int, default=8)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lambda_mode", type=str, default="one",
                   choices=["one"],
                   help="final protocol fixed: lambda=1. keep this for clarity.")
    p.add_argument("--use_x_repr", type=str, default="raw", choices=["raw", "meanstd"])

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--bank_batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--runs_root", type=str, default="runs")
    p.add_argument("--save_format", type=str, default="npz", choices=["npz", "npy"])
    p.add_argument("--no_test", action="store_true", help="skip test split")
    return p.parse_args()


def save_outputs(save_dir: str, split: str,
                 pred_base: np.ndarray, pred_pir: np.ndarray, gt: np.ndarray,
                 save_format: str = "npz"):
    os.makedirs(save_dir, exist_ok=True)
    if save_format == "npz":
        out_path = os.path.join(save_dir, f"{split}_outputs.npz")
        np.savez_compressed(out_path, pred_base=pred_base, pred_pir=pred_pir, gt=gt)
        print(f"[save] {split}: {out_path}  (pred_base={pred_base.shape} pred_pir={pred_pir.shape} gt={gt.shape})")
    else:
        np.save(os.path.join(save_dir, f"{split}_pred_base.npy"), pred_base)
        np.save(os.path.join(save_dir, f"{split}_pred_pir.npy"), pred_pir)
        np.save(os.path.join(save_dir, f"{split}_gt.npy"), gt)
        print(f"[save] {split}: saved 3 npy files under {save_dir}")


@torch.no_grad()
def run_split(
    split: str,
    backbone: torch.nn.Module,
    ds: Dataset_Custom_withDecomp,
    bank_keys: torch.Tensor,
    bank_res: torch.Tensor,
    k: int,
    gamma: float,
    use_x_repr: str,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, drop_last=False)

    pred_base_list: List[np.ndarray] = []
    pred_pir_list: List[np.ndarray] = []
    gt_list: List[np.ndarray] = []

    # for corr(delta,res) check
    all_delta = []
    all_res = []

    for step, batch in enumerate(dl):
        for kkk, vvv in batch.items():
            if torch.is_tensor(vvv):
                batch[kkk] = vvv.to(device)

        y_hat, y_true = backbone_predict(backbone, batch, pred_len=ds.pred_len)  # [B,H,1]
        res = (y_true - y_hat)  # signed [B,H,1]

        if step == 0:
            q = batch["x"].squeeze(-1)
            print("[debug-key] query mean/std:",
                  float(q.mean()), float(q.std()))
            print("[debug-key] bank  mean/std:",
                  float(bank_keys.mean()), float(bank_keys.std()))



        delta, top1 = knn_delta_from_bank(
            x_batch=batch["x"],
            bank_keys=bank_keys,
            bank_res=bank_res,
            k=k,
            device=device,
            use_x_repr=use_x_repr,
            print_debug=(step == 0),
            tau=4,
            return_dist=True
        )  # [B,H,1]

        # lambda=1 fixed
        y_rev = y_hat + gamma * delta

        # accumulate outputs
        pred_base_list.append(y_hat.detach().cpu().numpy().astype(np.float32))
        pred_pir_list.append(y_rev.detach().cpu().numpy().astype(np.float32))
        gt_list.append(y_true.detach().cpu().numpy().astype(np.float32))

        # corr check
        all_delta.append(_to_1d_np(delta))
        all_res.append(_to_1d_np(res))

        # if step == 0:  # 或 step==0
        if True:
            d = delta.squeeze(-1)
            r = res.squeeze(-1)

            t1 = top1.detach().cpu()
            print("[debug-dist] top1 min/median/p90/max:",
                  float(t1.min()),
                  float(t1.median()),
                  float(torch.quantile(t1, 0.9)),
                  float(t1.max()))

            abs_res = r.abs().view(-1)
            abs_del = d.abs().view(-1)

            print("[debug-mag] |res| mean/std:",
                  float(abs_res.mean()), float(abs_res.std()))
            print("[debug-mag] |delta| mean/std:",
                  float(abs_del.mean()), float(abs_del.std()))

            print("[debug-mag] |res| q50/q90/q99:",
                  float(torch.quantile(abs_res, 0.5)),
                  float(torch.quantile(abs_res, 0.9)),
                  float(torch.quantile(abs_res, 0.99)))

            print("[debug-mag] |delta| q50/q90/q99:",
                  float(torch.quantile(abs_del, 0.5)),
                  float(torch.quantile(abs_del, 0.9)),
                  float(torch.quantile(abs_del, 0.99)))

            corr = pearson_corr_np(_to_1d_np(d), _to_1d_np(r))
            sign_agree = (torch.sign(d) == torch.sign(r)).float().mean().item()
            ratio = (d.abs() / (r.abs().clamp_min(1e-6))).detach().cpu().numpy().reshape(-1)
            print(f"[pir-debug] step={step} corr(delta,res)={corr:.3f} sign_agree={sign_agree:.3f} "
                  f"|delta|/|res| mean={ratio.mean():.3f} p90={np.quantile(ratio, 0.9):.3f}")

    pred_base = np.concatenate(pred_base_list, axis=0)  # [N,H,1]
    pred_pir = np.concatenate(pred_pir_list, axis=0)
    gt = np.concatenate(gt_list, axis=0)

    delta_vec = np.concatenate(all_delta, axis=0)
    res_vec = np.concatenate(all_res, axis=0)
    pear = pearson_corr_np(delta_vec, res_vec)
    spear = spearman_corr_np(delta_vec, res_vec)

    e0 = ((pred_base - gt) ** 2).mean(axis=(1, 2))
    e1 = ((pred_pir - gt) ** 2).mean(axis=(1, 2))
    gain = (e0 - e1)

    print(f"[{split}] corr(delta,res): pear={pear:.3f} sp={spear:.3f}")
    print(f"[{split}] mean e0={e0.mean():.6f} mean e1={e1.mean():.6f} mean gain={gain.mean():.6f}")

    return pred_base, pred_pir, gt


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    # ---- output dir ----
    save_dir = os.path.join(args.runs_root, args.dataset_name, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"[run] save_dir = {save_dir}")

    # ---- dataset ----
    ds_train = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="train", return_dict=True)
    ds_val = Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="val", return_dict=True)
    ds_test = None if args.no_test else Dataset_Custom_withDecomp(npz_root=args.npz_root, flag="test", return_dict=True)

    # ---- backbone ----
    backbone, meta = load_backbone_from_ckpt(args.backbone_ckpt, device=device)
    print(f"[backbone] seq_len={meta['seq_len']} pred_len={meta['pred_len']} "
          f"n_comp={meta['n_components']} BRDL={meta['flag_BRDL']}")

    # ---- build bank (on fly, no file) ----
    print("[bank] building residual bank from TRAIN ...")
    bank_keys, bank_res = build_residual_bank(
        backbone=backbone,
        ds_train=ds_train,
        batch_size=args.bank_batch_size,
        device=device,
        num_workers=args.num_workers,
        use_x_repr=args.use_x_repr,
    )
    print(f"[bank] built: keys={tuple(bank_keys.shape)} res={tuple(bank_res.shape)}")

    # ---- run VAL ----
    pred_base, pred_pir, gt = run_split(
        split="val",
        backbone=backbone,
        ds=ds_val,
        bank_keys=bank_keys,
        bank_res=bank_res,
        k=args.k,
        gamma=args.gamma,
        use_x_repr=args.use_x_repr,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
    )
    save_outputs(save_dir, "val", pred_base, pred_pir, gt, save_format=args.save_format)

    # ---- run TEST ----
    if ds_test is not None:
        pred_base_t, pred_pir_t, gt_t = run_split(
            split="test",
            backbone=backbone,
            ds=ds_test,
            bank_keys=bank_keys,
            bank_res=bank_res,
            k=args.k,
            gamma=args.gamma,
            use_x_repr=args.use_x_repr,
            batch_size=args.batch_size,
            device=device,
            num_workers=args.num_workers,
        )
        save_outputs(save_dir, "test", pred_base_t, pred_pir_t, gt_t, save_format=args.save_format)

    print("[done] Step5 PIR inference completed.")


if __name__ == "__main__":
    main()
