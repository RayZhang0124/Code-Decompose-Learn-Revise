# scripts/smoke_train_step2.py
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from models.ProposedModel import ProposedModel, ProposedConfig
from data_provider.data_loader import Dataset_Custom_withDecomp  # 你自己的类


def compute_losses(batch, out, pred_len: int, lambda_decomp: float, flag_BRDL: bool):
    """
    batch: dict from dataset
    out: dict from model
    """
    y_all = batch["y"]  # [B,label+pred,1]
    y_true = y_all[:, -pred_len:, :]  # [B,pred,1]
    pred = out["pred"]

    loss_forecast = torch.mean((pred - y_true) ** 2)

    loss_decomp = torch.tensor(0.0, device=pred.device)
    if flag_BRDL and (lambda_decomp > 0):
        decomp_pred = out["decomp_pred"]  # [B,L,K]
        decomp_gt = batch["decomp_gt"]    # [B,L,K]
        mask = batch["decomp_mask"].float()  # [B,L]

        # mask over time steps, keep component dim
        mask3 = mask.unsqueeze(-1)  # [B,L,1]
        diff2 = (decomp_pred - decomp_gt) ** 2
        # mean over only valid positions
        denom = mask3.sum().clamp_min(1.0)
        loss_decomp = (diff2 * mask3).sum() / denom

    loss = loss_forecast + lambda_decomp * loss_decomp
    return loss, loss_forecast.detach(), loss_decomp.detach()


def run_one(flag_BRDL: bool, npz_root: str, n_components: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # dataset
    ds = Dataset_Custom_withDecomp(
        npz_root=npz_root,
        flag="train",
        return_dict=True,
    )
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0, drop_last=True)

    cfg = ProposedConfig(
        seq_len=ds.seq_len,
        pred_len=ds.pred_len,
        d_model=256,     # smoke test: smaller is faster
        n_heads=4,
        e_layers=2,
        d_ff=512,
        dropout=0.1,
        activation="gelu",
        factor=1,
        embed="timeF",
        freq=ds.freq if ds.freq is not None else "30min",
        use_norm=True,
    )

    model = ProposedModel(cfg, n_components=n_components, flag_BRDL=flag_BRDL).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    lambda_decomp = 1.0 if flag_BRDL else 0.0

    model.train()
    for step, batch in enumerate(dl):
        # move to device
        for k in list(batch.keys()):
            batch[k] = batch[k].to(device)

        out = model(
            x=batch["x"],
            x_mark=batch["x_mark"],
            y_all=batch["y"],
            y_mark=batch["y_mark"],
            decomp_gt=batch.get("decomp_gt", None),
            decomp_mask=batch.get("decomp_mask", None),
            return_dict=True,
        )

        loss, lf, ld = compute_losses(batch, out, ds.pred_len, lambda_decomp, flag_BRDL)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        print(f"[BRDL={flag_BRDL}] step={step:03d} loss={loss.item():.6f} "
              f"forecast={lf.item():.6f} decomp={ld.item():.6f}")

        if step >= 50:  # smoke test only
            break


if __name__ == "__main__":
    NPZ_ROOT = "dataset/AEMO_2021_processed_npz/AEMO_NSW1"
    # n_components must match your meta.json (n_comp)
    # simplest: read from dataset meta if你愿意，也可直接写死
    import os
    import json
    meta_path = os.path.join(NPZ_ROOT, 'meta.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.json not found: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        N_COMPONENTS = json.load(f).get('n_comp')

    print("=== Smoke test: BRDL=False (vanilla iTransformer) ===")
    run_one(flag_BRDL=False, npz_root=NPZ_ROOT, n_components=N_COMPONENTS)

    print("\n=== Smoke test: BRDL=True (with decomp head + masked loss) ===")
    run_one(flag_BRDL=True, npz_root=NPZ_ROOT, n_components=N_COMPONENTS)


