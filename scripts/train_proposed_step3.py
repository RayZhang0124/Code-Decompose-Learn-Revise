# scripts/train_proposed_step3.py
import torch
from torch.utils.data import DataLoader

from models.ProposedModel import ProposedModel, ProposedConfig
from data_provider.data_loader import Dataset_Custom_withDecomp
from selective_learning.uncertainty_mask import UncertaintyMaskController, UncertaintyMaskConfig


def masked_mse(pred, y_true, keep_mask):
    # pred,y_true: [B,H,1]; keep_mask: [B,H]
    err2 = (pred.squeeze(-1) - y_true.squeeze(-1)) ** 2  # [B,H]
    denom = keep_mask.sum().clamp_min(1.0)
    return (err2 * keep_mask).sum() / denom


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    NPZ_ROOT = "dataset/AEMO_2021_processed_npz/AEMO_NSW1"
    ds_train = Dataset_Custom_withDecomp(npz_root=NPZ_ROOT, flag="train", return_dict=True)
    dl = DataLoader(ds_train, batch_size=16, shuffle=True, num_workers=0, drop_last=True)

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

    # --- uncertainty-only controller ---
    um_cfg = UncertaintyMaskConfig(pred_len=ds_train.pred_len, r_u=0.2, warmup_epochs=1, device="cpu")
    controller = UncertaintyMaskController(num_samples=len(ds_train), cfg=um_cfg)

    lambda_decomp = 1.0

    EPOCHS = 10
    for ep in range(EPOCHS):
        model.train()
        controller.start_epoch(ep)

        for step, batch in enumerate(dl):
            # move tensors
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

            # uncertainty keep mask for this batch
            keep_u = controller.get_batch_keep_mask(batch["sample_idx"], device=device)  # [B,H]

            # forecast loss (masked)
            loss_forecast = masked_mse(pred, y_true, keep_u)

            # decomp loss (unmasked, still uses decomp_mask on seq_len)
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

            # update residual history for uncertainty statistics
            with torch.no_grad():
                residual = (pred - y_true).abs().squeeze(-1)  # [B,H]
                controller.update_history(batch["sample_idx"], residual)

            if step % 50 == 0:
                print(f"ep={ep} step={step} loss={loss.item():.4f} "
                      f"forecast(masked)={loss_forecast.item():.4f} decomp={loss_decomp.item():.4f} "
                      f"keep_ratio={keep_u.mean().item():.3f}")

        # epoch end -> update abs mask for next epoch
        controller.end_epoch()
        print(f"[epoch {ep}] updated uncertainty mask for next epoch.")


if __name__ == "__main__":
    main()
