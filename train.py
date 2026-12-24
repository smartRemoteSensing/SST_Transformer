"""Train A1 (or pointwise-FFN A0) from scratch and report validation/test metrics."""
from __future__ import annotations

import argparse

import numpy as np
import torch
from lightning import Trainer
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from data import MultiLeadDataset, compute_stats_ml
from lightning_module import EMA, SSTMultiLead


def parse_split(text: str) -> tuple[int, int]:
    lo, hi = text.split(":")
    return int(lo), int(hi)


def format_metrics(tag: str, metrics: dict, leads: int) -> str:
    row = metrics
    fields = [f"val_rel={float(row.get('val_rel', float('nan'))):.4f}",
              f"mean_rmse={float(row.get('val_rmse', float('nan'))):.4f}"]
    for lead in range(1, leads + 1):
        value = row.get(f"val_rmse_area/model/lead{lead}", float("nan"))
        fields.append(f"L{lead}={float(value):.4f}")
    return f"[{tag}] " + " ".join(fields)


def main():
    parser = argparse.ArgumentParser(description="Train A1 (spherical-conv FFN by default).")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="runs/a1")
    parser.add_argument("--pointwise-ffn", action="store_true",
                        help="Use pointwise FFN (A0) instead of spherical-conv FFN (A1 default)")
    parser.add_argument("--start-month", type=int, default=0)
    parser.add_argument("--in-months", type=int, default=6)
    parser.add_argument("--leads", type=int, default=3)
    parser.add_argument("--n-train", type=int, default=480)
    parser.add_argument("--val-split", default="480:516")
    parser.add_argument("--test-split", default="516:545")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-pred", default=None)
    args = parser.parse_args()

    seed_everything(args.seed, workers=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sst = np.asarray(np.load(args.data).astype(np.float32))
    height, width = sst.shape[1:]
    val_lo, val_hi = parse_split(args.val_split)
    test_lo, test_hi = parse_split(args.test_split)
    stats = compute_stats_ml(sst, args.start_month, args.n_train, args.leads, -80.0, 1.0)

    model = SSTMultiLead(
        leads=args.leads,
        base_mse=stats["base_mse"],
        height=height,
        width=width,
        in_months=args.in_months,
        patch=4,
        dim=384,
        depth=12,
        heads=6,
        mlp_ratio=4.0,
        dropout=0.0,
        refine_ch=32,
        conv_ffn=not args.pointwise_ffn,
        clim=stats["clim"],
        sigma_anom=stats["sigma_anom"],
        sigma_delta=stats["sigma_delta"],
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lat_range=(-80.0, 80.0),
        resolution=1.0,
    )
    print(f"{'A0' if args.pointwise_ffn else 'A1'} parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    train_ds = MultiLeadDataset(
        sst, args.start_month, args.in_months, args.in_months - 1, args.n_train - 1,
        args.leads, target_max=args.n_train)
    val_ds = MultiLeadDataset(
        sst, args.start_month, args.in_months, val_lo - 1, val_hi - 1,
        args.leads, target_max=val_hi)
    test_ds = MultiLeadDataset(
        sst, args.start_month, args.in_months, test_lo - 1, test_hi - 1,
        args.leads, target_max=None)
    train_loader = DataLoader(
        train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(
        val_ds, args.batch_size, shuffle=False, num_workers=args.workers,
        persistent_workers=args.workers > 0)
    test_loader = DataLoader(
        test_ds, args.batch_size, shuffle=False, num_workers=args.workers,
        persistent_workers=args.workers > 0)

    callbacks = [
        ModelCheckpoint(
            dirpath=args.out, monitor="val_rel", mode="min", save_top_k=1,
            filename=("a0" if args.pointwise_ffn else "a1") + "-{epoch:03d}-{val_rel:.4f}"),
        LearningRateMonitor(logging_interval="step"),
    ]
    if args.ema_decay > 0:
        callbacks.append(EMA(args.ema_decay))

    trainer = Trainer(
        default_root_dir=args.out,
        logger=CSVLogger(args.out, name="logs"),
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        precision=args.precision,
        gradient_clip_val=args.grad_clip,
        log_every_n_steps=20,
        callbacks=callbacks,
    )
    trainer.fit(model, train_loader, val_loader)
    best_path = callbacks[0].best_model_path
    print(f"Best checkpoint: {best_path}")

    for tag, loader in (("val", val_loader), ("test", test_loader)):
        metrics = trainer.validate(model, loader, ckpt_path="best", verbose=False)[0]
        print(format_metrics(tag, metrics, args.leads))


if __name__ == "__main__":
    main()