"""Evaluate an A1 (or pointwise-FFN A0) checkpoint and statistical SST baselines."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines import area_weights, fit_damped_alpha, make_baseline_forecasts, rmse_per_lead
from data import MultiLeadDataset, compute_stats_ml
from lightning_module import SSTMultiLead


def parse_split(text: str) -> tuple[int, int]:
    lo, hi = text.split(":")
    return int(lo), int(hi)


def load_state_dict(checkpoint_path: str):
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return checkpoint.get("state_dict", checkpoint)


def build_model(stats: dict, height: int, width: int, args) -> SSTMultiLead:
    return SSTMultiLead(
        height=height,
        width=width,
        in_months=args.in_months,
        leads=args.leads,
        patch=4,
        dim=384,
        depth=12,
        heads=6,
        mlp_ratio=4.0,
        dropout=0.0,
        refine_ch=32,
        conv_ffn=not args.pointwise_ffn,
        base_mse=stats["base_mse"],
        clim=stats["clim"],
        sigma_anom=stats["sigma_anom"],
        sigma_delta=stats["sigma_delta"],
        lr=2e-4,
        weight_decay=0.05,
        warmup_steps=1000,
        lat_range=(-80.0, 80.0),
        resolution=1.0,
    )


@torch.no_grad()
def predict_model(model, loader, device) -> np.ndarray:
    outputs = []
    for x, _, month, _ in loader:
        pred = model(x.to(device), month.to(device))
        outputs.append(pred.float().cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0,))


def evaluate_split(args, sst, stats, model, device, split_name, lo, hi):
    target_max = None if split_name == "test" else hi
    dataset = MultiLeadDataset(
        sst, args.start_month, args.in_months, lo - 1, hi - 1, args.leads, target_max=target_max)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=torch.cuda.is_available())
    months_all = (args.start_month + np.arange(len(sst))) % 12
    anom_all = sst - stats["clim"][months_all]
    area = area_weights(sst.shape[1], -80.0, 1.0)
    alphas = fit_damped_alpha(
        anom_all, args.n_train, args.leads, area, in_months=args.in_months,
        lat_min=-80.0, resolution=1.0)
    origins, truth, preds = make_baseline_forecasts(
        sst, stats["clim"], alphas, args.start_month, args.in_months,
        lo - 1, hi - 1, args.leads, target_max=target_max)
    if not np.array_equal(dataset.origins, origins):
        raise RuntimeError("Dataset origins do not match baseline origins")
    model_pred = predict_model(model, loader, device)
    if model_pred.shape != truth.shape:
        raise RuntimeError(f"Unexpected model prediction shape: {model_pred.shape} vs {truth.shape}")
    model_key = "A0" if args.pointwise_ffn else "A1"
    preds[model_key] = model_pred
    valid_origin = np.isfinite(sst[origins])
    anomaly_rmse = rmse_per_lead(preds["anomaly_persistence"], truth, valid_origin, area)
    results = {}
    for name in ("climatology", "persistence", "anomaly_persistence", "damped_persistence", model_key):
        rmse = rmse_per_lead(preds[name], truth, valid_origin, area)
        ratio = float(np.mean([rmse[k] / anomaly_rmse[k] for k in range(args.leads)]))
        results[name] = {"rmse": rmse, "ratio": ratio}
    return results, origins, truth, preds


def print_results(split_name: str, results: dict, model_key: str):
    print(f"\n[{split_name}]")
    print(f"{'method':22s} {'RMSE L1':>10s} {'RMSE L2':>10s} {'RMSE L3':>10s} {'ratio':>8s}")
    for name in ("climatology", "persistence", "anomaly_persistence", "damped_persistence", model_key):
        item = results[name]
        print(f"{name:22s} {item['rmse'][0]:10.5f} {item['rmse'][1]:10.5f} "
              f"{item['rmse'][2]:10.5f} {item['ratio']:8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate A1 and persistence baselines.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pointwise-ffn", action="store_true",
                        help="Use pointwise FFN (A0) instead of spherical-conv FFN (A1 default)")
    parser.add_argument("--start-month", type=int, default=0)
    parser.add_argument("--in-months", type=int, default=6)
    parser.add_argument("--leads", type=int, default=3)
    parser.add_argument("--n-train", type=int, default=480)
    parser.add_argument("--val-split", default="480:516")
    parser.add_argument("--test-split", default="516:545")
    parser.add_argument("--which", choices=["both", "val", "test"], default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-pred", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    sst = np.asarray(np.load(args.data).astype(np.float32))
    height, width = sst.shape[1:]
    stats = compute_stats_ml(sst, args.start_month, args.n_train, args.leads, -80.0, 1.0)
    model = build_model(stats, height, width, args)
    state = load_state_dict(args.checkpoint)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval()

    splits = []
    if args.which in ("both", "val"):
        splits.append(("val", *parse_split(args.val_split)))
    if args.which in ("both", "test"):
        splits.append(("test", *parse_split(args.test_split)))

    payload = {}
    for split_name, lo, hi in splits:
        results, origins, truth, preds = evaluate_split(
            args, sst, stats, model, device, split_name, lo, hi)
        print_results(split_name, results, "A0" if args.pointwise_ffn else "A1")
        payload[split_name] = results
        if args.save_pred:
            np.savez_compressed(
                f"{args.save_pred}_{split_name}.npz", origins=origins, truth=truth,
                pred=preds["A0"], anomaly_persistence=preds["anomaly_persistence"])
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"Saved metrics to {args.out_json}")


if __name__ == "__main__":
    main()