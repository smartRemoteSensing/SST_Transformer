"""Verify A1 test metrics with the included three-seed checkpoints."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

from data import compute_stats_ml
from evaluate import build_model, evaluate_split, parse_split

PAPER_TEST = {
    "rmse": [0.46703, 0.57756, 0.62752],
    "ratio": 0.8313,
}


def main():
    parser = argparse.ArgumentParser(description="Verify included A1 checkpoints on the test split.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--start-month", type=int, default=0)
    parser.add_argument("--in-months", type=int, default=6)
    parser.add_argument("--leads", type=int, default=3)
    parser.add_argument("--n-train", type=int, default=480)
    parser.add_argument("--test-split", default="516:545")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    sst = np.asarray(np.load(args.data).astype(np.float32))
    height, width = sst.shape[1:]
    stats = compute_stats_ml(sst, args.start_month, args.n_train, args.leads, -80.0, 1.0)
    model_args = argparse.Namespace(
        in_months=args.in_months, leads=args.leads, pointwise_ffn=False,
        start_month=args.start_month, n_train=args.n_train,
        batch_size=args.batch_size, workers=args.workers)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    test_lo, test_hi = parse_split(args.test_split)
    paths = sorted(glob.glob(os.path.join(args.checkpoint_dir, "a1_seed*.pt")))
    if not paths:
        raise SystemExit(f"No a1_seed*.pt files found in {args.checkpoint_dir}")

    results = {}
    for path in paths:
        name = os.path.basename(path)
        model = build_model(stats, height, width, model_args)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        metrics, _, _, _ = evaluate_split(
            model_args, sst, stats, model, device, "test", test_lo, test_hi)
        item = metrics["A1"]
        results[name] = {"test_rmse": item["rmse"], "test_ratio": item["ratio"]}
        print(f"{name:16s} L1={item['rmse'][0]:.5f} L2={item['rmse'][1]:.5f} "
              f"L3={item['rmse'][2]:.5f} ratio={item['ratio']:.4f}")

    rmse = np.asarray([value["test_rmse"] for value in results.values()])
    ratio = np.asarray([value["test_ratio"] for value in results.values()])
    summary = {
        "rmse_mean": rmse.mean(axis=0).tolist(),
        "rmse_std": rmse.std(axis=0, ddof=1).tolist() if len(rmse) > 1 else [0.0] * len(rmse[0]),
        "ratio_mean": float(ratio.mean()),
        "ratio_std": float(ratio.std(ddof=1)) if len(ratio) > 1 else 0.0,
    }
    print(f"mean+-std        L1={summary['rmse_mean'][0]:.5f}+-{summary['rmse_std'][0]:.5f} "
          f"L2={summary['rmse_mean'][1]:.5f}+-{summary['rmse_std'][1]:.5f} "
          f"L3={summary['rmse_mean'][2]:.5f}+-{summary['rmse_std'][2]:.5f} "
          f"ratio={summary['ratio_mean']:.4f}+-{summary['ratio_std']:.4f}")
    print(f"paper            L1={PAPER_TEST['rmse'][0]:.5f} "
          f"L2={PAPER_TEST['rmse'][1]:.5f} L3={PAPER_TEST['rmse'][2]:.5f} "
          f"ratio={PAPER_TEST['ratio']:.4f}")
    payload = {"checkpoints": results, "summary": summary, "paper": PAPER_TEST}
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"Saved to {args.out_json}")


if __name__ == "__main__":
    main()