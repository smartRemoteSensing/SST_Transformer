# A1: Multi-lead Monthly SST Forecasting

Clean PyTorch/Lightning implementation of **A1** for monthly sea surface temperature (SST) forecasting, including training, evaluation, and the persistence / anomaly-persistence / damped-persistence baselines.

## Model summary

- **Task**: input a 6-month SST sequence on a 1° global grid (`160 × 360`), predict absolute SST at leads 1–3 months.
- **Backbone**: convolutional ViT with patch size 4, 12 Transformer blocks, `dim = 384`, 6 heads, and **Sphere-ConvFFN** (`mlp_ratio = 4`). Each block uses `Linear → depthwise 3×3 convolution on the token grid (circular longitude padding, replicate latitude padding) → GELU → Linear`.
- **Conditioning**: adaLN-Zero conditioned on target-month harmonic features (sin/cos for harmonics 1–3).
- **Coordinates**: 13 fixed static input channels (latitude/longitude sin/cos + 9 real spherical-harmonic basis functions with degree ≤ 2) and a fixed 2D sincos token positional encoding scaled by one learnable scalar.
- **Output**: **anomaly persistence plus a learned residual**. The prediction is
  `clim(target month) + (SST_last_month - clim(last month)) + residual * sigma_delta`.
  The residual head is zero-initialized, so training starts exactly from anomaly persistence.
- **Parameters**: `32,950,064`.

The same code can run the pointwise-FFN A0 variant by adding `--pointwise-ffn` (`32,765,744` parameters). A1 is the default.

## Repository layout

| File | Purpose |
|---|---|
| `data.py` | Dataset construction and training-period statistics (`clim`, `sigma_anom`, `sigma_delta`, `base_mse`). |
| `model.py` | Shared A1/A0 model: `SSTTransformer`, `Block`, `SphereConvMLP`, `PadConv`, spherical-harmonic and sincos encodings. |
| `lightning_module.py` | `SSTMultiLead` Lightning module, normalized anomaly-residual loss, EMA callback, validation metrics. |
| `train.py` | End-to-end A1 training, validation checkpoint selection, and post-training validation/test reporting. |
| `evaluate.py` | Load an A1 checkpoint and compare it with climatology, persistence, anomaly persistence, and damped persistence on validation/test splits. |
| `verify_a1.py` | One-command verification of the three included A1 checkpoints on the test split. |
| `baselines.py` | Statistical baselines, including latitude-band damped-persistence coefficient fitting. |
| `checkpoints/` | Weights-only A1 state dicts for seeds 0–2 plus `manifest.json` with SHA-256 and verified metrics. |

## Data format

Place the monthly SST array at any local path and pass it with `--data`. The file must be a `.npy` array with shape:

```text
[N_months, H, W]
```

with `H = 160`, `W = 360`, latitude ordered from -80° to 80° at 1° spacing, and longitude ordered around the globe at 1° spacing. Values are monthly mean SST in °C; land cells are `NaN`.

Default split indices used in the paper:

| Split | Months | Usage |
|---|---:|---|
| Train | `0:480` | Fit statistics, damped-persistence coefficients, and model weights. |
| Validation | `480:516` | Select the best EMA checkpoint by `val_rel`. |
| Test | `516:545` | Final evaluation. |

Data and checkpoints are not included in this repository.

## Installation

```bash
pip install -r requirements.txt
```

## Training A1

```bash
python train.py \
  --data data/era5_sst_1980_2025.npy \
  --out runs/a1_seed0 \
  --epochs 30 \
  --seed 0
```

Defaults follow the paper configuration: batch size 4, AdamW (`lr = 2e-4`, `betas = (0.9, 0.95)`), weight decay 0.05 on weights with `ndim > 1`, 1000-step warmup followed by cosine decay to 1% of peak, gradient clipping 1.0, EMA decay 0.999, and `bf16-mixed` precision. On CPU, pass `--precision 32-true`. The best EMA checkpoint is saved under `--out` and selected by minimum `val_rel`.

## Evaluation and baselines

```bash
python evaluate.py \
  --data data/era5_sst_1980_2025.npy \
  --checkpoint runs/a1_seed0/a1-...ckpt \
  --which both
```

The evaluator prints area-weighted RMSE at leads 1, 2, and 3 for:

1. **Climatology**: monthly training climatology at the target month.
2. **Persistence**: repeat the last observed absolute SST.
3. **Anomaly persistence**: `clim(t+k) + (SST_t - clim(t))`.
4. **Damped persistence**: `clim(t+k) + alpha_k(lat) * (SST_t - clim(t))`, where `alpha_k(lat)` is fitted separately for each lead and latitude band from training anomaly pairs by area-weighted least squares. Latitude bands: `[-80, -60, -50, ..., 50, 60, 80]` degrees.
5. **A1**: the loaded model checkpoint.

The reported `ratio` is the mean over the three leads of `model_RMSE / anomaly_persistence_RMSE`. Area weights are `cos(latitude)`.

Useful optional arguments:

```bash
--which val|test|both
--val-split 480:516
--test-split 516:545
--pointwise-ffn              # switch to A0 pointwise FFN
--save-pred path/prefix      # save origins, truth, A1 predictions, anomaly persistence
--out-json path/metrics.json # save metrics as JSON
```

## Included A1 checkpoints

The `checkpoints/` folder contains the three A1 seeds used for the paper metrics. Files are **weights-only state dicts** (`torch.save(state_dict)`) extracted from the original Lightning checkpoints; optimizer states are removed but all model parameters and statistics buffers are unchanged.

| File | Original run | Validation ratio | Test RMSE L1 / L2 / L3 | Test ratio |
|---|---|---:|---|---:|
| `checkpoints/a1_seed0.pt` | `code/lightning_logs/version_3` | 0.8164 | 0.46782 / 0.57773 / 0.62689 | 0.8316 |
| `checkpoints/a1_seed1.pt` | `code/lightning_logs/version_4` | 0.8195 | 0.46693 / 0.57720 / 0.62674 | 0.8307 |
| `checkpoints/a1_seed2.pt` | `code/lightning_logs/version_5` | 0.8182 | 0.46634 / 0.57763 / 0.62893 | 0.8315 |

Mean ± std (three seeds): **0.46703 ± 0.00074 / 0.57752 ± 0.00028 / 0.62752 ± 0.00122**, ratio **0.8313 ± 0.0005**. This reproduces the paper values (L2 differs by `4e-5` due to rounding/aggregation).

Verify all three checkpoints in one command:

```bash
python verify_a1.py \
  --data data/era5_sst_1980_2025.npy \
  --out-json checkpoints/verified_test_metrics.json
```

Or verify a single checkpoint with `evaluate.py`:

```bash
python evaluate.py \
  --data data/era5_sst_1980_2025.npy \
  --checkpoint checkpoints/a1_seed0.pt \
  --which test
```

`checkpoints/manifest.json` records SHA-256 hashes, state-dict key counts (180), parameter count (`32,950,064`), and per-seed test metrics. Each `.pt` file is about 129 MB; for a plain GitHub repository, use Git LFS or attach the checkpoints as release/cloud assets.

## Paper reference metrics

Test set (A1, mean over three seeds; ratio relative to anomaly persistence):

| Method | RMSE L1 | RMSE L2 | RMSE L3 | Ratio |
|---|---:|---:|---:|---:|
| Climatology | 0.88920 | 0.88944 | 0.89506 | 1.3578 |
| Persistence | 1.16127 | 2.10147 | 2.88475 | 2.9369 |
| Anomaly persistence | 0.52692 | 0.70695 | 0.79376 | 1.0000 |
| Damped persistence | 0.50781 | 0.65923 | 0.72973 | 0.9385 |
| A1 | 0.46703 ± 0.00077 | 0.57756 ± 0.00031 | 0.62752 ± 0.00121 | 0.8313 ± 0.0005 |

The A1 checkpoint state dict has 180 keys (`patch_embed`, `cond`, `blocks.*.mlp.fc1/dw/fc2`, `final_ada`, `refine`, `head`, and statistics buffers) and loads with `strict=True` in `evaluate.py`.

## Reproducibility checklist

- Fix random seed with `--seed 0` (repeat for seeds `1` and `2` for the paper mean ± standard deviation).
- Use the same `--start-month 0 --in-months 6 --leads 3 --n-train 480` defaults for training and evaluation.
- Model selection uses validation `val_rel` only; the test period is never used for checkpoint selection.
- Damped-persistence coefficients and all climatology statistics are computed from the training split only.