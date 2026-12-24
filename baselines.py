"""Statistical SST forecast baselines: persistence, anomaly persistence, and damped persistence."""
from __future__ import annotations

import numpy as np

BAND_EDGES = [-80.0, -60.0, -50.0, -40.0, -30.0, -20.0, -10.0,
              0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0]


def area_weights(height: int, lat_min: float = -80.0, resolution: float = 1.0) -> np.ndarray:
    lat = lat_min + (np.arange(height) + 0.5) * resolution
    return np.cos(np.deg2rad(lat)).astype(np.float32)[:, None]


def _band_rows(height: int, lat_min: float, resolution: float, edges=BAND_EDGES):
    lat = lat_min + (np.arange(height) + 0.5) * resolution
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (lat >= low) & (lat < high)
        if mask.any():
            rows.append(mask)
    return rows


def fit_damped_alpha(
    anom: np.ndarray,
    n_train: int,
    leads: int,
    area: np.ndarray,
    in_months: int = 6,
    lat_min: float = -80.0,
    resolution: float = 1.0,
) -> dict[int, np.ndarray]:
    """Fit latitude-band damping coefficients from training anomaly pairs."""
    height = anom.shape[1]
    rows = _band_rows(height, lat_min, resolution)
    alphas = {}
    for k in range(1, leads + 1):
        origins = np.arange(in_months - 1, n_train - k)
        src, tgt = anom[origins], anom[origins + k]
        valid = np.isfinite(src) & np.isfinite(tgt)
        weight = valid * area[None]
        alpha = np.ones(height, dtype=np.float32)
        for row_mask in rows:
            w = weight[:, row_mask, :]
            s = np.where(valid[:, row_mask, :], src[:, row_mask, :], 0.0)
            t = np.where(valid[:, row_mask, :], tgt[:, row_mask, :], 0.0)
            den = float((w * s * s).sum())
            alpha[row_mask] = float((w * s * t).sum() / den) if den > 1e-12 else 1.0
        alphas[k] = alpha
    return alphas


def make_baseline_forecasts(
    sst: np.ndarray,
    clim: np.ndarray,
    alphas: dict[int, np.ndarray],
    start_month: int,
    in_months: int,
    origin_lo: int,
    origin_hi: int,
    leads: int,
    target_max: int | None = None,
):
    """Build truth and absolute-SST forecasts for four statistical baselines."""
    n_time, height, width = sst.shape
    target_max = n_time if target_max is None else min(target_max, n_time)
    origins = np.arange(max(origin_lo, in_months - 1), origin_hi)
    months = (start_month + np.arange(n_time)) % 12
    names = ("persistence", "anomaly_persistence", "damped_persistence", "climatology")
    truth = np.full((len(origins), leads, height, width), np.nan, np.float32)
    preds = {name: np.full_like(truth, np.nan) for name in names}
    for i, origin in enumerate(origins):
        m0 = months[origin]
        last = sst[origin]
        last_anom = np.where(np.isfinite(last), last - clim[m0], 0.0)
        for k in range(1, leads + 1):
            target = origin + k
            if target >= target_max or target >= n_time:
                continue
            m_t = int(months[target])
            truth[i, k - 1] = sst[target]
            preds["persistence"][i, k - 1] = last
            preds["anomaly_persistence"][i, k - 1] = clim[m_t] + last_anom
            preds["damped_persistence"][i, k - 1] = clim[m_t] + alphas[k][:, None] * last_anom
            preds["climatology"][i, k - 1] = clim[m_t]
    return origins, truth, preds


def rmse_per_lead(pred: np.ndarray, truth: np.ndarray, valid_origin: np.ndarray, area: np.ndarray):
    """Area-weighted RMSE for each lead, using valid ocean grid cells only."""
    values = []
    for k in range(pred.shape[1]):
        valid = valid_origin[:, None] & np.isfinite(pred[:, k]) & np.isfinite(truth[:, k])
        diff = np.where(valid, pred[:, k] - truth[:, k], 0.0)
        weight = area[None] * valid
        denom = weight.sum()
        values.append(float(np.sqrt((weight * diff * diff).sum() / denom)) if denom > 0 else float("nan"))
    return values