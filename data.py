"""Data utilities for monthly multi-lead SST forecasting."""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch.utils.data import Dataset


def compute_stats(sst: np.ndarray, start_month: int, n_train: int) -> dict:
    """Compute training-period monthly climatology and anomaly scales."""
    train = sst[:n_train]
    months = (start_month + np.arange(n_train)) % 12
    height, width = sst.shape[1:]
    clim = np.zeros((12, height, width), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for month in range(12):
            selected = train[months == month]
            if len(selected):
                clim[month] = np.nanmean(selected, axis=0)
        clim = np.nan_to_num(clim, nan=0.0)
        anom = train - clim[months]
        sigma_anom = np.nanstd(anom, axis=0)
        sigma_delta = np.nanstd(anom[1:] - anom[:-1], axis=0)
    sigma_anom = np.maximum(np.nan_to_num(sigma_anom, nan=1.0), 0.1).astype(np.float32)
    sigma_delta = np.maximum(np.nan_to_num(sigma_delta, nan=0.5), 0.05).astype(np.float32)
    return {"clim": clim, "sigma_anom": sigma_anom, "sigma_delta": sigma_delta}


def compute_stats_ml(
    sst: np.ndarray,
    start_month: int,
    n_train: int,
    leads: int,
    lat_min: float = -80.0,
    resolution: float = 1.0,
) -> dict:
    """Compute multi-lead statistics used by A0 and the statistical references."""
    stats = compute_stats(sst, start_month, n_train)
    height, _ = sst.shape[1:]
    months = (start_month + np.arange(n_train)) % 12
    anom = sst[:n_train] - stats["clim"][months]
    area = np.cos(np.deg2rad(lat_min + (np.arange(height) + 0.5) * resolution))[:, None]
    sigma_delta, base_mse = [], []
    for k in range(1, leads + 1):
        diff = anom[k:] - anom[:-k]
        scale = np.nanstd(diff, axis=0)
        sigma_delta.append(np.maximum(np.nan_to_num(scale, nan=0.5), 0.05).astype(np.float32))
        valid = np.isfinite(diff)
        weight = valid * area[None]
        base_mse.append(float((np.where(valid, diff, 0.0) ** 2 * weight).sum() / weight.sum()))
    stats["sigma_delta"] = np.stack(sigma_delta)
    stats["base_mse"] = np.asarray(base_mse, dtype=np.float32)
    return stats


class MultiLeadDataset(Dataset):
    """Input window [T, H, W], targets [L, H, W], last-input month, origin index."""

    def __init__(self, sst, start_month, in_months, origin_lo, origin_hi, leads, target_max=None):
        self.sst = sst
        self.start_month = start_month
        self.in_months = in_months
        self.leads = leads
        self.origins = np.arange(max(origin_lo, in_months - 1), origin_hi)
        self.target_max = len(sst) if target_max is None else min(target_max, len(sst))

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        x = torch.from_numpy(np.ascontiguousarray(self.sst[origin - self.in_months + 1:origin + 1])).float()
        y = np.full((self.leads,) + self.sst.shape[1:], np.nan, np.float32)
        for k in range(1, self.leads + 1):
            if origin + k < self.target_max:
                y[k - 1] = self.sst[origin + k]
        month = (self.start_month + origin) % 12
        return x, torch.from_numpy(y), month, origin