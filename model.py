"""A0/A1 model: convolutional ViT with pointwise or spherical-convolution FFN."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule


def _pad_lon_lat(x: torch.Tensor, padding: int) -> torch.Tensor:
    x = F.pad(x, (padding, padding, 0, 0), mode="circular")
    return F.pad(x, (0, 0, padding, padding), mode="replicate")


class PadConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, groups: int = 1):
        super().__init__()
        self.padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(_pad_lon_lat(x, self.padding))


class SphereConvMLP(nn.Module):
    """Pointwise linear layers with a depthwise 3x3 convolution on the token grid."""

    def __init__(self, dim: int, hidden: int, gh: int, gw: int):
        super().__init__()
        self.gh, self.gw = gh, gw
        self.fc1 = nn.Linear(dim, hidden)
        self.dw = PadConv(hidden, hidden, 3, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        hidden = self.fc1(x)
        grid = hidden.transpose(1, 2).reshape(batch, -1, self.gh, self.gw)
        grid = self.dw(grid).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(hidden + grid))


def real_sh_basis(lat_deg: torch.Tensor, lon_deg: torch.Tensor) -> torch.Tensor:
    """Nine real spherical-harmonic basis functions with degree <= 2."""
    lat = torch.deg2rad(lat_deg)
    lon = torch.deg2rad(lon_deg)
    x = torch.cos(lat) * torch.cos(lon)
    y = torch.cos(lat) * torch.sin(lon)
    z = torch.sin(lat)
    return torch.stack([
        torch.full_like(x, 0.282095),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z,
        0.315392 * (3 * z * z - 1),
        1.092548 * x * z, 0.546274 * (x * x - y * y),
    ])


def sincos_1d(length: int, dim: int, periodic: bool) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32)
    half = dim // 2
    if periodic:
        freq = (torch.arange(half, dtype=torch.float32) + 1) * (2 * math.pi / length)
    else:
        freq = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    angle = position[:, None] * freq[None]
    return torch.cat([angle.sin(), angle.cos()], dim=1)


def sincos_2d(height: int, width: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    lat_code = sincos_1d(height, dim // 2, periodic=False)
    lon_code = sincos_1d(width, dim // 2, periodic=True)
    code = torch.cat([
        lat_code[:, None, :].expand(height, width, -1),
        lon_code[None, :, :].expand(height, width, -1),
    ], dim=-1)
    return code.reshape(height * width, dim)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    """Pre-LN Transformer block with adaLN-Zero and self-attention."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        grid: tuple[int, int] | None = None,
        conv_ffn: bool = False,
    ):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        if conv_ffn:
            assert grid is not None
            self.mlp = SphereConvMLP(dim, hidden, grid[0], grid[1])
        else:
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.bias_scale = nn.Parameter(torch.tensor(1.0))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        shift1, bias1, gate1, shift2, bias2, gate2 = self.ada(condition).chunk(6, dim=-1)
        qkv = self.qkv(modulate(self.norm1(x), bias1, shift1))
        q, k, v = qkv.reshape(batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + gate1[:, None] * self.proj(attn.transpose(1, 2).reshape(batch, tokens, dim))
        x = x + gate2[:, None] * self.mlp(modulate(self.norm2(x), bias2, shift2))
        return x


class SSTTransformer(LightningModule):
    """Shared A0/A1 backbone with 13 fixed static channels and 2D sincos token positions."""

    def __init__(
        self,
        height: int = 160,
        width: int = 360,
        in_months: int = 6,
        leads: int = 3,
        patch: int = 4,
        dim: int = 384,
        depth: int = 12,
        heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        refine_ch: int = 32,
        conv_ffn: bool = False,
        lr: float = 2e-4,
        weight_decay: float = 0.05,
        warmup_steps: int = 1000,
        lat_range: tuple[float, float] = (-80.0, 80.0),
        resolution: float = 1.0,
        clim: torch.Tensor | None = None,
        sigma_anom: torch.Tensor | None = None,
        sigma_delta: torch.Tensor | None = None,
    ):
        super().__init__()
        assert height % patch == 0 and width % patch == 0
        self.height, self.width = height, width
        self.in_months, self.leads = in_months, leads
        self.patch, self.gh, self.gw = patch, height // patch, width // patch
        self.conv_ffn = conv_ffn
        self.lr, self.weight_decay, self.warmup_steps = lr, weight_decay, warmup_steps

        def register_buffer(name, value, shape, fill):
            tensor = torch.as_tensor(value, dtype=torch.float32) if value is not None \
                else torch.full(shape, fill)
            self.register_buffer(name, tensor)

        register_buffer("clim", clim, (12, height, width), 0.0)
        register_buffer("sigma_anom", sigma_anom, (height, width), 1.0)
        register_buffer("sigma_delta", sigma_delta, (leads, height, width), 1.0)

        lats = lat_range[0] + (torch.arange(height) + 0.5) * resolution
        lons = -180.0 + (torch.arange(width) + 0.5) * (360.0 / width)
        lat_grid, lon_grid = torch.meshgrid(lats, lons, indexing="ij")
        static = torch.cat([
            torch.stack([
                torch.sin(torch.deg2rad(lat_grid)), torch.cos(torch.deg2rad(lat_grid)),
                torch.sin(torch.deg2rad(lon_grid)), torch.cos(torch.deg2rad(lon_grid)),
            ]),
            real_sh_basis(lat_grid, lon_grid),
        ])
        self.register_buffer("static", static, persistent=False)
        self.register_buffer("area_w", torch.cos(torch.deg2rad(lat_grid)).clamp_min(0.0), persistent=False)
        pos = sincos_2d(self.gh, self.gw, dim)
        self.register_buffer("pos", pos[None], persistent=False)

        in_channels = 2 * in_months + 2 + leads + static.shape[0]
        self.patch_embed = nn.Conv2d(in_channels, dim, patch, patch)
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.cond = nn.Sequential(nn.Linear(6, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([
            Block(dim, heads, mlp_ratio=mlp_ratio, dropout=dropout,
                  grid=(self.gh, self.gw), conv_ffn=conv_ffn) for _ in range(depth)])
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.unpatch = nn.Linear(dim, patch * patch * refine_ch)
        self.local = PadConv(in_channels, refine_ch, 3)
        self.refine = PadConv(refine_ch, refine_ch, 3)
        self.refine_norm = nn.GroupNorm(1, refine_ch)
        self.head = nn.Conv2d(refine_ch, leads, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _anomalies(self, x: torch.Tensor, month: torch.Tensor):
        steps = torch.arange(x.shape[1], device=x.device)
        months = (month[:, None] - x.shape[1] + steps[None]) % 12
        clim = self.clim[months]
        valid = torch.isfinite(x)
        anom = torch.where(valid, x - clim, torch.zeros_like(x))
        return anom, valid

    def forward(self, x: torch.Tensor, month_last: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        target_month = (month_last + 1) % 12
        anom, valid = self._anomalies(x, target_month)
        clim_leads = self.clim[
            (target_month[:, None] + torch.arange(self.leads, device=x.device)[None]) % 12
        ]
        anom_norm = anom / self.sigma_anom
        angle = 2 * math.pi * target_month.float() / 12
        season = torch.stack([torch.sin(angle), torch.cos(angle)], 1)[:, :, None, None]
        season = season.expand(-1, -1, height, width)
        inputs = torch.cat([
            anom_norm, valid.to(anom_norm.dtype), season,
            clim_leads / 10.0, self.static[None].expand(batch, -1, -1, -1),
        ], dim=1)

        tokens = self.patch_embed(inputs).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos * self.pos_scale
        harmonics = torch.cat([
            torch.stack([torch.sin(k * angle), torch.cos(k * angle)], 1) for k in (1, 2, 3)
        ], dim=1)
        condition = self.cond(harmonics)
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.final_ada(condition).chunk(2, dim=-1)
        tokens = modulate(self.final_norm(tokens), shift, scale)

        p, gh, gw, refine_ch = self.patch, self.gh, self.gw, self.head.in_channels
        features = self.unpatch(tokens).reshape(batch, gh, gw, p, p, refine_ch)
        features = features.permute(0, 5, 1, 3, 2, 4).reshape(batch, refine_ch, height, width)
        features = F.gelu(features + self.local(inputs))
        features = features + self.refine(self.refine_norm(features))
        residual = self.head(F.gelu(features))
        return anom[:, -1][:, None] + residual * self.sigma_delta + clim_leads


A0Transformer = SSTTransformer