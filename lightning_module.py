"""Lightning module, EMA callback, and training/validation logic for A1 (and A0)."""
from __future__ import annotations

import math

import numpy as np
import torch
from lightning import LightningModule
from lightning.pytorch.callbacks import Callback

from model import A0Transformer


class EMA(Callback):
    """Exponential moving average of trainable parameters."""

    def __init__(self, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.num_updates = 0

    def _parameters(self, module):
        return {name: p for name, p in module.named_parameters() if p.requires_grad}

    def on_fit_start(self, trainer, pl_module):
        self.shadow = {name: p.detach().clone() for name, p in self._parameters(pl_module).items()}

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for name, param in self._parameters(pl_module).items():
            self.shadow[name].mul_(decay).add_(param.detach(), alpha=1 - decay)

    @torch.no_grad()
    def _swap_in(self, pl_module):
        self.backup = {}
        for name, param in self._parameters(pl_module).items():
            self.backup[name] = param.detach().clone()
            param.copy_(self.shadow[name])

    @torch.no_grad()
    def _swap_out(self, pl_module):
        for name, param in self._parameters(pl_module).items():
            param.copy_(self.backup[name])
        self.backup = {}

    @staticmethod
    def _fitting(trainer):
        from lightning.pytorch.trainer.states import TrainerFn
        return trainer.state.fn == TrainerFn.FITTING

    def on_validation_start(self, trainer, pl_module):
        if self.shadow and self._fitting(trainer):
            self._swap_in(pl_module)

    def on_validation_end(self, trainer, pl_module):
        if self.backup:
            self._swap_out(pl_module)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        state = checkpoint["state_dict"]
        for name, value in self.shadow.items():
            if name in state:
                state[name] = value.detach().cpu().clone()

    def state_dict(self):
        return {"shadow": {k: v.cpu() for k, v in self.shadow.items()}, "n": self.num_updates}

    def load_state_dict(self, state):
        self.shadow = state["shadow"]
        self.num_updates = state["n"]


class SSTMultiLead(A0Transformer):
    """Multi-lead A1/A0 model with normalized anomaly-residual loss and metrics."""

    def __init__(
        self,
        leads: int = 3,
        base_mse=None,
        lead_disp: str = "fixed",
        **kwargs,
    ):
        super().__init__(leads=leads, **kwargs)
        self.register_buffer("lead_w", torch.ones(leads), persistent=False)
        base = torch.as_tensor(base_mse, dtype=torch.float32) if base_mse is not None else torch.ones(leads)
        self.register_buffer("base_mse", base)
        self.register_buffer("lead_mult", torch.arange(1, leads + 1, dtype=torch.float32))
        self._reset_eval()

    def _weighted_squared_error(self, pred: torch.Tensor, target: torch.Tensor):
        valid = torch.isfinite(target) & torch.isfinite(pred)
        target = torch.where(valid, target, torch.zeros_like(target))
        pred = torch.where(valid, pred, torch.zeros_like(pred))
        error2 = (pred - target) ** 2 * valid
        weight = self.area_w.to(pred.dtype)[None].expand_as(pred) * valid
        return (weight * error2).sum(), weight.sum(), error2.sum(), valid.sum()

    def _loss(self, pred: torch.Tensor, target: torch.Tensor):
        mses = []
        for k in range(self.leads):
            se, weight_sum, _, _ = self._weighted_squared_error(pred[:, k], target[:, k])
            mses.append(se / weight_sum.clamp_min(1e-6))
        mses = torch.stack(mses)
        loss = (self.lead_w * mses / self.base_mse).sum() / self.lead_w.sum()
        return loss, mses

    def training_step(self, batch, _):
        x, target, month, origin = batch
        pred = self(x, month).float()
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Non-finite model output")
        loss, mses = self._loss(pred, target)
        batch_size = x.shape[0]
        self.log("train_rel", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        for k in range(self.leads):
            self.log(f"train_rmse_l{k + 1}", mses[k].sqrt(), on_step=False, on_epoch=True,
                     batch_size=batch_size)
        return loss

    def _reset_eval(self):
        leads = getattr(self, "leads", 1)
        self._acc = {name: [torch.zeros(4, dtype=torch.float64) for _ in range(leads)]
                     for name in ("model", "persistence", "anom_persistence", "climatology")}

    def validation_step(self, batch, _):
        x, target, month, origin = batch
        target_month = (month + 1) % 12
        pred = self(x, month).float()
        anom, valid = self._anomalies(x, target_month)
        clim_leads = self.clim[
            (target_month[:, None] + torch.arange(self.leads, device=x.device)[None]) % 12
        ]
        valid_origin = valid[:, -1]
        candidates = {
            "model": pred,
            "persistence": x[:, -1][:, None].expand(-1, self.leads, -1, -1),
            "anom_persistence": anom[:, -1][:, None] + clim_leads,
            "climatology": clim_leads,
        }
        for name, candidate in candidates.items():
            for k in range(self.leads):
                pred_k = candidate[:, k]
                if name != "model":
                    pred_k = torch.where(valid_origin, pred_k, torch.full_like(pred_k, float("nan")))
                values = torch.stack(list(self._weighted_squared_error(pred_k, target[:, k])))
                self._acc[name][k] += values.double().cpu()

    def on_validation_epoch_end(self):
        relative, mean_rmse = [], []
        for name, accum in self._acc.items():
            for k, values in enumerate(accum):
                rmse = (values[0] / values[1].clamp_min(1e-9)).sqrt().float()
                self.log(f"val_rmse_area/{name}/lead{k + 1}", rmse)
                self.log(f"val_rmse_plain/{name}/lead{k + 1}",
                         (values[2] / values[3].clamp_min(1)).sqrt().float())
        for k in range(self.leads):
            model_rmse = (self._acc["model"][k][0] / self._acc["model"][k][1].clamp_min(1e-9)).sqrt()
            base_rmse = (
                self._acc["anom_persistence"][k][0]
                / self._acc["anom_persistence"][k][1].clamp_min(1e-9)
            ).sqrt()
            relative.append(model_rmse / base_rmse)
            mean_rmse.append(model_rmse)
        self.log("val_rel", torch.stack(relative).mean().float())
        self.log("val_rmse", torch.stack(mean_rmse).mean().float())

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            (no_decay if param.ndim <= 1 else decay).append(param)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=self.lr, betas=(0.9, 0.95))
        total_steps = max(int(self.trainer.estimated_stepping_batches), 1)
        warmup = min(self.warmup_steps, total_steps // 10 + 1)

        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(total_steps - warmup, 1)
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}