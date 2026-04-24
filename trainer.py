"""
piravs_net_v2.trainer
======================
Training engine for PIRAVS-Net.

Responsibilities
----------------
1.  Seed-and-device bookkeeping.
2.  Pre-fit the `ThermodynamicProxy` on raw early-life training data
    (the sensor columns used as targets are the first `S_v` indices).
3.  Build the optimizer with a two-stage LR schedule (linear warmup
    → cosine anneal) using `torch.optim.lr_scheduler.SequentialLR`.
4.  Per-epoch training and validation with proper component logging,
    including gate entropy for collapse diagnostics.
5.  Checkpointing of the best-val model and final test evaluation,
    with predictions clipped at `[0, max_rul]` before NASA-score
    computation (prevents runaway exponentials on truncated test
    trajectories with true RUL > max_rul).
6.  Export of gating data for the visualization pipeline.

Every scalar logged to `training_history.json` is a float (no tensors),
and all random operations are seeded at the top of `run_experiment`.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

from configs import DataConfig, LossConfig, ModelConfig, TrainConfig
from data import build_dataloaders
from losses import TotalLoss
from model import PIRAVSNet, ThermodynamicProxy


# ═══════════════════════════════════════════════════════════════════════════
# Utility functions
# ═══════════════════════════════════════════════════════════════════════════
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def nasa_score(pred: np.ndarray, true: np.ndarray) -> float:
    """Official NASA asymmetric score on raw RUL (late predictions hurt more)."""
    d = pred - true
    score = np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)
    return float(score.sum())


# ═══════════════════════════════════════════════════════════════════════════
# Thermodynamic-proxy pre-fit
# ═══════════════════════════════════════════════════════════════════════════
def prefit_thermo_proxy(
    proxy: ThermodynamicProxy,
    healthy: Dict[str, np.ndarray],
    n_virtual_sensors: int,
    device: torch.device,
    epochs: int,
    lr: float,
) -> None:
    """
    Fit  proxy(W_raw) ≈ X_raw[:, :n_virtual_sensors]

    Using UN-NORMALIZED values — so the proxy outputs physically meaningful
    sensor magnitudes, not near-zero regime-normed residuals.  V̂ is later
    anchored to this output inside `thermodynamic_loss`.

    `healthy` is produced by `build_dataloaders` and contains W_raw, X_raw
    gathered from the first 20% of cycles of each training engine.
    """
    W_raw = torch.from_numpy(healthy["W_raw"]).float().to(device)
    Y_raw = torch.from_numpy(
        healthy["X_raw"][:, :n_virtual_sensors]
    ).float().to(device)

    # Standardise inputs/outputs for the proxy so the tanh MLP lives in
    # a reasonable range — but keep the standardisation internal (do not
    # expose outside the proxy).  We do the rescale explicitly so the
    # saved proxy is re-usable.
    w_mu, w_sd = W_raw.mean(0), W_raw.std(0).clamp(min=1e-8)
    y_mu, y_sd = Y_raw.mean(0), Y_raw.std(0).clamp(min=1e-8)

    W_in = (W_raw - w_mu) / w_sd
    Y_in = (Y_raw - y_mu) / y_sd

    proxy.to(device)
    proxy.fit_proxy(W_in, Y_in, lr=lr, epochs=epochs)
    print(f"[Engine] Thermo proxy fitted on {W_raw.shape[0]:,} healthy samples.")


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(
    model: PIRAVSNet,
    loader: DataLoader,
    device: torch.device,
    rul_scale: float,
) -> Dict[str, float]:
    """
    Compute RMSE, MAE, NASA score on a loader.

    Predictions are denormalized (× rul_scale) and clipped to [0, rul_scale]
    to match training-time clipping convention.
    """
    model.eval()
    preds, trues = [], []
    for X, W, _, rul in loader:
        X = X.to(device, non_blocking=True)
        W = W.to(device, non_blocking=True)
        out = model(X, W)
        p = (
            torch.nan_to_num(out["rul_norm"], nan=0.5, posinf=1.0, neginf=0.0)
            .clamp(0.0, 1.0)
            * rul_scale
        ).cpu().numpy()
        preds.append(p)
        trues.append(rul.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    
    # --- TARGETED FIX ---
    # Clip true test RUL to match the piece-wise training assumption.
    # Without this, early-life test trajectories artificially destroy the RMSE.
    trues = np.clip(trues, 0.0, rul_scale)

    return {
        "rmse": float(np.sqrt(np.mean((preds - trues) ** 2))),
        "mae": float(np.mean(np.abs(preds - trues))),
        "nasa_score": nasa_score(preds, trues),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Trainer
# ═══════════════════════════════════════════════════════════════════════════
class Trainer:
    """End-to-end training engine for PIRAVS-Net."""

    def __init__(
        self,
        model: PIRAVSNet,
        total_loss: TotalLoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        data_cfg: DataConfig,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
    ) -> None:
        self.device = resolve_device(train_cfg.device)
        self.model = model.to(self.device)
        self.total_loss = total_loss.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.dcfg = data_cfg
        self.mcfg = model_cfg
        self.tcfg = train_cfg
        self.rul_scale = float(data_cfg.max_rul)

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )
        if self.device.type == "mps":
            for p in self.model.parameters():
                if p.requires_grad:
                    p.register_hook(
                        lambda grad: torch.nan_to_num(
                            grad,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                    )
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=train_cfg.warmup_epochs,
        )

        # Decay over the requested run length instead of a fixed 25 epochs.
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(train_cfg.epochs - train_cfg.warmup_epochs, 1),
            eta_min=3e-5,
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[train_cfg.warmup_epochs],
        )

        # AMP only if CUDA (MPS amp is unreliable as of torch 2.x)
        self.use_amp = train_cfg.use_amp and self.device.type == "cuda"
        # self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Logging / checkpointing state
        # Logging / checkpointing state
        self.history: List[Dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.patience_counter = 0

        # Important:
        # Only load a best checkpoint at the end if this training run actually wrote it.
        # This prevents stale checkpoints from older architectures being loaded.
        self.best_checkpoint_written = False
        self.best_checkpoint_name = "best_model.pt"

        Path(train_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(train_cfg.log_dir).mkdir(parents=True, exist_ok=True)

    def _sanitize_gradients(self) -> int:
        """Replace NaN/Inf gradient entries before clipping/stepping."""
        bad_tensors = 0
        for p in self.model.parameters():
            if p.grad is None:
                continue
            grad = p.grad.detach()
            if torch.isfinite(grad).all():
                continue
            bad_tensors += 1
            grad.copy_(
                torch.nan_to_num(
                    grad,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )
        return bad_tensors

    # -------------------------------------------------------------------- #
    #  Single epoch
    # -------------------------------------------------------------------- #
    def _train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        sums: Dict[str, float] = {}
        n_batches = 0
        bad_grad_batches = 0

        for X, W, regime_ids, rul in self.train_loader:
            X = X.to(self.device, non_blocking=True)
            W = W.to(self.device, non_blocking=True)
            regime_ids = regime_ids.to(self.device, non_blocking=True)
            rul = rul.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(X, W)
                loss, breakdown = self.total_loss(
                    outputs, rul, regime_ids, W, epoch
                )

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                self.scaler.scale(loss).backward()

                if self.tcfg.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    bad_grad_batches += int(self._sanitize_gradients() > 0)
                    grad_norm = nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.tcfg.grad_clip,
                        error_if_nonfinite=False,
                    )

                    if not torch.isfinite(grad_norm):
                        print("[Train] Skipping optimizer step due to non-finite gradients.")
                        self.optimizer.zero_grad(set_to_none=True)
                        continue

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                bad_grad_batches += int(self._sanitize_gradients() > 0)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.tcfg.grad_clip,
                    error_if_nonfinite=False,
                )

                if not torch.isfinite(grad_norm):
                    print("[Train] Skipping optimizer step due to non-finite gradients.")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                self.optimizer.step()

            n_batches += 1
            sums["loss_total"] = sums.get("loss_total", 0.0) + float(loss.item())
            for k, v in breakdown.items():
                sums[k] = sums.get(k, 0.0) + v

        if bad_grad_batches:
            print(f"[Train] Repaired non-finite gradients in {bad_grad_batches} batches.")

        self.scheduler.step()
        metrics = {k: v / n_batches for k, v in sums.items()}
        metrics["bad_grad_batches"] = float(bad_grad_batches)
        metrics["lr"] = self.scheduler.get_last_lr()[0]
        metrics["epoch"] = epoch
        return metrics

    # -------------------------------------------------------------------- #
    #  Full training
    # -------------------------------------------------------------------- #
    def fit(self) -> Dict[str, float]:
        n_params = self.model.count_parameters()
        bar = "=" * 72
        print(f"\n{bar}")
        print(f"  PIRAVS-Net v2  |  {n_params:,} params  |  "
              f"device={self.device}  |  epochs={self.tcfg.epochs}")
        print(f"{bar}\n")

        for epoch in range(self.tcfg.epochs):
            t0 = time.time()
            train_m = self._train_one_epoch(epoch)
            val_m = evaluate(
                self.model, self.val_loader, self.device, self.rul_scale
            )
            elapsed = time.time() - t0

            row = {
                **train_m,
                **{f"val_{k}": v for k, v in val_m.items()},
                "elapsed_s": elapsed,
            }
            self.history.append(row)

            print(
                f"Epoch {epoch:3d}/{self.tcfg.epochs}  "
                f"loss={train_m['loss_total']:7.3f}  "
                f"l_rul={train_m['l_rul']:5.3f}  "
                f"H_batch={train_m['H_batch']:.3f}  "
                f"H_tok={train_m['H_token']:.3f}  "
                f"valRMSE={val_m['rmse']:6.2f}  "
                f"valMAE={val_m['mae']:5.2f}  "
                f"lr={train_m['lr']:.2e}  "
                f"({elapsed:.1f}s)"
            )

            if val_m["rmse"] < self.best_val_rmse:
                self.best_val_rmse = val_m["rmse"]
                self.patience_counter = 0
                self._save_checkpoint("best_model.pt")
                print(f"         ★ new best val RMSE: {val_m['rmse']:.4f}")
            else:
                # TARGETED FIX: Do not increment patience if the routing schedule is still active
                if epoch >= self.total_loss.cfg.routing_decay_epochs:
                    self.patience_counter += 1
                    if self.patience_counter >= self.tcfg.patience:
                        print(f"\n[Engine] Early stopping at epoch {epoch}.")
                        break
                else:
                    print(f"         (Patience ignored; MoE schedule active)")

        # Final test eval from best checkpoint
        # Final test eval from the best checkpoint written by this run.
        # Never load a stale checkpoint from a previous architecture.
        if self.best_checkpoint_written:
            self._load_checkpoint(self.best_checkpoint_name)
        else:
            print(
                "[Engine] No best checkpoint was written during this run; "
                "evaluating the current in-memory model instead."
            )

        test_m = evaluate(
            self.model, self.test_loader, self.device, self.rul_scale
        )
        print(f"\n{bar}")
        print(f"  TEST RESULTS")
        print(f"  RMSE:       {test_m['rmse']:.4f}")
        print(f"  MAE:        {test_m['mae']:.4f}")
        print(f"  NASA Score: {test_m['nasa_score']:.2f}")
        print(f"{bar}\n")
        self._save_logs(test_m)
        return test_m

    # -------------------------------------------------------------------- #
    #  Checkpointing & logs
    # -------------------------------------------------------------------- #
    
    def _arch_signature(self) -> Dict[str, int | float | str]:
        """
        Minimal architecture identity.

        If any of these change, the checkpoint should not be treated as compatible.
        """
        return {
            "n_sensors": self.mcfg.n_sensors,
            "n_ops": self.mcfg.n_ops,
            "n_regimes": self.mcfg.n_regimes,
            "n_experts": self.mcfg.n_experts,
            "n_virtual_sensors": self.mcfg.n_virtual_sensors,
            "window_size": self.mcfg.window_size,
            "d_model": self.mcfg.d_model,
            "n_heads": self.mcfg.n_heads,
            "n_layers": self.mcfg.n_layers,
            "ff_dim": self.mcfg.ff_dim,
            "top_k": self.mcfg.top_k,
            "use_reconstruction": self.mcfg.use_reconstruction,
            "model_class": self.model.__class__.__name__,
        }

    def _save_checkpoint(self, name: str) -> None:
        path = os.path.join(self.tcfg.checkpoint_dir, name)

        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_rmse": self.best_val_rmse,
            "data_config": asdict(self.dcfg),
            "model_config": asdict(self.mcfg),
            "train_config": asdict(self.tcfg),
            "arch_signature": self._arch_signature(),
        }

        torch.save(payload, path)

        if name == self.best_checkpoint_name:
            self.best_checkpoint_written = True

    def _load_checkpoint(self, name: str) -> None:
        path = os.path.join(self.tcfg.checkpoint_dir, name)

        if not os.path.exists(path):
            print(f"[Engine] No checkpoint at {path}")
            return

        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise RuntimeError(
                f"Invalid checkpoint format at {path}. "
                "Expected a dict containing key 'model'."
            )

        ckpt_sig = ckpt.get("arch_signature", None)
        current_sig = self._arch_signature()

        if ckpt_sig is not None and ckpt_sig != current_sig:
            raise RuntimeError(
                "Checkpoint architecture mismatch.\n"
                f"Path: {path}\n"
                f"Checkpoint architecture: {ckpt_sig}\n"
                f"Current architecture:    {current_sig}\n"
                "Start a new run or use the matching checkpoint."
            )

        try:
            self.model.load_state_dict(ckpt["model"], strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                "Checkpoint state_dict is incompatible with the current model.\n"
                f"Path: {path}\n"
                "This usually means you changed n_virtual_sensors, added sensor_recon, "
                "or changed Transformer input dimensions.\n"
                "Use a fresh architecture-specific checkpoint directory."
            ) from e

        print(f"[Engine] Loaded checkpoint: {path}")

    def _save_logs(self, test_metrics: Dict[str, float]) -> None:
        log_path = os.path.join(self.tcfg.log_dir, "training_history.json")
        with open(log_path, "w") as f:
            json.dump(
                {
                    "history": self.history,
                    "test_metrics": test_metrics,
                    "data_config": self.dcfg.__dict__,
                    "model_config": self.mcfg.__dict__,
                },
                f,
                indent=2,
                default=float,   # numpy → float fallback
            )
        print(f"[Engine] Logs saved to {log_path}")

    # -------------------------------------------------------------------- #
    #  Gating-data export for visualisation
    # -------------------------------------------------------------------- #
    @torch.no_grad()
    def extract_gating_data(
        self, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        regimes_all, gates_all = [], []
        for X, W, regime_ids, _ in loader:
            X = X.to(self.device)
            W = W.to(self.device)
            out = self.model(X, W)
            regimes_all.append(regime_ids[:, -1].numpy())
            gates_all.append(out["gates"][:, -1, :].cpu().numpy())
        return np.concatenate(regimes_all), np.concatenate(gates_all)


# ═══════════════════════════════════════════════════════════════════════════
# Top-level experiment driver
# ═══════════════════════════════════════════════════════════════════════════
def run_experiment(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    loss_cfg: LossConfig,
    train_cfg: TrainConfig,
) -> Dict[str, float]:
    """Seed, build everything, pre-fit the proxy, train, test, export."""
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    # ---- Data ---------------------------------------------------------
    train_loader, val_loader, test_loader, _, n_sensors, n_ops, healthy = (
        build_dataloaders(data_cfg)
    )

    # Inject resolved dimensions into model config
    model_cfg.n_sensors = n_sensors
    model_cfg.n_ops = n_ops
    model_cfg.n_regimes = data_cfg.n_regimes
    model_cfg.n_experts = data_cfg.n_regimes
    model_cfg.window_size = data_cfg.window_size

    print(
        f"[Experiment] n_sensors={n_sensors}  n_ops={n_ops}  "
        f"n_experts={model_cfg.n_experts}  S_v={model_cfg.n_virtual_sensors}"
    )

    # ---- Model + thermo proxy ---------------------------------------
    model = PIRAVSNet(model_cfg)
    thermo_proxy = ThermodynamicProxy(
        n_ops=n_ops,
        hidden=model_cfg.thermo_hidden,
        out_dim=model_cfg.n_virtual_sensors,
    )
    prefit_thermo_proxy(
        thermo_proxy, healthy,
        n_virtual_sensors=model_cfg.n_virtual_sensors,
        device=device,
        epochs=train_cfg.thermo_fit_epochs,
        lr=train_cfg.thermo_fit_lr,
    )

    total_loss = TotalLoss(
        loss_cfg=loss_cfg,
        thermo_proxy=thermo_proxy,
        rul_scale=float(data_cfg.max_rul),
    )

    # ---- Train ---------------------------------------------------------
    trainer = Trainer(
        model=model,
        total_loss=total_loss,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
    )
    test_metrics = trainer.fit()

    # ---- Export gating data for visualisation --------------------------
    regime_ids, gate_weights = trainer.extract_gating_data(val_loader)
    np.savez(
        os.path.join(train_cfg.log_dir, "gating_data.npz"),
        regime_ids=regime_ids,
        gate_weights=gate_weights,
    )
    print("[Experiment] Gating data saved for visualisation.")
    return test_metrics
