"""
experiments.uncertainty
========================
Monte-Carlo Dropout uncertainty quantification and calibration analysis.

For each test engine we run T forward passes with dropout kept ON, producing
a predictive distribution p(RUL | x).  We then report the standard PHM UQ
battery:

    PICP    : Prediction Interval Coverage Probability at 95 %
    MPIW    : Mean Prediction Interval Width (normalised by max_rul)
    NMPIW   : PICP / MPIW trade-off
    CRPS    : Continuous Ranked Probability Score (approximate, MC estimator)
    ECE     : Expected Calibration Error on 10 equal-mass quantile bins

A well-calibrated model has PICP ≈ 0.95, small MPIW, and ECE < 0.05.

Usage
-----
    python experiments/uncertainty.py --ckpt ./checkpoints/FD002_full_s42/best_model.pt
"""
from __future__ import annotations
from dataclasses import fields
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from dataclasses import fields

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import DataConfig, ModelConfig
from data import build_dataloaders
from model import PIRAVSNet
from trainer import resolve_device


@torch.no_grad()
def validation_residual_std(model, loader, device, max_rul) -> float:
    model.eval()
    residuals = []
    for X, W, _lbl, rul in loader:
        X, W = X.to(device), W.to(device)
        pred = model(X, W)["rul_norm"].clamp(0, 1).cpu().numpy() * max_rul
        true = np.clip(rul.numpy(), 0.0, max_rul)
        residuals.append(pred - true)
    residuals = np.concatenate(residuals)
    return float(np.std(residuals, ddof=1))


@torch.no_grad()
def mc_dropout_predict(
    model,
    loader,
    device,
    max_rul,
    T: int = 50,
    route_noise_std: float = 0.20,
    residual_std: float = 0.0,
    seed: int = 42,
):
    """Returns preds [N, T], targets [N]."""
    # Training dropout is disabled for MPS stability, so use stochastic
    # routing noise for MC uncertainty while keeping the rest of the model eval.
    model.eval()
    for m in model.modules():
        if m.__class__.__name__ == "GatingNetwork":
            m.train()
            m.noise_std = max(float(m.noise_std), route_noise_std)

    all_preds, all_tgts = [], []
    for X, W, _lbl, rul in loader:
        X, W = X.to(device), W.to(device)
        sample_preds = []
        for _ in range(T):
            out = model(X, W)
            sample_preds.append(out["rul_norm"].clamp(0, 1).cpu() * max_rul)
        all_preds.append(torch.stack(sample_preds, dim=1))    # [B, T]
        all_tgts.append(rul)
    preds = torch.cat(all_preds).numpy()
    if residual_std > 0.0:
        rng = np.random.default_rng(seed)
        preds = preds + rng.normal(0.0, residual_std, size=preds.shape)
        preds = np.clip(preds, 0.0, max_rul)
    tgts = torch.cat(all_tgts).numpy()
    tgts = np.clip(tgts, 0.0, max_rul)
    return preds, tgts


def build_model_from_checkpoint(
    ckpt_path: str,
    device: torch.device,
    n_sensors: int,
    n_ops: int,
    n_regimes: int,
    window_size: int,
) -> PIRAVSNet:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)

    if not isinstance(state, dict) or "model" not in state:
        raise RuntimeError(
            f"Invalid checkpoint format: {ckpt_path}. "
            "Expected a dict with key 'model'."
        )

    if "model_config" not in state:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} does not contain model_config. "
            "Retrain once with the updated trainer.py."
        )

    valid_fields = {f.name for f in fields(ModelConfig)}
    cfg_dict = {
        k: v for k, v in state["model_config"].items()
        if k in valid_fields
    }

    model_cfg = ModelConfig(**cfg_dict)

    # Force runtime-resolved dataset dimensions.
    model_cfg.n_sensors = n_sensors
    model_cfg.n_ops = n_ops
    model_cfg.n_regimes = n_regimes
    model_cfg.n_experts = n_regimes
    model_cfg.window_size = window_size

    model = PIRAVSNet(model_cfg).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    print(
        "[Experiment] Loaded model from checkpoint config: "
        f"S_v={model_cfg.n_virtual_sensors}, "
        f"d_model={model_cfg.d_model}, "
        f"layers={model_cfg.n_layers}, "
        f"experts={model_cfg.n_experts}"
    )

    return model


def crps_empirical(samples: np.ndarray, y: np.ndarray) -> float:
    """MC estimator of CRPS given predictive samples [N, T] and targets [N]."""
    T = samples.shape[1]
    term1 = np.abs(samples - y[:, None]).mean(axis=1)
    # E|X - X'|  ≈  1/T²  Σ_{i,j} |x_i - x_j|
    diffs = np.abs(samples[:, :, None] - samples[:, None, :]).mean(axis=(1, 2))
    return float((term1 - 0.5 * diffs).mean())


def calibration_metrics(samples, y, max_rul):
    mean = samples.mean(axis=1)
    std  = samples.std(axis=1)
    lo   = np.quantile(samples, 0.025, axis=1)
    hi   = np.quantile(samples, 0.975, axis=1)

    picp   = float(((y >= lo) & (y <= hi)).mean())
    mpiw   = float((hi - lo).mean() / max_rul)
    nmpiw  = picp / max(mpiw, 1e-8)
    crps   = crps_empirical(samples, y)
    rmse   = float(np.sqrt(((mean - y) ** 2).mean()))

    # ECE via 10 equal-mass quantile bins over predicted std
    order = np.argsort(std)
    chunks = np.array_split(order, 10)
    ece = 0.0
    for c in chunks:
        if len(c) == 0:
            continue
        emp_err = np.sqrt(((mean[c] - y[c]) ** 2).mean())
        pred_std = std[c].mean()
        ece += abs(emp_err - pred_std) * len(c) / len(y)
    ece = float(ece / max_rul)

    return {"rmse_mc": rmse, "picp": picp, "mpiw": mpiw,
            "nmpiw": nmpiw, "crps": crps, "ece": ece}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",       required=True)
    p.add_argument("--dataset",    default="FD002")
    p.add_argument("--mc_samples", type=int, default=50)
    p.add_argument("--route_noise_std", type=float, default=0.20)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--out",        default="./results/uncertainty.json")
    args = p.parse_args()

    device = resolve_device("auto")
    data_cfg = DataConfig(dataset_id=args.dataset, seed=args.seed, num_workers=0)

    _, val_loader, test_loader, _, n_sensors, n_ops, _ = build_dataloaders(data_cfg)

    model = build_model_from_checkpoint(
        ckpt_path=args.ckpt,
        device=device,
        n_sensors=n_sensors,
        n_ops=n_ops,
        n_regimes=data_cfg.n_regimes,
        window_size=data_cfg.window_size,
    )

    print(f"Running {args.mc_samples} MC forward passes...")
    residual_std = validation_residual_std(
        model, val_loader, device, data_cfg.max_rul
    )
    print(f"Validation residual std: {residual_std:.3f}")

    samples, tgts = mc_dropout_predict(
        model,
        test_loader,
        device,
        data_cfg.max_rul,
        T=args.mc_samples,
        route_noise_std=args.route_noise_std,
        residual_std=residual_std,
        seed=args.seed,
    )

    metrics = calibration_metrics(samples, tgts, data_cfg.max_rul)
    print("\n=== Uncertainty Metrics ===")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")

    # Save full predictive distribution for plotting
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out.replace(".json", "_samples.npz"),
             samples=samples, targets=tgts)
    with open(args.out, "w") as f:
        json.dump({"ckpt": args.ckpt, "dataset": args.dataset,
                   "mc_samples": args.mc_samples,
                   "route_noise_std": args.route_noise_std,
                   "residual_std": residual_std,
                   "metrics": metrics},
                  f, indent=2)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
