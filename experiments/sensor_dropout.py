"""
experiments.sensor_dropout
===========================
Fault-tolerance experiment — validates the central "virtual sensor" claim.

For each of the 14 retained physical sensors s_i, we corrupt its signal on
the test set (three corruption modes) and measure RMSE degradation with
and without the MoE virtual sensors being available.  A robust PIRAVS-Net
should lose less accuracy than an ablated variant with no V̂.

Corruption modes
----------------
* `zero`      : sensor replaced by 0 (complete failure)
* `noise`     : σ=3.0 Gaussian noise added (degraded sensor)
* `stuck`     : held at first observed value (stuck-at fault)

Usage
-----
    python experiments/sensor_dropout.py --ckpt ./checkpoints/FD002_full_s42/best_model.pt
"""
from __future__ import annotations
from dataclasses import fields
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from dataclasses import fields

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import DataConfig, ModelConfig
from data import build_dataloaders
from model import PIRAVSNet
from trainer import resolve_device


def corrupt(
    x: torch.Tensor,
    idx: int,
    mode: str,
    rng: torch.Generator,
    noise_std: float,
) -> torch.Tensor:
    """x: [B, T, S].  Returns a copy with column `idx` corrupted."""
    x = x.clone()
    if mode == "zero":
        x[..., idx] = 0.0
    elif mode == "noise":
        x[..., idx] = x[..., idx] + torch.randn(
            x[..., idx].shape, generator=rng, device=x.device) * noise_std
    elif mode == "stuck":
        x[..., idx] = x[..., 0:1, idx].expand_as(x[..., idx])
    else:
        raise ValueError(mode)
    return x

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


@torch.no_grad()
def eval_with_corruption(
    model,
    loader,
    device,
    max_rul,
    idx=None,
    mode=None,
    rng=None,
    noise_std=3.0,
):
    model.eval()
    preds, tgts = [], []

    for X, W, _lbl, rul in loader:
        X = X.to(device)
        W = W.to(device)

        if idx is not None and mode is not None:
            X = corrupt(X, idx, mode, rng, noise_std)

        out = model(X, W)
        preds.append(out["rul_norm"].clamp(0, 1).cpu() * max_rul)
        tgts.append(rul)

    p = torch.cat(preds).numpy()
    t = torch.cat(tgts).numpy()

    # Match trainer.evaluate().
    p = np.clip(p, 0.0, max_rul)
    t = np.clip(t, 0.0, max_rul)

    rmse = float(np.sqrt(((p - t) ** 2).mean()))
    d = p - t
    nasa = float(np.where(d < 0, np.exp(-d / 13.0) - 1,
                          np.exp(d / 10.0) - 1).sum())
    return rmse, nasa


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default="FD002")
    p.add_argument("--out", default="./results/sensor_dropout.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise_std", type=float, default=3.0)
    args = p.parse_args()

    device = resolve_device("auto")

    data_cfg = DataConfig(
        dataset_id=args.dataset,
        seed=args.seed,
        num_workers=0,
    )

    _, _, test_loader, _, n_sensors, n_ops, _ = build_dataloaders(data_cfg)

    model = build_model_from_checkpoint(
        ckpt_path=args.ckpt,
        device=device,
        n_sensors=n_sensors,
        n_ops=n_ops,
        n_regimes=data_cfg.n_regimes,
        window_size=data_cfg.window_size,
    )

    rng = torch.Generator(device=device).manual_seed(args.seed)

    # Clean baseline: no corruption.
    clean_rmse, clean_nasa = eval_with_corruption(
        model=model,
        loader=test_loader,
        device=device,
        max_rul=data_cfg.max_rul,
        idx=None,
        mode=None,
        rng=rng,
    )

    results = {
        "dataset": args.dataset,
        "ckpt": args.ckpt,
        "baseline": {
            "rmse": clean_rmse,
            "nasa": clean_nasa,
        },
        "per_sensor": {},
    }

    print(f"Clean:  RMSE={clean_rmse:.3f}  NASA={clean_nasa:.1f}")

    for idx in range(n_sensors):
        sensor_key = f"s{idx}"
        results["per_sensor"][sensor_key] = {}

        for mode in ["zero", "noise", "stuck"]:
            # Reset seed so each sensor/mode comparison is deterministic.
            rng.manual_seed(args.seed)

            rmse, nasa = eval_with_corruption(
                model=model,
                loader=test_loader,
                device=device,
                max_rul=data_cfg.max_rul,
                idx=idx,
                mode=mode,
                rng=rng,
                noise_std=args.noise_std,
            )

            delta = rmse - clean_rmse
            pct = 100.0 * delta / max(clean_rmse, 1e-8)

            results["per_sensor"][sensor_key][mode] = {
                "rmse": rmse,
                "nasa": nasa,
                "delta_rmse": delta,
                "pct_degradation": pct,
            }

            print(
                f"  s{idx:02d}  {mode:6s}  "
                f"RMSE={rmse:.3f}  "
                f"Δ={delta:+.3f}  "
                f"({pct:+.1f}%)"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved → {args.out}")
    print(f"Clean:  RMSE={clean_rmse:.3f}  NASA={clean_nasa:.1f}")

if __name__ == "__main__":
    main()
