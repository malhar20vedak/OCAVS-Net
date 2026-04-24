"""
experiments.expert_analysis
============================
Two deliverables that make or break the "regime-adaptive" claim:

1. Expert-Regime Confusion Matrix
   For every test window, record (gate_argmax, regime_label). Normalise rows
   → if the MoE is specialised, the matrix is close to a permutation of I_K.

2. Virtual-Sensor Interpretability
   For each of S_v virtual channels:
     - monotonicity  M(v) = |#(Δv>0) - #(Δv<0)| / (L-1)
     - trendability  T(v) = |corr(v, cycle_index)|
     - prognosability P(v) = std of final-value / std of full trajectory
       (Coble & Hines, 2009, common PHM metric)
   Also plots raw V̂ trajectories for K random test engines.

Usage
-----
    python experiments/expert_analysis.py --ckpt ./checkpoints/FD002_full_s42/best_model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import DataConfig, ModelConfig
from data import build_dataloaders
from model import PIRAVSNet
from trainer import resolve_device


@torch.no_grad()
def collect_gate_and_vhat(model, loader, device):
    model.eval()
    gates, regimes, vhats = [], [], []
    for X, W, lbl, _rul in loader:
        X, W = X.to(device), W.to(device)
        out = model(X, W)
        gates.append(out["gates"].cpu())       # [B, T, K]
        vhats.append(out["V_hat"].cpu())       # [B, T, S_v]
        regimes.append(lbl)                    # [B, T]
    return (torch.cat(gates).numpy(),
            torch.cat(vhats).numpy(),
            torch.cat(regimes).numpy())


def expert_regime_matrix(gates, regimes, K):
    """Returns [K_regime, K_expert] row-normalized confusion."""
    assigned = gates.argmax(axis=-1)           # [N, T]
    mat = np.zeros((K, K), dtype=np.float64)
    for r in range(K):
        mask = regimes == r
        if not mask.any():
            continue
        for e in range(K):
            mat[r, e] = ((assigned == e) & mask).sum()
    row_sum = mat.sum(axis=1, keepdims=True).clip(min=1)
    return mat / row_sum


def hi_metrics(trajectory: np.ndarray) -> dict:
    """trajectory [L]. Returns M, T, P."""
    L = len(trajectory)
    if L < 3:
        return {"mono": 0.0, "trend": 0.0, "progn": 0.0}
    diffs = np.diff(trajectory)
    mono = abs((diffs > 0).sum() - (diffs < 0).sum()) / (L - 1)
    trend = abs(np.corrcoef(trajectory, np.arange(L))[0, 1])
    if np.isnan(trend):
        trend = 0.0
    progn = abs(trajectory[-1] - trajectory[0]) / max(trajectory.std(), 1e-8)
    return {"mono": float(mono), "trend": float(trend),
            "progn": float(min(progn, 5.0))}   # clip extreme values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",     required=True)
    p.add_argument("--dataset",  default="FD002")
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--out",      default="./results/expert_analysis.json")
    args = p.parse_args()

    device   = resolve_device("auto")
    data_cfg = DataConfig(dataset_id=args.dataset, seed=args.seed, num_workers=0)
    _, _, test_loader, _, n_sensors, _, _ = build_dataloaders(data_cfg)

    model_cfg = ModelConfig(n_sensors=n_sensors)
    K = model_cfg.n_experts
    model = PIRAVSNet(model_cfg).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)

    gates, vhats, regimes = collect_gate_and_vhat(model, test_loader, device)

    # 1) Expert-regime confusion
    conf = expert_regime_matrix(gates, regimes, K)
    diag_strength = float(np.trace(conf) / K)
    print("\n=== Expert-Regime Confusion (row-normalised) ===")
    print("             " + "  ".join([f"E{k}" for k in range(K)]))
    for r in range(K):
        print(f"  Regime{r}  " + "  ".join([f"{conf[r,e]:.2f}" for e in range(K)]))
    print(f"\nMean diagonal (1.0 = perfect specialisation): {diag_strength:.3f}")

    # 2) V̂ health-index metrics — averaged over all test trajectories
    S_v = vhats.shape[-1]
    hi_per_channel = {f"v{j}": {"mono": [], "trend": [], "progn": []}
                      for j in range(S_v)}
    for n in range(vhats.shape[0]):
        for j in range(S_v):
            m = hi_metrics(vhats[n, :, j])
            hi_per_channel[f"v{j}"]["mono"].append(m["mono"])
            hi_per_channel[f"v{j}"]["trend"].append(m["trend"])
            hi_per_channel[f"v{j}"]["progn"].append(m["progn"])

    print("\n=== Virtual-Sensor Health-Index Metrics (mean over test set) ===")
    print(f"  {'channel':8s}  {'monotonicity':>12s}  {'trendability':>12s}  {'prognosability':>14s}")
    hi_summary = {}
    for j in range(S_v):
        mu = {k: float(np.mean(v)) for k, v in hi_per_channel[f"v{j}"].items()}
        hi_summary[f"v{j}"] = mu
        print(f"  v{j:<7d}  {mu['mono']:>12.3f}  {mu['trend']:>12.3f}  {mu['progn']:>14.3f}")

    # Save for plotting
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out.replace(".json", "_tensors.npz"),
             gates=gates, vhats=vhats, regimes=regimes, confusion=conf)
    with open(args.out, "w") as f:
        json.dump({"ckpt": args.ckpt, "dataset": args.dataset,
                   "confusion": conf.tolist(),
                   "diag_strength": diag_strength,
                   "hi_metrics": hi_summary}, f, indent=2)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
