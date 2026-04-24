"""
experiments.run_ablations
==========================
Full ablation matrix for PIRAVS-Net v2.

Runs:  {FD002, FD004} × {full, no_physics, no_moe_reg, no_routing_sup, single_expert}
       × 5 seeds  =  50 runs.

Each result is written to  results/ablations/<dataset>_<ablation>_<seed>.json
so `aggregate_results.py` can build the paper tables.

Usage
-----
    python experiments/run_ablations.py                 # all datasets × all ablations × all seeds
    python experiments/run_ablations.py --dataset FD002 # restrict
    python experiments/run_ablations.py --quick         # 2 seeds, 40 epochs (smoke)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import DataConfig, LossConfig, ModelConfig, TrainConfig
from trainer import run_experiment


ABLATIONS = {
    "full":             {},
    "no_physics":       {"lambda_mono": 0.0, "lambda_thermo": 0.0},
    "no_moe_reg":       {"lambda_diversity_batch": 0.0,
                         "lambda_diversity_sample": 0.0,
                         "lambda_load_balance": 0.0,
                         "lambda_consistency": 0.0},
    "no_routing_sup":   {"lambda_routing_sup": 0.0},
    "single_expert":    {"_single_expert": True},   # handled specially below
}


def build_configs(dataset: str, ablation: str, seed: int, epochs: int):
    data_cfg  = DataConfig(dataset_id=dataset, seed=seed, n_regimes=6)
    model_cfg = ModelConfig()
    loss_cfg  = LossConfig()
    train_cfg = TrainConfig(epochs=epochs, seed=seed, patience=15)

    overrides = ABLATIONS[ablation]
    if overrides.get("_single_expert"):
        data_cfg.n_regimes = 1
        model_cfg.n_experts = 1
    else:
        for k, v in overrides.items():
            setattr(loss_cfg, k, v)

    # Per-experiment output dirs so checkpoints don't clobber each other
    tag = f"{dataset}_{ablation}_s{seed}"
    train_cfg.checkpoint_dir = f"./checkpoints/{tag}"
    train_cfg.log_dir        = f"./logs/{tag}"
    return data_cfg, model_cfg, loss_cfg, train_cfg, tag


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",  nargs="+", default=["FD002", "FD004"])
    p.add_argument("--ablation", nargs="+", default=list(ABLATIONS.keys()))
    p.add_argument("--seeds",    nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs",   type=int, default=100)
    p.add_argument("--quick",    action="store_true")
    p.add_argument("--out_dir",  default="./results/ablations")
    args = p.parse_args()

    if args.quick:
        args.seeds = args.seeds[:2]
        args.epochs = 40

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    total = len(args.dataset) * len(args.ablation) * len(args.seeds)
    idx = 0
    t0 = time.time()

    for ds in args.dataset:
        for abl in args.ablation:
            for sd in args.seeds:
                idx += 1
                tag  = f"{ds}_{abl}_s{sd}"
                out  = Path(args.out_dir) / f"{tag}.json"
                if out.exists():
                    print(f"[{idx:02d}/{total}] SKIP {tag} (exists)")
                    continue

                print(f"\n[{idx:02d}/{total}] ▶ {tag}  "
                      f"(elapsed {(time.time()-t0)/60:.1f} min)")
                dcfg, mcfg, lcfg, tcfg, _ = build_configs(
                    ds, abl, sd, args.epochs)

                try:
                    result = run_experiment(dcfg, mcfg, lcfg, tcfg)
                except Exception as e:
                    print(f"   ✗ FAILED: {e}")
                    result = {"error": str(e)}

                record = {
                    "tag":      tag,
                    "dataset":  ds,
                    "ablation": abl,
                    "seed":     sd,
                    "result":   result,
                }
                with open(out, "w") as f:
                    json.dump(record, f, indent=2, default=str)
                print(f"   ✓ saved → {out}")

    print(f"\nDone. Total wall-clock {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
