"""
piravs_net_v2.train
====================
Single entry point for training PIRAVS-Net on any C-MAPSS subset.

Usage
-----
    python train.py --dataset FD002 --epochs 100 --batch_size 128 --device auto

All random operations (numpy, torch, python random, K-Means, unit shuffling)
are seeded by `train_cfg.seed`.  Re-running with the same seed produces
bit-identical results on a single GPU / MPS / CPU.

Ablation knobs (set via CLI flags or by editing configs.py):
    --no_physics            ⇢ lambda_mono = lambda_thermo = 0
    --no_moe_reg            ⇢ lambda_diversity_*, lambda_load_balance = 0
    --no_routing_sup        ⇢ lambda_routing_sup = 0
    --single_expert         ⇢ n_experts = n_regimes = 1
    --global_norm           ⇢ (not exposed here; edit data.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from configs import DataConfig, LossConfig, ModelConfig, TrainConfig
from trainer import run_experiment


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PIRAVS-Net v2 trainer")
    # Data
    p.add_argument("--dataset", default="FD002",
                   choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--window_size", type=int, default=50)
    p.add_argument("--n_regimes", type=int, default=6)
    p.add_argument("--stride_train", type=int, default=1)
    p.add_argument("--stride_val", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=0)
    # Model
    p.add_argument("--n_virtual", type=int, default=8)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--top_k", type=int, default=0,
                   help="0 = soft routing; 1 = Switch top-1; etc.")
    p.add_argument("--use_recon", action="store_true",
                   help="Enable auxiliary physical-sensor reconstruction loss.")
    # Training
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight_decay", type=float, default=3e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument(
    "--run_name",
    default=None,
    help="Optional explicit run name. If omitted, one is generated from architecture settings.",
)
    # Ablation flags
    p.add_argument("--no_physics", action="store_true")
    p.add_argument("--no_moe_reg", action="store_true")
    p.add_argument("--no_routing_sup", action="store_true")
    p.add_argument("--single_expert", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    # ---- Data ----------------------------------------------------------
    data_cfg = DataConfig(
        dataset_id=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        window_size=args.window_size,
        n_regimes=1 if args.single_expert else args.n_regimes,
        stride_train=args.stride_train,
        stride_val=args.stride_val,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # ---- Model ---------------------------------------------------------
    model_cfg = ModelConfig(
        n_virtual_sensors=args.n_virtual,
        d_model=args.d_model,
        n_layers=args.n_layers,
        top_k=args.top_k,
        use_reconstruction=args.use_recon,
    )

    # ---- Loss ablations ------------------------------------------------
    loss_cfg = LossConfig()
    if args.no_physics:
        loss_cfg.lambda_mono = 0.0
        loss_cfg.lambda_thermo = 0.0
    if args.no_moe_reg:
        loss_cfg.lambda_diversity_batch = 0.0
        loss_cfg.lambda_diversity_sample = 0.0
        loss_cfg.lambda_load_balance = 0.0
        loss_cfg.lambda_consistency = 0.0
    if args.no_routing_sup:
        loss_cfg.lambda_routing_sup = 0.0
    if args.use_recon:
        loss_cfg.lambda_recon = 0.05

    # ---- Training ------------------------------------------------------
    # ---- Training ------------------------------------------------------
    if args.run_name is None:
        run_name = (
            f"{args.dataset}"
            f"_reg{data_cfg.n_regimes}"
            f"_Sv{args.n_virtual}"
            f"_dm{args.d_model}"
            f"_L{args.n_layers}"
            f"_topk{args.top_k}"
            f"_seed{args.seed}"
        )
    else:
        run_name = args.run_name

    checkpoint_dir = str(Path("./checkpoints") / run_name)
    log_dir = str(Path("./logs") / run_name)

    train_cfg = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
    )

    run_experiment(data_cfg, model_cfg, loss_cfg, train_cfg)


if __name__ == "__main__":
    main()
