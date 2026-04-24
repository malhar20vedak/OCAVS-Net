"""
piravs_net_v2.configs
======================
Single source of truth for data, model, loss, and training configuration.

Design notes
------------
* `DataConfig`  controls the preprocessing pipeline (regime clustering,
  window generation, normalization).
* `ModelConfig` is filled partially at runtime: after `build_dataloaders`
  knows the actual `n_sensors` (FD002/FD004 drop near-constant channels),
  the driver overrides the relevant fields.
* `LossConfig`  centralizes all λ weights and warmup schedules so ablations
  can be run by editing a single dataclass.
* `TrainConfig` holds optimizer / scheduler / checkpointing knobs.

Every config is reproducible: `seed` threads through K-Means, the unit split,
PyTorch's generator, and NumPy / random.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ═══════════════════════════════════════════════════════════════════════════
# Data pipeline
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class DataConfig:
    dataset_id: str = "FD002"               # one of FD001, FD002, FD003, FD004
    data_dir: str = "./data"
    window_size: int = 50                   # T in the paper
    stride_train: int = 1                   # dense windows for training
    stride_val: int = 5                     # sparse windows for validation
    max_rul: float = 125.0                  # piece-wise RUL clipping ceiling
    n_regimes: int = 6                      # K for K-Means (FD002/FD004 → 6)
    val_ratio: float = 0.2
    batch_size: int = 128
    num_workers: int = 4
    pin_memory: bool = True                 # silently ignored on MPS
    seed: int = 42

    # C-MAPSS raw column layout (2 ids + 3 op + 21 sensors)
    op_cols: List[int] = field(default_factory=lambda: [2, 3, 4])
    sensor_cols: List[int] = field(default_factory=lambda: list(range(5, 26)))

    # Sensors that are constant / near-constant on FD001 (paper keeps 14)
    drop_sensor_indices_fd001: List[int] = field(
        default_factory=lambda: [0, 4, 5, 9, 10, 13, 14, 15, 16, 19, 20]
    )


# ═══════════════════════════════════════════════════════════════════════════
# Model architecture
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class ModelConfig:
    # Dimensions resolved at runtime from DataConfig
    n_sensors: int = 21
    n_ops: int = 3
    n_regimes: int = 6
    window_size: int = 50

    # Mixture-of-Experts virtual-sensor generator
    n_experts: int = 6                      # MUST equal n_regimes for supervised routing
    n_virtual_sensors: int = 8              # S_v in the paper
    expert_hidden: int = 64
    expert_bottleneck: int = 32
    expert_dropout: float = 0.1
    gate_hidden: int = 32
    gate_noise_std: float = 0.2             # Gaussian noise on logits during training
    top_k: int = 0                          # 0 → soft routing; >0 → Switch top-k

    # TinyRUL-Transformer
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 256
    tf_dropout: float = 0.2

    # Regression head
    head_hidden: int = 64

    # Thermodynamic proxy (pre-fit MLP on un-normalized healthy data)
    thermo_hidden: int = 32

    # Optional sensor reconstruction auxiliary branch.
    use_reconstruction: bool = False


# ═══════════════════════════════════════════════════════════════════════════
# Loss composition
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class LossConfig:
    # RUL loss (operating on normalized rul ∈ [0, 1])
    asym_early_a: float = 10.0 / 125.0      # rescaled NASA asymmetry
    asym_late_a: float = 13.0 / 125.0
    asym_beta: float = 0.2                  # weight of asymmetric term vs. Huber
    huber_delta: float = 0.05               # 6.25 RUL-steps in raw scale

    # Physics — operate on V̂
    lambda_mono: float = 0.02               # ReLU(∂HI/∂t) hinge
    lambda_thermo: float = 0.0             # ‖V̂ − proxy(W)‖² anchor

    # MoE regularizers
    lambda_diversity_batch: float = 0.01    # −H(mean gate)   (all experts used)
    lambda_diversity_sample: float = 0.002   # +H(per-sample)  (each token commits)
    lambda_load_balance: float = 0.02       # K · Σ f_k · P_k  (Switch-style)
    lambda_consistency: float = 0.001       # expert-output similarity at boundaries

    # New reconstruction loss
    lambda_recon: float = 0.0

    # Supervised routing: CE between gate logits and K-Means regime labels
    lambda_routing_sup: float = 0.10

    # Schedules
    physics_warmup_epochs: int = 10         # linear ramp 0 → 1 over first N epochs
    routing_decay_epochs: int = 8           # stop regime CE once routing is initialized


# ═══════════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class TrainConfig:
    epochs: int = 80
    lr: float = 6e-4
    weight_decay: float = 3e-4
    warmup_epochs: int = 3
    patience: int = 10
    grad_clip: float = 0.5
    device: str = "auto"
    seed: int = 42
    use_amp: bool = False

    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"

    thermo_healthy_frac: float = 0.2
    thermo_fit_epochs: int = 200
    thermo_fit_lr: float = 1e-3
