"""
piravs_net_v2.data
===================
Regime-aware preprocessing for the NASA C-MAPSS benchmark.

Pipeline
--------
1.  Load `train_FDxxx.txt`, `test_FDxxx.txt`, `RUL_FDxxx.txt`.
2.  Drop constant / near-constant sensor columns (dataset-dependent).
3.  Clip training RUL at `max_rul` (piece-wise linear degradation model).
4.  **Split by engine unit** (not by row) to prevent temporal leakage.
5.  Fit K-Means on the operational settings `W ∈ ℝ^{N×3}` of the *training*
    split only; assign regime labels and compute per-regime μ_k, σ_k for
    sensor-wise Z-score normalization.
6.  Transform train / val / test with those statistics; keep a copy of the
    *un-normalized* sensor matrix alongside — the thermodynamic proxy needs
    the raw healthy-state values.
7.  Slide fixed-length windows with configurable stride; validation uses a
    sparser stride (`stride_val`) to produce a fairer, less redundant metric.
8.  Return three `DataLoader`s plus the fitted `RegimeClustering` and the
    raw tensors needed by the thermo pre-fit step.

Shapes (per sample)
-------------------
    X_norm [T, S]   regime-Z-scored sensors
    X_raw  [T, S]   un-normalized sensors (for thermo proxy fit only)
    W_norm [T, 3]   globally Z-scored operating conditions
    regime [T]      integer regime label from K-Means
    rul    scalar   target RUL of the last timestep (clipped at max_rul)
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset

from configs import DataConfig


# ═══════════════════════════════════════════════════════════════════════════
# Column utilities
# ═══════════════════════════════════════════════════════════════════════════
def _col_names() -> List[str]:
    return (
        ["unit", "cycle"]
        + [f"op{i}" for i in range(1, 4)]
        + [f"s{i}" for i in range(1, 22)]
    )


# ═══════════════════════════════════════════════════════════════════════════
# Regime clustering — stateful transform
# ═══════════════════════════════════════════════════════════════════════════
class RegimeClustering:
    """
    K-Means clusterer on normalized operational settings, plus per-regime
    Z-score statistics for sensor columns.  After `fit`, both the K-Means
    centroids and the per-regime `(μ_k, σ_k)` are frozen.
    """

    def __init__(self, n_clusters: int, seed: int) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.kmeans = KMeans(
            n_clusters=n_clusters, n_init=10, random_state=seed
        )
        self.regime_stats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.w_mean: np.ndarray | None = None
        self.w_std: np.ndarray | None = None

    def fit(self, W: np.ndarray, X: np.ndarray) -> np.ndarray:
        """
        W : [N, 3]   X : [N, S]
        Returns the regime label for every row in W.
        """
        self.w_mean = W.mean(axis=0)
        self.w_std = W.std(axis=0).clip(min=1e-8)
        W_n = (W - self.w_mean) / self.w_std
        labels = self.kmeans.fit_predict(W_n)

        for k in range(self.n_clusters):
            mask = labels == k
            mu = X[mask].mean(axis=0)
            sigma = X[mask].std(axis=0).clip(min=1e-8)
            self.regime_stats[k] = (mu, sigma)
        return labels

    def transform(
        self, W: np.ndarray, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        X_norm [N, S]   W_norm [N, 3]   labels [N]
        """
        assert self.w_mean is not None, "Call fit() first"
        W_n = ((W - self.w_mean) / self.w_std).astype(np.float32)
        labels = self.kmeans.predict(W_n)
        X_n = np.empty_like(X, dtype=np.float32)
        for k in range(self.n_clusters):
            mask = labels == k
            if mask.any():
                mu, sigma = self.regime_stats[k]
                X_n[mask] = (X[mask] - mu) / sigma
        return X_n, W_n, labels


# ═══════════════════════════════════════════════════════════════════════════
# Raw load + RUL target construction
# ═══════════════════════════════════════════════════════════════════════════
def _load_raw(cfg: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    base = Path(cfg.data_dir)
    cols = _col_names()
    df_tr = pd.read_csv(
        base / f"train_{cfg.dataset_id}.txt", sep=r"\s+", header=None, names=cols
    )
    df_te = pd.read_csv(
        base / f"test_{cfg.dataset_id}.txt", sep=r"\s+", header=None, names=cols
    )
    rul_te = np.loadtxt(base / f"RUL_{cfg.dataset_id}.txt").astype(np.float32)
    return df_tr, df_te, rul_te


def _add_clipped_rul(df: pd.DataFrame, max_rul: float) -> pd.DataFrame:
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=max_rul).astype(np.float32)
    return df


def _pick_sensors(df_train: pd.DataFrame, cfg: DataConfig) -> List[str]:
    """Keep sensors with non-trivial variance. FD001/FD003 use the paper's fixed list."""
    all_sensors = [f"s{i}" for i in range(1, 22)]
    if cfg.dataset_id in ("FD001", "FD003"):
        keep = [i for i in range(21) if i not in cfg.drop_sensor_indices_fd001]
    else:
        col_std = df_train[all_sensors].values.std(axis=0)
        keep = [i for i in range(21) if col_std[i] > 1e-6]
    return [all_sensors[i] for i in keep]


# ═══════════════════════════════════════════════════════════════════════════
# Torch Datasets — one shape for train/val, one for test
# ═══════════════════════════════════════════════════════════════════════════
class WindowDataset(Dataset):
    """Sliding-window dataset used for both train and validation splits."""

    def __init__(
        self,
        X_norm: np.ndarray,
        W_norm: np.ndarray,
        labels: np.ndarray,
        rul: np.ndarray,
        unit_ids: np.ndarray,
        window_size: int,
        stride: int,
        sensor_mask_p: float = 0.0
    ) -> None:
        self.X = X_norm.astype(np.float32)
        self.W = W_norm.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.rul = rul.astype(np.float32)
        self.T = window_size
        self.sensor_mask_p = sensor_mask_p  

        # Build (start, end) index pairs, never crossing engine boundaries.
        self.windows: List[Tuple[int, int]] = []
        for uid in np.unique(unit_ids):
            idx = np.where(unit_ids == uid)[0]
            a, b = idx[0], idx[-1] + 1
            if b - a < window_size:
                continue
            for i in range(a, b - window_size + 1, stride):
                self.windows.append((i, i + window_size))

    def __len__(self) -> int:
        return len(self.windows)

    # def __getitem__(self, idx: int):
    #     s, e = self.windows[idx]
    #     return (
    #         torch.from_numpy(self.X[s:e]),          # [T, S]
    #         torch.from_numpy(self.W[s:e]),          # [T, 3]
    #         torch.from_numpy(self.labels[s:e]),     # [T]
    #         torch.tensor(self.rul[e - 1]),          # scalar
    #     )
    def __getitem__(self, idx):
        s, e = self.windows[idx]
        X = self.X[s:e].copy()              # [T, S]
        
        # Sensor masking augmentation (training only)
        if self.sensor_mask_p > 0 and np.random.rand() < self.sensor_mask_p:
            n_mask = np.random.randint(1, 4)  # mask 1-3 sensors
            mask_idx = np.random.choice(X.shape[1], n_mask, replace=False)
            X[:, mask_idx] = 0.0
        
        return (
            torch.from_numpy(X),
            torch.from_numpy(self.W[s:e]),
            torch.from_numpy(self.labels[s:e]),
            torch.tensor(self.rul[e - 1]),
        )


class TestDataset(Dataset):
    """One window per engine — the last `window_size` cycles before cut-off."""

    def __init__(
        self,
        X_norm: np.ndarray,
        W_norm: np.ndarray,
        labels: np.ndarray,
        unit_ids: np.ndarray,
        rul_gt: np.ndarray,
        window_size: int,
    ) -> None:
        self.samples = []
        for i, uid in enumerate(np.unique(unit_ids)):
            m = unit_ids == uid
            Xu = X_norm[m].astype(np.float32)
            Wu = W_norm[m].astype(np.float32)
            Lu = labels[m].astype(np.int64)
            L = Xu.shape[0]
            if L >= window_size:
                Xw, Ww, Lw = Xu[-window_size:], Wu[-window_size:], Lu[-window_size:]
            else:
                # Front-pad with the first observation (rare for FD002/FD004).
                pad = window_size - L
                Xw = np.vstack([np.tile(Xu[0], (pad, 1)), Xu])
                Ww = np.vstack([np.tile(Wu[0], (pad, 1)), Wu])
                Lw = np.concatenate([np.full(pad, Lu[0]), Lu])
            self.samples.append((
                torch.from_numpy(Xw),
                torch.from_numpy(Ww),
                torch.from_numpy(Lw),
                torch.tensor(float(rul_gt[i])),
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


# ═══════════════════════════════════════════════════════════════════════════
# Master builder
# ═══════════════════════════════════════════════════════════════════════════
def build_dataloaders(
    cfg: DataConfig,
) -> Tuple[
    DataLoader,          # train
    DataLoader,          # val
    DataLoader,          # test
    RegimeClustering,    # fitted clusterer
    int,                 # n_sensors after dropping
    int,                 # n_ops (= 3)
    Dict[str, np.ndarray],  # healthy un-normalized (W_raw, X_raw) for thermo fit
]:
    """
    Build dataloaders for one C-MAPSS subset and return auxiliary tensors
    needed downstream (thermo-proxy pre-fit, shape resolution).
    """
    df_tr, df_te, rul_te = _load_raw(cfg)
    sensor_names = _pick_sensors(df_tr, cfg)
    n_sensors = len(sensor_names)
    op_names = [f"op{i}" for i in range(1, 4)]

    df_tr = _add_clipped_rul(df_tr, cfg.max_rul)

    W_tr = df_tr[op_names].values.astype(np.float32)
    X_tr = df_tr[sensor_names].values.astype(np.float32)
    rul_tr = df_tr["rul"].values
    uid_tr = df_tr["unit"].values

    W_te = df_te[op_names].values.astype(np.float32)
    X_te = df_te[sensor_names].values.astype(np.float32)
    uid_te = df_te["unit"].values

    # Unit-based train/val split (prevents temporal leakage across windows).
    units = np.unique(uid_tr)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(units)
    n_train = int(len(units) * (1.0 - cfg.val_ratio))
    tr_units, val_units = units[:n_train], units[n_train:]
    m_tr = np.isin(uid_tr, tr_units)
    m_val = np.isin(uid_tr, val_units)

    # Fit regime clustering on training units ONLY.
    regime = RegimeClustering(n_clusters=cfg.n_regimes, seed=cfg.seed)
    regime.fit(W_tr[m_tr], X_tr[m_tr])
    X_trn, W_trn, lab_trn = regime.transform(W_tr[m_tr], X_tr[m_tr])
    X_vln, W_vln, lab_vln = regime.transform(W_tr[m_val], X_tr[m_val])
    X_ten, W_ten, lab_ten = regime.transform(W_te, X_te)

    # Build torch datasets.
    train_ds = WindowDataset(
        X_trn, W_trn, lab_trn, rul_tr[m_tr], uid_tr[m_tr],
        cfg.window_size, cfg.stride_train,
        sensor_mask_p=0.0,  
    )
    val_ds = WindowDataset(
        X_vln, W_vln, lab_vln, rul_tr[m_val], uid_tr[m_val],
        cfg.window_size, cfg.stride_val, sensor_mask_p=0.0
    )
    test_ds = TestDataset(
        X_ten, W_ten, lab_ten, uid_te, rul_te, cfg.window_size,
    )

    # Collect un-normalized healthy early-life samples for thermo-proxy fit.
    # Use top `healthy_frac` cycles of each training engine (lowest cycle count
    # ≈ highest RUL ≈ healthiest).  Stored raw-scale — the proxy fits there.
    healthy = {}
    df_tr_units = df_tr[df_tr["unit"].isin(tr_units)]
    healthy_mask_rows: List[np.ndarray] = []
    for uid in tr_units:
        idx = df_tr_units.index[df_tr_units["unit"] == uid].to_numpy()
        n_healthy = max(1, int(len(idx) * 0.2))
        healthy_mask_rows.append(idx[:n_healthy])   # first 20% of cycles per engine
    healthy_idx = np.concatenate(healthy_mask_rows)
    healthy["W_raw"] = df_tr.loc[healthy_idx, op_names].values.astype(np.float32)
    healthy["X_raw"] = df_tr.loc[healthy_idx, sensor_names].values.astype(np.float32)

    def _mk_loader(ds: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        pin_memory = cfg.pin_memory and torch.cuda.is_available()
        persistent_workers = cfg.num_workers > 0

        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
        )

    train_loader = _mk_loader(train_ds, shuffle=True, drop_last=True)
    val_loader = _mk_loader(val_ds, shuffle=False, drop_last=False)
    test_loader = _mk_loader(test_ds, shuffle=False, drop_last=False)

    print(
        f"[Data] {cfg.dataset_id}: {n_sensors} sensors, "
        f"{cfg.n_regimes} regimes"
    )
    print(
        f"[Data] units  train={len(tr_units)}  val={len(val_units)}  "
        f"test={len(np.unique(uid_te))}"
    )
    print(
        f"[Data] windows train={len(train_ds)}  val={len(val_ds)}  "
        f"test={len(test_ds)}"
    )

    return train_loader, val_loader, test_loader, regime, n_sensors, 3, healthy
