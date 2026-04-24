"""
piravs_net_v2.viz
==================
Publication-quality plots for diagnostics and paper figures.

Updated to the v2 logging schema:

    training_history.json
        history[]:
            epoch, lr, elapsed_s, loss_total,
            l_rul, l_mono, l_thermo, l_div_batch, l_div_sample,
            l_load, l_consist, l_routing,
            w_phys, w_routing, H_batch, H_token,
            val_rmse, val_mae, val_nasa_score
        test_metrics: {rmse, mae, nasa_score}

    gating_data.npz
        regime_ids   [N]      (K-Means label of each window's last step)
        gate_weights [N, K]   (softmax gate at the last step)

Run:
    python viz.py --log_dir ./logs --output_dir ./plots
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


FONT_TITLE = {"fontsize": 14, "fontweight": "bold", "fontfamily": "serif"}
FONT_LABEL = {"fontsize": 11, "fontfamily": "serif"}
FIG_DPI = 150


# ═══════════════════════════════════════════════════════════════════════════
# Gating heatmap
# ═══════════════════════════════════════════════════════════════════════════
def plot_gating_heatmap(
    regime_ids: np.ndarray,
    gate_weights: np.ndarray,
    save_path: str,
) -> str:
    K = gate_weights.shape[1]
    H = np.zeros((K, K), dtype=np.float32)
    for k in range(K):
        m = regime_ids == k
        if m.sum() > 0:
            H[k] = gate_weights[m].mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(H, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    for i in range(K):
        for j in range(K):
            c = "white" if H[i, j] > 0.5 else "black"
            ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, color=c, fontweight="bold")
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels([f"Expert {i}" for i in range(K)], **FONT_LABEL)
    ax.set_yticklabels([f"Regime {i}" for i in range(K)], **FONT_LABEL)
    ax.set_title("Regime × Expert Activation", **FONT_TITLE, pad=12)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("Mean gate weight", **FONT_LABEL)
    fig.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Gating heatmap → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# Training dashboard
# ═══════════════════════════════════════════════════════════════════════════
def plot_training_curves(
    history: List[Dict], save_path: str
) -> str:
    epochs = [h["epoch"] for h in history]

    fig = plt.figure(figsize=(14, 11))
    gs = GridSpec(3, 2, hspace=0.40, wspace=0.30)

    # (a) RUL loss and val RMSE
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, [h["l_rul"] for h in history],
             color="#2563EB", lw=2, label="L_rul (normalized)")
    ax1.set_xlabel("Epoch", **FONT_LABEL)
    ax1.set_ylabel("L_rul", **FONT_LABEL)
    ax1.set_title("(a) RUL loss (normalized scale)", **FONT_TITLE)
    ax1.grid(alpha=0.3)
    ax1.legend(frameon=False)

    ax2 = fig.add_subplot(gs[0, 1])
    rmse = [h.get("val_rmse") for h in history if h.get("val_rmse") is not None]
    ax2.plot(epochs[:len(rmse)], rmse, color="#059669", lw=2, marker="o", ms=3)
    ax2.set_xlabel("Epoch", **FONT_LABEL)
    ax2.set_ylabel("RMSE", **FONT_LABEL)
    ax2.set_title("(b) Validation RMSE", **FONT_TITLE)
    ax2.grid(alpha=0.3)
    if rmse:
        k = int(np.argmin(rmse))
        ax2.axhline(rmse[k], color="gray", linestyle=":", alpha=0.5)
        ax2.annotate(f"best: {rmse[k]:.2f}",
                     xy=(k, rmse[k]), xytext=(k + 3, rmse[k] + 1),
                     arrowprops=dict(arrowstyle="->", color="gray"),
                     fontsize=9, color="gray")

    # (c) Physics sub-losses
    ax3 = fig.add_subplot(gs[1, 0])
    for key, clr, label in [
        ("l_mono",    "#7C3AED", "Monotonicity"),
        ("l_thermo",  "#EA580C", "Thermodynamic"),
        ("l_consist", "#0891B2", "Consistency"),
    ]:
        ax3.plot(epochs, [h.get(key, 0) for h in history], lw=1.5,
                 color=clr, label=label)
    ax3.set_xlabel("Epoch", **FONT_LABEL)
    ax3.set_ylabel("Loss", **FONT_LABEL)
    ax3.set_title("(c) Physics sub-losses", **FONT_TITLE)
    ax3.legend(frameon=False, fontsize=9)
    ax3.grid(alpha=0.3)

    # (d) MoE regularizers
    ax4 = fig.add_subplot(gs[1, 1])
    for key, clr, label in [
        ("l_div_batch",  "#DB2777", "Div batch (−H)"),
        ("l_div_sample", "#0EA5E9", "Div sample (+H)"),
        ("l_load",       "#65A30D", "Load balance"),
        ("l_routing",    "#F59E0B", "Routing CE"),
    ]:
        ax4.plot(epochs, [h.get(key, 0) for h in history], lw=1.5,
                 color=clr, label=label)
    ax4.set_xlabel("Epoch", **FONT_LABEL)
    ax4.set_ylabel("Loss / CE", **FONT_LABEL)
    ax4.set_title("(d) MoE regularizers", **FONT_TITLE)
    ax4.legend(frameon=False, fontsize=9, ncol=2)
    ax4.grid(alpha=0.3)

    # (e) Gate entropies (diagnose collapse)
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(epochs, [h.get("H_batch", 0) for h in history],
             lw=2, color="#10B981", label="H(batch-mean)")
    ax5.plot(epochs, [h.get("H_token", 0) for h in history],
             lw=2, color="#9333EA", label="H(per-token, mean)")
    ax5.axhline(np.log(6), color="gray", linestyle="--", alpha=0.5,
                label="log K  (uniform)")
    ax5.set_xlabel("Epoch", **FONT_LABEL)
    ax5.set_ylabel("Entropy (nats)", **FONT_LABEL)
    ax5.set_title("(e) Gate entropies", **FONT_TITLE)
    ax5.legend(frameon=False, fontsize=9)
    ax5.grid(alpha=0.3)

    # (f) LR schedule + warmup weights
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(epochs, [h.get("lr", 0) for h in history], color="#DB2777", lw=2)
    ax6.set_yscale("log")
    ax6.set_xlabel("Epoch", **FONT_LABEL)
    ax6.set_ylabel("LR  (log)", color="#DB2777", **FONT_LABEL)
    ax6b = ax6.twinx()
    ax6b.plot(epochs, [h.get("w_phys", 0) for h in history],
              color="#3B82F6", lw=1.5, linestyle="--", label="w_physics")
    ax6b.plot(epochs, [h.get("w_routing", 0) for h in history],
              color="#F59E0B", lw=1.5, linestyle=":", label="w_routing")
    ax6b.set_ylabel("Schedule weight", **FONT_LABEL)
    ax6b.legend(frameon=False, fontsize=9)
    ax6.set_title("(f) LR + loss schedules", **FONT_TITLE)
    ax6.grid(alpha=0.3)

    fig.suptitle("PIRAVS-Net v2 Training Dashboard", fontsize=16,
                 fontweight="bold", fontfamily="serif", y=0.995)
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Training curves → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# Regime distribution
# ═══════════════════════════════════════════════════════════════════════════
def plot_regime_distribution(
    regime_ids: np.ndarray, gate_weights: np.ndarray, save_path: str
) -> str:
    K = gate_weights.shape[1]
    counts = np.bincount(regime_ids, minlength=K)
    dominant = gate_weights.argmax(axis=1)
    accuracy = [
        float((dominant[regime_ids == k] == k).mean())
        if (regime_ids == k).sum() > 0 else 0.0
        for k in range(K)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars = ax1.bar(range(K), counts, color="#3B82F6", edgecolor="white")
    ax1.set_xlabel("Regime", **FONT_LABEL)
    ax1.set_ylabel("Sample count", **FONT_LABEL)
    ax1.set_title("Regime cluster sizes", **FONT_TITLE)
    ax1.set_xticks(range(K))
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(counts) * 0.02,
                 str(c), ha="center", fontsize=9)

    bars2 = ax2.bar(range(K), accuracy, color="#10B981", edgecolor="white")
    ax2.set_xlabel("Regime", **FONT_LABEL)
    ax2.set_ylabel("Routing accuracy", **FONT_LABEL)
    ax2.set_title("Expert-regime alignment", **FONT_TITLE)
    ax2.set_xticks(range(K))
    ax2.set_ylim(0, 1.1)
    ax2.axhline(1 / K, color="red", linestyle="--", alpha=0.5, label="random")
    ax2.legend(frameon=False)
    for b, a in zip(bars2, accuracy):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                 f"{a:.1%}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Regime distribution → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# Expert radar
# ═══════════════════════════════════════════════════════════════════════════
def plot_expert_radar(
    gate_weights: np.ndarray, regime_ids: np.ndarray, save_path: str
) -> str:
    K = gate_weights.shape[1]
    angles = np.linspace(0, 2 * np.pi, K, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    cmap = matplotlib.colormaps.get_cmap("tab10")
    for e in range(K):
        vals = []
        for r in range(K):
            m = regime_ids == r
            vals.append(float(gate_weights[m, e].mean()) if m.sum() > 0 else 0.0)
        vals += vals[:1]
        ax.plot(angles, vals, color=cmap(e), lw=2, label=f"Expert {e}")
        ax.fill(angles, vals, color=cmap(e), alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"Regime {k}" for k in range(K)], fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Expert specialisation radar", **FONT_TITLE, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
              frameon=False, fontsize=9)
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Expert radar → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════════════════════════
def generate_all(log_dir: str, out_dir: str) -> List[str]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths: List[str] = []

    hist_p = Path(log_dir) / "training_history.json"
    if hist_p.exists():
        with open(hist_p) as f:
            data = json.load(f)
        history = data.get("history", [])
        if history:
            paths.append(plot_training_curves(
                history, str(Path(out_dir) / "training_curves.png")
            ))

    gate_p = Path(log_dir) / "gating_data.npz"
    if gate_p.exists():
        gd = np.load(gate_p)
        rid, gw = gd["regime_ids"], gd["gate_weights"]
        paths.append(plot_gating_heatmap(
            rid, gw, str(Path(out_dir) / "gating_heatmap.png")
        ))
        paths.append(plot_regime_distribution(
            rid, gw, str(Path(out_dir) / "regime_distribution.png")
        ))
        paths.append(plot_expert_radar(
            gw, rid, str(Path(out_dir) / "expert_radar.png")
        ))

    return paths


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default="./logs")
    p.add_argument("--output_dir", default="./plots")
    args = p.parse_args()
    generate_all(args.log_dir, args.output_dir)
