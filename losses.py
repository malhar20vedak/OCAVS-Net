"""
piravs_net_v2.losses
=====================
Composed loss module for PIRAVS-Net.

All physics and MoE regularizers are implemented here, plus the top-level
`TotalLoss` that linearly combines them with time-varying weights (warm-up
for physics, decay for routing supervision).

Numerical stability
-------------------
*  Log terms add `EPS = 1e-8` before taking `.log()`.
*  `gates.clamp(min=EPS)` guards against zero probabilities under heavy
   top-k masking.
*  The NASA-asymmetric component uses `exp((pred - true) / a)` on
   *normalized* RUL (∈ [0, 1]); the exponent therefore never exceeds ~8,
   eliminating the 20,000-scale initial loss seen in the original run.

Gradient flow recap
-------------------
    L_RUL             → Transformer → [X̃ ‖ V̂ ‖ W]  → experts & gate
    L_mono, L_thermo  → V̂ directly  → experts & gate
    L_div, L_load     → gates only  → gate
    L_consist         → expert_outs + gates → both
    L_routing         → gate_logits → gate (strong supervised push)

The supervised routing loss carries the heaviest weight early and linearly
decays to zero by `routing_decay_epochs` — we want the router initialised
to match K-Means regimes, then allowed to drift toward whatever routing
minimises the downstream RUL loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import LossConfig, ModelConfig
from model import ThermodynamicProxy


EPS = 1e-8


# ═══════════════════════════════════════════════════════════════════════════
# RUL loss:  Huber + asymmetric NASA penalty, on NORMALIZED rul ∈ [0, 1]
# ═══════════════════════════════════════════════════════════════════════════
class RULLoss(nn.Module):
    """
    L_RUL = Huber_δ(pred_norm, true_norm)
          + β · mean( asym(pred_norm − true_norm) )

    where
        asym(d) = exp(−d / a_early) − 1    if d < 0    (early, safe)
                = exp( d / a_late ) − 1    if d ≥ 0    (late, dangerous)

    Operating on normalized RUL keeps |d| ≤ 1, so the exponent is bounded
    by 1/a_late ≈ 10, eliminating the warm-up blow-up.
    """

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.huber = nn.HuberLoss(delta=cfg.huber_delta)

    # def forward(
    #     self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    # ) -> torch.Tensor:
    #     d = pred_norm - target_norm
    #     early = (d < 0).float()
    #     late = 1.0 - early
    #     asym = (
    #         early * (torch.exp(-d / self.cfg.asym_early_a) - 1)
    #         + late * (torch.exp(d / self.cfg.asym_late_a) - 1)
    #     ).mean()
    #     return self.huber(pred_norm, target_norm) + self.cfg.asym_beta * asym

    def forward(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
    ) -> torch.Tensor:
        """
        Safe scalar RUL loss.

        Keep this stable even if future code paths use scalar rul_norm.
        """
        pred_norm = torch.nan_to_num(
            pred_norm,
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        target_norm = torch.nan_to_num(
            target_norm,
            nan=1.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        return self.huber(pred_norm, target_norm)


# ═══════════════════════════════════════════════════════════════════════════
# Physics losses on V̂
# ═══════════════════════════════════════════════════════════════════════════
def monotonicity_loss(V_hat: torch.Tensor) -> torch.Tensor:
    """
    L_mono = mean( ReLU( ∂HI/∂t ) )

    HI is defined as the mean over virtual-sensor channels.  We want HI to
    decrease over time (degradation), so positive derivatives are penalized.
    """
    HI = V_hat.mean(dim=-1)                             # [B, T]
    dHI = HI[:, 1:] - HI[:, :-1]                        # [B, T-1]
    return F.relu(dHI).mean()


def thermodynamic_loss(
    V_hat: torch.Tensor,
    W: torch.Tensor,
    proxy: ThermodynamicProxy,
) -> torch.Tensor:
    """
    L_thermo = MSE( V̂, proxy(W) )

    The proxy has been pre-fit on *raw* healthy sensors and returns values
    in a physically meaningful range; this anchors V̂ against regime-
    dependent baselines without collapsing it to zero.
    """
    with torch.no_grad():
        target = proxy(W)                               # [B, T, S_v]
    return F.mse_loss(V_hat, target)

def masked_sensor_reconstruction_loss(
    X_rec: torch.Tensor,
    X_clean: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Reconstruction loss only on intentionally masked physical sensors.

    X_rec   : [B, T, S]
    X_clean : [B, T, S]
    mask    : [B, T, S] bool, True where the sensor was hidden
    """
    # Avoid boolean advanced indexing here. On MPS, indexing with an expanded
    # boolean mask can produce unstable reductions; a dense masked reduction is
    # equivalent and keeps the gradient path simple.
    X_rec = torch.nan_to_num(X_rec, nan=0.0, posinf=10.0, neginf=-10.0).clamp(
        -10.0, 10.0
    )
    X_clean = torch.nan_to_num(
        X_clean, nan=0.0, posinf=10.0, neginf=-10.0
    ).clamp(-10.0, 10.0)

    mask_f = mask.to(dtype=X_rec.dtype).contiguous()
    diff = (X_rec - X_clean).abs().clamp_max(10.0)
    beta = 1.0
    loss = torch.where(
        diff < beta,
        0.5 * diff.pow(2) / beta,
        diff - 0.5 * beta,
    )

    denom = mask_f.sum().clamp_min(1.0)
    return (loss * mask_f).sum() / denom
# ═══════════════════════════════════════════════════════════════════════════
# Physics losses on V̂ (Differential Fatigue - Paris' Law Prior)
# ═══════════════════════════════════════════════════════════════════════════
# def differential_fatigue_loss(V_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#     Forces the virtual sensors to map to a physical Damage Index (D).
#     Under Paris' Law, physical degradation is strictly monotonic and accelerating.
    
#     Returns:
#         l_vel: Penalizes negative first derivatives (engine "healing")
#         l_acc: Penalizes negative second derivatives (degradation decelerating)
#     """
#     # Treat the mean of the virtual sensors as the overarching Damage Index (D)
#     # We want D to strictly increase over time.
#     D = V_hat.mean(dim=-1)                               # [B, T]
    
#     # 1st Derivative (Velocity of Damage)
#     dD = D[:, 1:] - D[:, :-1]                            # [B, T-1]
#     # Penalize negative velocity (health improving)
#     l_vel = F.relu(-dD).mean()
    
#     # 2nd Derivative (Acceleration of Damage)
#     ddD = dD[:, 1:] - dD[:, :-1]                         # [B, T-2]
#     # Penalize negative acceleration (damage rate slowing down)
#     l_acc = F.relu(-ddD).mean()
    
#     return l_vel, l_acc



# ═══════════════════════════════════════════════════════════════════════════
# MoE regularizers
# ═══════════════════════════════════════════════════════════════════════════
def diversity_loss_batch(gates: torch.Tensor) -> torch.Tensor:
    """
    Batch-level diversity loss.

    Minimizing this maximizes entropy of mean expert usage.
    NaN-safe version.
    """
    K = gates.shape[-1]

    gates = torch.nan_to_num(
        gates,
        nan=1.0 / K,
        posinf=1.0 / K,
        neginf=1.0 / K,
    )

    gates = gates.clamp_min(EPS)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(EPS)

    g_bar = gates.mean(dim=(0, 1))
    g_bar = g_bar.clamp_min(EPS)
    g_bar = g_bar / g_bar.sum().clamp_min(EPS)

    entropy = -(g_bar * g_bar.log()).sum()

    # Minimize negative entropy.
    return -entropy             # −H


def diversity_loss_sample(gates: torch.Tensor) -> torch.Tensor:
    """
    Per-token entropy loss.

    Minimizing this sharpens each routing distribution.
    NaN-safe version.
    """
    K = gates.shape[-1]

    gates = torch.nan_to_num(
        gates,
        nan=1.0 / K,
        posinf=1.0 / K,
        neginf=1.0 / K,
    )

    gates = gates.clamp_min(EPS)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(EPS)

    H_per_token = -(gates * gates.log()).sum(dim=-1)

    return H_per_token.mean()


def switch_load_balance(gates: torch.Tensor) -> torch.Tensor:
    """
    Switch-Transformer-style load-balance loss.

    NaN-safe version.
    """
    B, T, K = gates.shape

    gates = torch.nan_to_num(
        gates,
        nan=1.0 / K,
        posinf=1.0 / K,
        neginf=1.0 / K,
    )

    gates = gates.clamp_min(EPS)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(EPS)

    P = gates.mean(dim=(0, 1))  # [K]

    hard = F.one_hot(gates.argmax(dim=-1), num_classes=K).float()

    # Straight-through estimator:
    # forward = hard, backward = gates
    ste = hard + (gates - gates.detach())
    f = ste.mean(dim=(0, 1))

    loss = K * (f * P).sum()

    return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)


def consistency_loss(
    expert_outs: torch.Tensor,
    gates: torch.Tensor,
) -> torch.Tensor:
    """
    Smooth regime-boundary behavior by encouraging experts that co-fire
    to produce similar outputs.

    NaN-safe version.
    """
    K = expert_outs.shape[0]

    gates = torch.nan_to_num(
        gates,
        nan=1.0 / K,
        posinf=1.0 / K,
        neginf=1.0 / K,
    )

    gates = gates.clamp_min(EPS)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(EPS)

    expert_outs = torch.nan_to_num(
        expert_outs,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # Per-expert usage direction in gating-history space.
    g = gates.permute(2, 0, 1).flatten(1)  # [K, B*T]
    g = F.normalize(g, p=2, dim=1, eps=EPS)

    sim = g @ g.t()
    sim = sim - torch.eye(K, device=g.device, dtype=g.dtype)

    e = expert_outs.flatten(1)  # [K, B*T*S_v]
    sq = (e.unsqueeze(0) - e.unsqueeze(1)).pow(2).mean(dim=-1)

    ut = torch.triu(torch.ones_like(sim), diagonal=1)

    loss = (sim * sq * ut).sum() / max(K * (K - 1) / 2, 1)

    return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)


def routing_supervision_loss(
    gate_logits: torch.Tensor,
    regime_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-entropy between gate logits and K-Means regime labels.

    NaN-safe version.
    """
    B, T, K = gate_logits.shape

    gate_logits = torch.nan_to_num(
        gate_logits,
        nan=0.0,
        posinf=30.0,
        neginf=-30.0,
    ).clamp(-30.0, 30.0)

    regime_ids = regime_ids.long().clamp(0, K - 1)

    return F.cross_entropy(
        gate_logits.reshape(B * T, K),
        regime_ids.reshape(B * T),
    )

# ═══════════════════════════════════════════════════════════════════════════
# Diagnostic: gate entropy (batch-mean H and per-token H)
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def gate_entropies(gates: torch.Tensor) -> Tuple[float, float]:
    """
    Return (H_batch, H_per_token_mean) for logging.

    NaN-safe version.
    """
    K = gates.shape[-1]

    gates = torch.nan_to_num(
        gates,
        nan=1.0 / K,
        posinf=1.0 / K,
        neginf=1.0 / K,
    )

    gates = gates.clamp_min(EPS)
    gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(EPS)

    g_bar = gates.mean(dim=(0, 1))
    g_bar = g_bar.clamp_min(EPS)
    g_bar = g_bar / g_bar.sum().clamp_min(EPS)

    H_batch = float(-(g_bar * g_bar.log()).sum().item())
    H_token = float((-(gates * gates.log()).sum(dim=-1)).mean().item())

    return H_batch, H_token


# ═══════════════════════════════════════════════════════════════════════════
# Composed total loss — applies schedules
# ═══════════════════════════════════════════════════════════════════════════
# class TotalLoss(nn.Module):
#     """
#     Assembles the full objective and applies epoch-dependent schedules:

#       * Physics (mono + thermo) weight ramps linearly 0 → 1 over
#         `physics_warmup_epochs`.
#       * Routing-supervision weight ramps linearly 1 → 0 over
#         `routing_decay_epochs`.
#       * All other weights are constant throughout training.

#     Returns `(total_loss, breakdown_dict)` where `breakdown_dict` contains
#     detached scalar values of each component for logging.
#     """

#     def __init__(
#         self,
#         loss_cfg: LossConfig,
#         thermo_proxy: ThermodynamicProxy,
#         rul_scale: float,
#     ) -> None:
#         super().__init__()
#         self.cfg = loss_cfg
#         self.thermo = thermo_proxy
#         self.rul_scale = rul_scale
#         self.rul_loss = RULLoss(loss_cfg)

#     # ---- Schedules ---------------------------------------------------------
#     def _physics_weight(self, epoch: int) -> float:
#         return min(1.0, epoch / max(self.cfg.physics_warmup_epochs, 1))

#     def _routing_weight(self, epoch: int) -> float:
#         return max(0.0, 1.0 - epoch / max(self.cfg.routing_decay_epochs, 1))

#     # ---- Forward -----------------------------------------------------------
#     def forward(
#         self,
#         outputs: Dict[str, torch.Tensor],
#         rul_target: torch.Tensor,       # [B]  raw RUL (unclipped at test, clipped at train)
#         regime_ids: torch.Tensor,       # [B, T]
#         W: torch.Tensor,                # [B, T, n_ops]  (normalized)
#         epoch: int,
#     ) -> Tuple[torch.Tensor, Dict[str, float]]:
#         rul_pred = outputs["rul_norm"]
#         V_hat = outputs["V_hat"]
#         gates = outputs["gates"]
#         logits = outputs["logits"]
#         expert_outs = outputs["expert_outs"]

#         # ---- RUL (normalized) ----------------------------------------------
#         target_norm = rul_target / self.rul_scale
#         l_rul = self.rul_loss(rul_pred, target_norm)

#         # ---- Physics -------------------------------------------------------
#         ## ---- Physics (Differential Fatigue) --------------------------------
#         l_vel, l_acc = differential_fatigue_loss(V_hat)
#         l_mono = l_vel  # Map velocity to the existing mono weight
#         l_thermo = l_acc # Map acceleration to the existing thermo weight
#         w_phys = self._physics_weight(epoch)

#         # ---- MoE regularizers ---------------------------------------------
#         l_div_b = diversity_loss_batch(gates)
#         l_div_s = diversity_loss_sample(gates)
#         l_load = switch_load_balance(gates)
#         l_consist = consistency_loss(expert_outs, gates)

#         # ---- Supervised routing -------------------------------------------
#         l_routing = routing_supervision_loss(logits, regime_ids)
#         w_routing = self._routing_weight(epoch)

#         # ---- Weighted sum --------------------------------------------------
#         total = (
#             l_rul
#             + w_phys * (self.cfg.lambda_mono * l_mono
#                         + self.cfg.lambda_thermo * l_thermo)
#             + self.cfg.lambda_diversity_batch * l_div_b
#             + self.cfg.lambda_diversity_sample * l_div_s
#             + self.cfg.lambda_load_balance * l_load
#             + self.cfg.lambda_consistency * l_consist
#             + w_routing * self.cfg.lambda_routing_sup * l_routing
#         )

#         # ---- Diagnostics ---------------------------------------------------
#         H_batch, H_token = gate_entropies(gates)
#         breakdown: Dict[str, float] = {
#             "l_rul":        float(l_rul.item()),
#             "l_mono":       float(l_mono.item()),
#             "l_thermo":     float(l_thermo.item()),
#             "l_div_batch":  float(l_div_b.item()),
#             "l_div_sample": float(l_div_s.item()),
#             "l_load":       float(l_load.item()),
#             "l_consist":    float(l_consist.item()),
#             "l_routing":    float(l_routing.item()),
#             "w_phys":       float(w_phys),
#             "w_routing":    float(w_routing),
#             "H_batch":      H_batch,
#             "H_token":      H_token,
#         }
#         return total, breakdown

class TotalLoss(nn.Module):
    """
    Assembles the full objective and applies epoch-dependent schedules:

      * Physics (mono + thermo) weight ramps linearly 0 → 1 over
        `physics_warmup_epochs`.
      * Routing-supervision weight ramps linearly 1 → 0 over
        `routing_decay_epochs`.
      * All other weights are constant throughout training.

    Returns `(total_loss, breakdown_dict)` where `breakdown_dict` contains
    detached scalar values of each component for logging.
    """

    def __init__(
        self,
        loss_cfg: LossConfig,
        thermo_proxy: ThermodynamicProxy,
        rul_scale: float,
    ) -> None:
        super().__init__()
        self.cfg = loss_cfg
        self.thermo = thermo_proxy
        self.rul_scale = rul_scale
        self.rul_loss = RULLoss(loss_cfg)

    # ---- Schedules ---------------------------------------------------------
    def _physics_weight(self, epoch: int) -> float:
        return min(1.0, epoch / max(self.cfg.physics_warmup_epochs, 1))

    def _routing_weight(self, epoch: int) -> float:
        # Do not fully remove routing supervision.
        # Keep a weak regime prior throughout training.
        floor = 0.05
        decay = max(0.0, 1.0 - epoch / max(self.cfg.routing_decay_epochs, 1))
        return floor + (1.0 - floor) * decay

    def _weighted_rul_sequence_loss(
        self,
        pred_norm_seq: torch.Tensor,
        target_norm_seq: torch.Tensor,
    ) -> torch.Tensor:
        """
        Numerically stable sequence RUL loss.

        Important:
        - Do NOT use exponential NASA-style penalties during training.
        - NASA score is extremely sensitive and can explode early.
        - Use final-timestep-heavy SmoothL1 for stable optimization.
        """
        B, T = pred_norm_seq.shape

        pred_norm_seq = torch.nan_to_num(
            pred_norm_seq,
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        target_norm_seq = torch.nan_to_num(
            target_norm_seq,
            nan=1.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        loss = F.smooth_l1_loss(
            pred_norm_seq,
            target_norm_seq,
            beta=self.cfg.huber_delta,
            reduction="none",
        )

        # Final timestep matters most because evaluation uses final prediction.
        weights = torch.linspace(
            0.25,
            1.0,
            T,
            device=pred_norm_seq.device,
            dtype=pred_norm_seq.dtype,
        )
        weights[-1] = 2.0
        weights = weights.unsqueeze(0)

        return (loss * weights).sum() / (weights.sum() * B)


    # ---- Forward -----------------------------------------------------------
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        rul_target: torch.Tensor,       # [B]  raw RUL (last step)
        regime_ids: torch.Tensor,       # [B, T]
        W: torch.Tensor,                # [B, T, n_ops]  (normalized)
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        
        # Grab the full sequence prediction [B, T] instead of just the scalar
        rul_pred_seq = outputs["rul_norm_seq"]
        V_hat = outputs["V_hat"]
        gates = outputs["gates"]
        logits = outputs["logits"]
        expert_outs = outputs["expert_outs"]

        # ---- Dense Sequence Target Construction --------------------------
        # If the last step has RUL = Y, step t has RUL = Y + (T - 1 - t)
        B, T = rul_pred_seq.shape
        steps = torch.arange(T - 1, -1, -1, device=rul_target.device).float()
        
        # Broadcast to [B, T]
        target_seq = rul_target.unsqueeze(1) + steps.unsqueeze(0)
        
        # Apply the piece-wise linear clipping to the whole sequence
        target_seq = torch.clamp(target_seq, max=self.rul_scale)
        target_norm_seq = target_seq / self.rul_scale

        # Compute loss over the ENTIRE sequence
        l_rul = self._weighted_rul_sequence_loss(rul_pred_seq, target_norm_seq)

        # ---- Physics (Differential Fatigue) --------------------------------
        # l_vel, l_acc = differential_fatigue_loss(V_hat)
        # l_mono = l_vel  # Map velocity to the existing mono weight
        # l_thermo = l_acc # Map acceleration to the existing thermo weight
        # w_phys = self._physics_weight(epoch)

        # ---- Physics -------------------------------------------------------
        l_mono = monotonicity_loss(V_hat)

        if self.cfg.lambda_thermo > 0.0:
            l_thermo = thermodynamic_loss(V_hat, W, self.thermo)
        else:
            l_thermo = V_hat.new_zeros(())

        w_phys = self._physics_weight(epoch)


        # ---- MoE regularizers ---------------------------------------------
        l_div_b = diversity_loss_batch(gates)
        l_div_s = diversity_loss_sample(gates)
        l_load = switch_load_balance(gates)
        l_consist = consistency_loss(expert_outs, gates)

        if self.cfg.lambda_recon > 0.0 and "X_rec" in outputs:
            l_recon = masked_sensor_reconstruction_loss(
                outputs["X_rec"],
                outputs["X_clean"],
                outputs["sensor_drop_mask"],
            )
        else:
            l_recon = V_hat.new_zeros(())

        # ---- Supervised routing -------------------------------------------
        l_routing = routing_supervision_loss(logits, regime_ids)
        w_routing = self._routing_weight(epoch)

        # ---- Weighted sum --------------------------------------------------
        total = (
            l_rul
            + (self.cfg.lambda_recon * l_recon if self.cfg.lambda_recon > 0.0 else 0.0)
            + w_phys * (
                self.cfg.lambda_mono * l_mono
                + self.cfg.lambda_thermo * l_thermo
            )
            + self.cfg.lambda_diversity_batch * l_div_b
            + self.cfg.lambda_diversity_sample * l_div_s
            + self.cfg.lambda_load_balance * l_load
            + self.cfg.lambda_consistency * l_consist
            + w_routing * self.cfg.lambda_routing_sup * l_routing
        )

        # ---- Diagnostics ---------------------------------------------------
        H_batch, H_token = gate_entropies(gates)
        if not torch.isfinite(total):
            print("[Loss] Non-finite total loss detected.")
            print(f"  l_rul     = {float(l_rul.detach().cpu())}")
            print(f"  l_recon   = {float(l_recon.detach().cpu())}")
            print(f"  l_mono    = {float(l_mono.detach().cpu())}")
            print(f"  l_thermo  = {float(l_thermo.detach().cpu())}")
            print(f"  l_div_b   = {float(l_div_b.detach().cpu())}")
            print(f"  l_div_s   = {float(l_div_s.detach().cpu())}")
            print(f"  l_load    = {float(l_load.detach().cpu())}")
            print(f"  l_consist = {float(l_consist.detach().cpu())}")
            print(f"  l_routing = {float(l_routing.detach().cpu())}")

            # Return a safe zero connected to the graph to avoid crashing
            # backward while still preventing a corrupt optimizer update.
            total = sum(
                torch.nan_to_num(
                    component,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ) * 0.0
                for component in (
                    l_rul,
                    l_recon,
                    l_mono,
                    l_thermo,
                    l_div_b,
                    l_div_s,
                    l_load,
                    l_consist,
                    l_routing,
                )
            )
        breakdown: Dict[str, float] = {
            "l_rul":        float(l_rul.item()),
            "l_mono":       float(l_mono.item()),
            "l_thermo":     float(l_thermo.item()),
            "l_div_batch":  float(l_div_b.item()),
            "l_div_sample": float(l_div_s.item()),
            "l_load":       float(l_load.item()),
            "l_consist":    float(l_consist.item()),
            "l_routing":    float(l_routing.item()),
            "w_phys":       float(w_phys),
            "w_routing":    float(w_routing),
            "H_batch":      H_batch,
            "H_token":      H_token,
            "l_recon": float(l_recon.item()),
        }
        return total, breakdown
