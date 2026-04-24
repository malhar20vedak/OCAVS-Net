"""
piravs_net_v2.model
====================
End-to-end PIRAVS-Net architecture.

Components
----------
  GatingNetwork            W_t (+ pooled X_t summary) → softmax(ℝ^K)
  ExpertNetwork            [X̃_t, W_t]                 → ℝ^{S_v}
  MoEVirtualSensorGen      per-token mixture over K experts, soft or top-k
  ThermodynamicProxy       frozen W → healthy sensor anchor
  TinyRULTransformer       [X̃, V̂, W] → normalized RUL ∈ ℝ (no saturation)
  PIRAVSNet                convenience wrapper returning all intermediate tensors

Key departures from the original implementation
-----------------------------------------------
1.  **Experts are conditioned on W.**  After regime Z-scoring the regime
    signal is gone from X̃, so soft-routed experts had nothing to specialize
    on.  Concatenating `W_norm` to the expert input restores the regime
    signal inside each expert's receptive field.
2.  **Gating reads a pooled summary of X̃ too**, so the router can see the
    current degradation state, not only the operating condition.
3.  **Noisy gating** during training — Gaussian logits noise controlled by
    `gate_noise_std` — encourages exploration in the first few epochs and
    stabilizes the Switch load-balance loss.
4.  **Transformer input is `[X̃, V̂, W_norm]`** so the temporal attention
    layer can disambiguate regimes directly; it no longer depends solely on
    V̂ (which is fragile under MoE collapse).
5.  **Regression head returns a raw scalar**; the trainer divides by
    `max_rul` for loss computation and multiplies back at evaluation, so the
    loss operates on normalized targets ∈ [0, 1] without sigmoid saturation.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import ModelConfig


# ═══════════════════════════════════════════════════════════════════════════
# Gating network
# ═══════════════════════════════════════════════════════════════════════════
class GatingNetwork(nn.Module):
    """
    Regime gating.  Reads the operating condition `W_t` plus an optional
    pooled summary of the sensor state, outputs softmax weights over K experts.

    The gating MLP intentionally stays small: over-parametrising the router
    makes collapse easier, not harder.
    """

    def __init__(
        self,
        n_ops: int,
        n_sensors: int,
        n_experts: int,
        hidden: int,
        noise_std: float,
    ) -> None:
        super().__init__()
        in_dim = n_ops + n_sensors          # [W_t ‖ X̃_t]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden, eps=1e-4),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden, eps=1e-4),
            nn.SiLU(),
            nn.Linear(hidden, n_experts),
        )
        self.noise_std = noise_std
        # Tiny weights on the last layer → initial routing is near-uniform.
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, W: torch.Tensor, X: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        W : [B, T, n_ops]     X : [B, T, n_sensors]
        Returns (gates, logits) both of shape [B, T, K].
        """
        h = torch.cat([W, X], dim=-1)
        clean_logits = self.net(h)

        route_logits = clean_logits
        if self.training and self.noise_std > 0:
            route_logits = clean_logits + (0.25 * self.noise_std) * torch.randn_like(clean_logits)

        gates = F.softmax(route_logits, dim=-1)

        # Important:
        # gates use noisy logits for exploration,
        # but routing CE uses clean logits for stable supervision.
        return gates, clean_logits


# ═══════════════════════════════════════════════════════════════════════════
# Expert network
# ═══════════════════════════════════════════════════════════════════════════
class ExpertNetwork(nn.Module):
    """
    Single MLP expert.  Takes [X̃_t ‖ W_t] so it can condition on the
    operating regime even though X̃ has been regime-normalized.

    Arch:   (S + n_ops) → H → B → S_v    with GELU + Dropout.
    """

    def __init__(
        self,
        n_sensors: int,
        n_ops: int,
        hidden: int,
        bottleneck: int,
        out_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        in_dim = n_sensors + n_ops
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden, eps=1e-4),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(hidden, bottleneck),
            nn.LayerNorm(bottleneck, eps=1e-4),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(bottleneck, out_dim),
        )

    def forward(self, X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """X : [B, T, S]   W : [B, T, n_ops]   → [B, T, S_v]"""
        return self.net(torch.cat([X, W], dim=-1))


# ═══════════════════════════════════════════════════════════════════════════
# Mixture-of-Experts virtual-sensor generator
# ═══════════════════════════════════════════════════════════════════════════
class MoEVirtualSensorGenerator(nn.Module):
    """
    Per-token mixture:

        V̂_t = Σ_k g_k(W_t, X̃_t) · E_k(X̃_t, W_t)         (soft)
        V̂_t = Σ_{k ∈ TopK} g̃_k · E_k(X̃_t, W_t)           (top-k)

    `cfg.top_k = 0`  → soft routing (default, differentiable everywhere).
    `cfg.top_k = 1`  → hard Switch-style top-1 routing.
    `cfg.top_k >= 2` → top-k routing with renormalized gate weights.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gate = GatingNetwork(
            n_ops=cfg.n_ops,
            n_sensors=cfg.n_sensors,
            n_experts=cfg.n_experts,
            hidden=cfg.gate_hidden,
            noise_std=cfg.gate_noise_std,
        )
        self.experts = nn.ModuleList([
            ExpertNetwork(
                n_sensors=cfg.n_sensors,
                n_ops=cfg.n_ops,
                hidden=cfg.expert_hidden,
                bottleneck=cfg.expert_bottleneck,
                out_dim=cfg.n_virtual_sensors,
                dropout=cfg.expert_dropout,
            )
            for _ in range(cfg.n_experts)
        ])

    def forward(
        self, X: torch.Tensor, W: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        X : [B, T, S]   W : [B, T, 3]
        Returns dict with:
            V_hat       [B, T, S_v]
            gates       [B, T, K]   (post-top-k renorm if applicable)
            logits      [B, T, K]
            expert_outs [K, B, T, S_v]
        """
        gates, logits = self.gate(W, X)

        # Compute all expert outputs once (K × [B, T, S_v]).  For small K
        # the stacked call is cheaper than per-token dispatch, even with
        # hard routing, because B*T is much larger than K.
        expert_outs = torch.stack(
            [e(X, W) for e in self.experts], dim=0
        )                                                   # [K, B, T, S_v]
        expert_outs = 5.0 * torch.tanh(expert_outs / 5.0)

        K = self.cfg.n_experts
        top_k = self.cfg.top_k
        if top_k > 0 and top_k < K:
            # Keep only the top-k gates; renormalize so they sum to 1.
            topk_vals, topk_idx = gates.topk(top_k, dim=-1)      # [B, T, k]
            mask = torch.zeros_like(gates).scatter_(-1, topk_idx, 1.0)
            gates = gates * mask
            gates = gates / gates.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        g = gates.permute(2, 0, 1).unsqueeze(-1)            # [K, B, T, 1]
        V_hat = (g * expert_outs).sum(dim=0)                # [B, T, S_v]

        return {
            "V_hat": V_hat,
            "gates": gates,
            "logits": logits,
            "expert_outs": expert_outs,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Thermodynamic proxy — frozen after pre-fit
# ═══════════════════════════════════════════════════════════════════════════
class ThermodynamicProxy(nn.Module):
    """
    Small MLP learning the healthy-state mapping W → expected virtual-sensor
    response.  Pre-fit once on raw (un-normalized) early-life data using
    `fit_proxy`, then frozen.

    Why un-normalized data?  After regime Z-scoring `X̃` is approximately
    zero-mean per regime, so the proxy target collapses to ~0.  Fitting on
    raw sensors gives a meaningful regime-dependent anchor; the training
    loop rescales the prediction into the normalized space used by V̂.
    """

    def __init__(self, n_ops: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_ops, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )
        # Start frozen; `fit_proxy` temporarily unfreezes during warm-up.
        for p in self.parameters():
            p.requires_grad = False

    def fit_proxy(
        self,
        W_raw: torch.Tensor,      # [N, n_ops]  un-normalized
        Y_raw: torch.Tensor,      # [N, out_dim] un-normalized target
        lr: float = 1e-3,
        epochs: int = 200,
    ) -> None:
        """Fit with a temporary optimizer, then re-freeze."""
        for p in self.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        batch = min(4096, W_raw.shape[0])
        for _ in range(epochs):
            idx = torch.randperm(W_raw.shape[0], device=W_raw.device)[:batch]
            pred = self.net(W_raw[idx])
            loss = F.mse_loss(pred, Y_raw[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        """W : [B, T, n_ops]  → [B, T, out_dim]"""
        return self.net(W)


# ═══════════════════════════════════════════════════════════════════════════
# Sinusoidal positional encoding
# ═══════════════════════════════════════════════════════════════════════════
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))         # [1, max_len, d]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


# ═══════════════════════════════════════════════════════════════════════════
# TinyRUL-Transformer  (inputs [X̃, V̂, W])
# ═══════════════════════════════════════════════════════════════════════════
class TinyRULTransformer(nn.Module):
    """
    Pre-LN Transformer encoder operating on the concatenated feature stack

        [X̃_t  ‖  V̂_t  ‖  W_t]   ∈ ℝ^{B × T × (S + S_v + n_ops)}

    The op-condition W is deliberately fed to the Transformer so the
    regression head is never blind to the regime even if V̂ degenerates.

    Output is the raw scalar predicted RUL in *normalized* space (divided by
    `max_rul` outside); the caller multiplies back at evaluation time.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        # in_dim = cfg.n_sensors + cfg.n_virtual_sensors + cfg.n_ops
        # THE FIX: The Transformer no longer reads raw physical sensors.
        in_dim = cfg.n_virtual_sensors + cfg.n_ops
        self.input_proj = nn.Linear(in_dim, cfg.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.window_size + 16)
        self.dropout = nn.Dropout(0.0)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_dim,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=False,
            layer_norm_eps=1e-4,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model, eps=1e-4),
            nn.Linear(cfg.d_model, cfg.head_hidden),
            nn.SiLU(),
            nn.Dropout(0.0),
            nn.Linear(cfg.head_hidden, 1),
        )
        # Prior: target RUL (normalized) typically averages ≈ 0.5. Biasing the
        # head to ~0.5 at init prevents the NASA-asymmetric term from exploding
        # on untrained weights. We use a very small (not zero) weight scale so
        # that gradient still flows back through the encoder from step 1.
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.head[-1].bias, 0.5)

    # def forward(self, X_full: torch.Tensor) -> torch.Tensor:
    #     """
    #     X_full : [B, T, S + S_v + n_ops]
    #     Returns : [B]  raw normalized RUL (no activation).
    #     """
    #     h = self.dropout(self.pos_enc(self.input_proj(X_full)))
    #     h = self.encoder(h)
    #     h_last = h[:, -1, :]
    #     return self.head(h_last).squeeze(-1)
    def forward(self, X_full: torch.Tensor) -> torch.Tensor:
        """
        X_full : [B, T, S + S_v + n_ops]
        Returns : [B, T]  raw normalized RUL sequence.
        """
        h = self.dropout(self.pos_enc(self.input_proj(X_full)))
        h = self.encoder(h)
        
        # Apply head to all timesteps. Bound the normalized RUL prediction to
        # [0, 1] so MPS backward cannot amplify rare outlier activations.
        return torch.sigmoid(self.head(h).squeeze(-1))  # Shape: [B, T]


# ═══════════════════════════════════════════════════════════════════════════
# Full PIRAVS-Net
# ═══════════════════════════════════════════════════════════════════════════
class PIRAVSNet(nn.Module):
    """
    End-to-end model.  The forward pass returns every tensor the loss needs
    in a single dict, so no module-level state is used (safer for DDP / AMP).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.moe = MoEVirtualSensorGenerator(cfg)
        self.transformer = TinyRULTransformer(cfg)

        if cfg.use_reconstruction:
            self.sensor_recon = nn.Sequential(
                nn.LayerNorm(cfg.n_virtual_sensors, eps=1e-4),
                nn.Linear(cfg.n_virtual_sensors, 64),
                nn.SiLU(),
                nn.Linear(64, cfg.n_sensors),
            )
        else:
            self.sensor_recon = None
        
        # NEW: Simulates catastrophic physical sensor failure (10% chance per sensor)
        # We apply this to the channel dimension.
        # self.physical_sensor_dropout = nn.Dropout1d(p=0.1)
    # def forward(
    #     self, X: torch.Tensor, W: torch.Tensor
    # ) -> Dict[str, torch.Tensor]:
    #     """
    #     X : [B, T, S]   W : [B, T, 3]
    #     Returns dict with everything the trainer / loss needs.
    #     """
    #     out = self.moe(X, W)
    #     V_hat = out["V_hat"]
    #     X_full = torch.cat([X, V_hat, W], dim=-1)
    #     rul_norm = self.transformer(X_full)
    #     out["rul_norm"] = rul_norm
    #     return out


    # def forward(
    #     self, X: torch.Tensor, W: torch.Tensor
    # ) -> Dict[str, torch.Tensor]:
    #     """
    #     X : [B, T, S]   W : [B, T, 3]
    #     Returns dict with everything the trainer / loss needs.
    #     """
    #     out = self.moe(X, W)
    #     V_hat = out["V_hat"]

    #     # --- TARGETED INFORMATION DROPOUT ---
    #     # Randomly blind the Transformer to the raw sensors and operating conditions 
    #     # so it is forced to rely on the virtual sensors (V_hat) to predict RUL.
    #     if self.training:
    #         # F.dropout naturally scales surviving elements by 1/(1-p) to maintain expected values
    #         X_in = F.dropout(X, p=0.5, training=True)
    #         W_in = F.dropout(W, p=0.5, training=True)
    #     else:
    #         X_in, W_in = X, W

    #     X_full = torch.cat([X_in, V_hat, W_in], dim=-1)
    #     rul_norm = self.transformer(X_full)
    #     out["rul_norm"] = rul_norm
    #     return out
    
    # def forward(
    #     self, X: torch.Tensor, W: torch.Tensor
    # ) -> Dict[str, torch.Tensor]:
        
    #     # --- 1. HARDWARE FAULT SIMULATION ---
    #     if self.training:
    #         # 10% chance per physical sensor to flatline. NO 50/50 split. 
    #         # The network MUST experience faults on every batch to learn to reconstruct.
    #         fault_mask = (torch.rand((X.size(0), 1, X.size(2)), device=X.device) > 0.1).float()
    #         X_corrupted = X * fault_mask
    #     else:
    #         X_corrupted = X
        
    #     # MoE generates V_hat from the corrupted data
    #     out = self.moe(X_corrupted, W)
    #     V_hat = out["V_hat"]

    #     # --- 2. FORCE V_HAT RELIANCE ---
    #     if self.training:
    #         # We MUST use 50% dropout here! If we lower this, the Transformer
    #         # gets lazy, ignores V_hat, and relies entirely on X_corrupted.
    #         X_in = F.dropout(X_corrupted, p=0.5, training=True)
    #         W_in = F.dropout(W, p=0.1, training=True)
    #     else:
    #         X_in, W_in = X_corrupted, W

    #     X_full = torch.cat([X_in, V_hat, W_in], dim=-1)
        
    #     rul_norm_seq = self.transformer(X_full)
    #     out["rul_norm_seq"] = rul_norm_seq
    #     out["rul_norm"] = rul_norm_seq[:, -1]
        
    #     return out

    def forward(
        self, X: torch.Tensor, W: torch.Tensor
    ) -> Dict[str, torch.Tensor]:

        # ------------------------------------------------------------
        # 1. Model-internal sensor corruption
        # ------------------------------------------------------------
        if self.training:
            # Drop whole sensor channels across the full window.
            # Shape: [B, 1, S] so the same sensor is missing for all timesteps.
            drop_mask = (
                torch.rand((X.size(0), 1, X.size(2)), device=X.device) < 0.15
            )
            X_corrupted = X.masked_fill(drop_mask, 0.0)
        else:
            drop_mask = torch.zeros(
                (X.size(0), 1, X.size(2)),
                dtype=torch.bool,
                device=X.device,
            )
            X_corrupted = X

        # ------------------------------------------------------------
        # 2. MoE virtual sensor generation from corrupted physical sensors
        # ------------------------------------------------------------
        out = self.moe(X_corrupted, W)
        V_hat = 5.0 * torch.tanh(out["V_hat"] / 5.0)
        out["V_hat"] = V_hat

        # ------------------------------------------------------------
        # 3. Reconstruct physical sensors from virtual sensors
        # ------------------------------------------------------------
        out["X_clean"] = X
        out["X_corrupted"] = X_corrupted

        if self.sensor_recon is not None:
            out["X_rec"] = 10.0 * torch.tanh(self.sensor_recon(V_hat) / 10.0)
            out["sensor_drop_mask"] = drop_mask.expand_as(X)

        # ------------------------------------------------------------
        # 4. Robust Transformer input
        # ------------------------------------------------------------
        if self.training:
            V_hat_in = V_hat
            W_in = W
        else:
            V_hat_in = V_hat
            W_in = W

        # Pure virtual-sensor pipeline.
        X_full = torch.cat([V_hat_in, W_in], dim=-1)

        rul_norm_seq = self.transformer(X_full)

        out["rul_norm_seq"] = rul_norm_seq
        out["rul_norm"] = rul_norm_seq[:, -1]

        return out



    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
