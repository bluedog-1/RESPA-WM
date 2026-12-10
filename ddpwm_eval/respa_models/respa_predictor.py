"""
RESPA-WM: Dual-Timescale Local Contact Substepping World Model Predictor.

Inspired by the Reference System Propagator Algorithm (RESPA) in molecular dynamics:
  exp(dt * L) ~ exp((dt/2) * L_slow) * [exp(delta_t * L_fast)]^M * exp((dt/2) * L_slow)

Key components:
  1. Slow Global Field Propagator (f_slow): lightweight global spatiotemporal ViT
     capturing long-range layout and slow background dynamics over all N patches.
  2. Spatial Activity / Contact Salience Selector: predicts per-patch motion/contact
     salience, applies 3x3 spatial dilation on the patch grid, and selects Top-k active
     patches (k << N) to focus fast physics computation on the contact zone.
  3. Fast Local Symplectic Substepper (f_fast): lightweight local Transformer operating
     only on the Top-k active patches with Velocity-Verlet (Kick-Drift-Kick) symplectic
     substepping using unpacked micro-actions.
  4. Adaptive Contact-Event Substep Gate: routes free-space trajectories to M_eff = 1
     fast step and contact/high-curvature trajectories to M_eff = M substeps, achieving
     real GPU wall-clock speedup during CEM planning via batch index-selection.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def generate_causal_mask(npatch: int, nwindow: int) -> torch.Tensor:
    zeros = torch.zeros(npatch, npatch)
    ones = torch.ones(npatch, npatch)
    rows = []
    for i in range(nwindow):
        row = torch.cat([ones] * (i + 1) + [zeros] * (nwindow - i - 1), dim=1)
        rows.append(row)
    mask = torch.cat(rows, dim=0).unsqueeze(0).unsqueeze(0)
    return mask


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalPatchAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_patches: int,
        num_frames: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.dropout_p = dropout

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
        mask = generate_causal_mask(num_patches, num_frames)
        self.register_buffer("causal_mask", mask.bool(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, L, _ = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)

        attn_mask = self.causal_mask[:, :, :L, :L]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class LocalAttention(nn.Module):
    """Bidirectional local attention over the Top-k active contact patches."""

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        dim_head: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dropout_p = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class FastForceBlock(nn.Module):
    """Lightweight local Transformer estimating latent contact force f_fast(q, v, u)."""

    def __init__(
        self,
        dim_fast: int,
        depth: int = 2,
        heads: int = 4,
        dim_head: int = 64,
        mlp_dim: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        LocalAttention(
                            dim_fast, heads=heads, dim_head=dim_head, dropout=dropout
                        ),
                        FeedForward(dim_fast, mlp_dim, dropout=dropout),
                    ]
                )
            )
        self.norm = nn.LayerNorm(dim_fast)
        self.force_head = nn.Linear(dim_fast, dim_fast)
        # Small initialization for stable symplectic integration from epoch 0
        nn.init.normal_(self.force_head.weight, std=1e-3)
        nn.init.zeros_(self.force_head.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            h = attn(h) + h
            h = ff(h) + h
        return self.force_head(self.norm(h))


class RESPAPredictor(nn.Module):
    """
    Drop-in replacement for ViTPredictor implementing dual-timescale RESPA dynamics.

    Accepts flattened sequence x of shape (B, T * P, D) and returns (B, T * P, D),
    100% compatible with VWorldModel.predict() and VWorldModel.rollout().
    """

    def __init__(
        self,
        *,
        num_patches: int,
        num_frames: int,
        dim: int,
        slow_depth: int = 2,
        slow_heads: int = 8,
        slow_dim_head: int = 64,
        slow_mlp_dim: int = 1024,
        fast_dim: int = 256,
        fast_depth: int = 2,
        fast_heads: int = 4,
        fast_dim_head: int = 64,
        fast_mlp_dim: int = 512,
        top_k: int = 48,
        max_substeps: int = 5,
        use_symplectic: bool = True,
        use_sparse: bool = True,
        use_adaptive_gate: bool = True,
        use_dilation: bool = True,
        gate_threshold: float = 0.5,
        salience_loss_weight: float = 0.5,
        gate_loss_weight: float = 0.1,
        action_dim_slice: int = 10,
        proprio_dim_slice: int = 10,
        dropout: float = 0.1,
        fast_dropout: float | None = None,
        strang_couple: bool = False,
        emb_dropout: float = 0.0,
        pool: str = "mean",
    ):
        super().__init__()
        self.num_patches = num_patches
        self.num_frames = num_frames
        self.dim = dim
        self.fast_dim = fast_dim
        self.top_k = min(top_k, num_patches)
        self.max_substeps = max_substeps
        self.use_symplectic = use_symplectic
        self.use_sparse = use_sparse
        self.use_adaptive_gate = use_adaptive_gate
        self.use_dilation = use_dilation
        self.gate_threshold = gate_threshold
        self.salience_loss_weight = salience_loss_weight
        self.gate_loss_weight = gate_loss_weight
        self.action_dim_slice = action_dim_slice
        self.proprio_dim_slice = proprio_dim_slice
        self.visual_dim = dim - action_dim_slice - proprio_dim_slice
        self.strang_couple = strang_couple
        self.pool = pool
        eff_fast_dropout = (0.0 if strang_couple else dropout) if fast_dropout is None else fast_dropout

        grid_side = int(math.isqrt(num_patches))
        self.grid_side = grid_side if grid_side * grid_side == num_patches else 0

        # 1. Slow Global Field Propagator (f_slow)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_frames * num_patches, dim) * 0.02
        )
        self.dropout = nn.Dropout(emb_dropout)
        self.slow_layers = nn.ModuleList([])
        for _ in range(slow_depth):
            self.slow_layers.append(
                nn.ModuleList(
                    [
                        CausalPatchAttention(
                            dim=dim,
                            num_patches=num_patches,
                            num_frames=num_frames,
                            heads=slow_heads,
                            dim_head=slow_dim_head,
                            dropout=dropout,
                        ),
                        FeedForward(dim, slow_mlp_dim, dropout=dropout),
                    ]
                )
            )
        self.slow_norm = nn.LayerNorm(dim)

        # 2. Spatial Activity / Contact Salience Predictor
        self.salience_head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # 3. Adaptive Contact-Event Substep Gate
        self.contact_gate = nn.Sequential(
            nn.LayerNorm(dim + 2),
            nn.Linear(dim + 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # 4. Fast Local Symplectic Substepper (f_fast)
        self.spatial_pos_fast = nn.Parameter(
            torch.randn(1, num_patches, fast_dim) * 0.02
        )
        in_mult = 2 if strang_couple else 1
        self.q_in_proj = nn.Linear(dim * in_mult, fast_dim)
        self.v_in_proj = nn.Linear(dim * in_mult, fast_dim)
        self.micro_act_proj = nn.Linear(
            action_dim_slice + proprio_dim_slice, max_substeps * fast_dim
        )
        self.vel_fuse = nn.Linear(fast_dim * 2, fast_dim)
        self.fast_force = FastForceBlock(
            dim_fast=fast_dim,
            depth=fast_depth,
            heads=fast_heads,
            dim_head=fast_dim_head,
            mlp_dim=fast_mlp_dim,
            dropout=eff_fast_dropout,
        )
        self.fast_out_proj = nn.Linear(fast_dim, dim)
        nn.init.zeros_(self.fast_out_proj.weight)
        nn.init.zeros_(self.fast_out_proj.bias)

        # Proprio residual coupling from active contact zone
        self.proprio_delta_head = nn.Sequential(
            nn.LayerNorm(fast_dim),
            nn.Linear(fast_dim, proprio_dim_slice),
        )
        nn.init.zeros_(self.proprio_delta_head[-1].weight)
        nn.init.zeros_(self.proprio_delta_head[-1].bias)

        # Cached diagnostics from the latest forward pass
        self.supports_last_only = True
        self._last_salience_logits = None
        self._last_gate_logits = None
        self._last_gate_rate_tensor = None
        self.last_active_ratio = float(self.top_k if self.use_sparse else num_patches) / float(num_patches)

    @property
    def last_gate_rate(self) -> float:
        if self._last_gate_rate_tensor is None:
            return 1.0
        return float(self._last_gate_rate_tensor.item())

    def _run_slow(self, x: torch.Tensor) -> torch.Tensor:
        _, n, _ = x.shape
        h = self.dropout(x + self.pos_embedding[:, :n])
        for attn, ff in self.slow_layers:
            h = attn(h) + h
            h = ff(h) + h
        return self.slow_norm(h)

    def _dilate_salience(self, salience_probs: torch.Tensor) -> torch.Tensor:
        """Apply 3x3 max-pool spatial dilation on the patch grid (B, T, P)."""
        if not self.use_dilation or self.grid_side == 0:
            return salience_probs
        B, T, P = salience_probs.shape
        grid = salience_probs.view(B * T, 1, self.grid_side, self.grid_side)
        dilated = F.max_pool2d(grid, kernel_size=3, stride=1, padding=1)
        return dilated.view(B, T, P)

    def _fast_integrate(
        self,
        q0: torch.Tensor,
        v0: torch.Tensor,
        u_seq: torch.Tensor,
        pos_sel: torch.Tensor,
        n_substeps: int,
    ) -> torch.Tensor:
        """
        Integrate local contact dynamics on selected patches.
        q0, v0, pos_sel: (N, K, fast_dim)
        u_seq: (N, max_substeps, fast_dim)
        Returns delta_q = q_final - q0 of shape (N, K, fast_dim).
        """
        dt = 1.0 / float(n_substeps)
        q = q0

        if not self.use_symplectic:
            # Ablation A1: Plain Euler residual substepping
            for m in range(n_substeps):
                u_idx = min(m, self.max_substeps - 1)
                u_m = u_seq[:, u_idx : u_idx + 1, :]
                h = q + pos_sel + u_m
                q = q + dt * self.fast_force(h)
            return q - q0

        # Velocity-Verlet / Kick-Drift-Kick symplectic leapfrog integration
        v = v0
        u0 = u_seq[:, 0:1, :]
        a = self.fast_force(self.vel_fuse(torch.cat([q + pos_sel + u0, v], dim=-1)))

        for m in range(n_substeps):
            # Half-kick
            v_half = v + 0.5 * dt * a
            # Drift
            q = q + dt * v_half
            # Force at next substep (reused as a_m for next iteration)
            u_idx = min(m + 1, self.max_substeps - 1)
            u_next = u_seq[:, u_idx : u_idx + 1, :]
            a = self.fast_force(
                self.vel_fuse(torch.cat([q + pos_sel + u_next, v_half], dim=-1))
            )
            # Half-kick
            v = v_half + 0.5 * dt * a

        return q - q0

    def forward(self, x: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """
        Args:
            x: (B, T * P, D) flattened history frames.
            last_only: if True (used in rollout), only run fast substepper on the last frame.
        Returns:
            out: (B, T * P, D) predicted next-step embeddings for each history frame.
        """
        B, N, D = x.shape
        P = self.num_patches
        assert N % P == 0, f"Sequence length {N} not divisible by num_patches {P}"
        T = N // P

        # 1. Slow global field prediction
        z_slow = self._run_slow(x).view(B, T, P, D)
        z_in = x.view(B, T, P, D)

        # Estimate latent velocity from consecutive history frames
        if T > 1:
            z_prev = torch.cat([z_in[:, :1], z_in[:, :-1]], dim=1)
            z_vel = z_in - z_prev
        else:
            z_vel = torch.zeros_like(z_in)

        if last_only and not self.training:
            z_in_act = z_in[:, -1:, :, :]
            z_vel_act = z_vel[:, -1:, :, :]
            z_slow_act = z_slow[:, -1:, :, :]
            T_act = 1
        else:
            z_in_act = z_in
            z_vel_act = z_vel
            z_slow_act = z_slow
            T_act = T

        # 2. Spatial salience scoring + dilation
        salience_in = torch.cat([z_in_act, z_vel_act], dim=-1)  # (B, T_act, P, 2D)
        salience_logits = self.salience_head(salience_in).squeeze(-1)  # (B, T_act, P)
        salience_probs = torch.sigmoid(salience_logits)
        dilated_probs = self._dilate_salience(salience_probs)

        # 3. Contact-event adaptive gate
        weights = F.softmax(salience_logits, dim=-1).unsqueeze(-1)  # (B, T_act, P, 1)
        pooled_z = (z_in_act * weights).sum(dim=2)  # (B, T_act, D)
        max_sal = salience_probs.max(dim=-1, keepdim=True).values  # (B, T_act, 1)
        mean_sal = salience_probs.mean(dim=-1, keepdim=True)  # (B, T_act, 1)
        gate_logits = self.contact_gate(
            torch.cat([pooled_z, max_sal, mean_sal], dim=-1)
        )  # (B, T_act, 1)
        gate_probs = torch.sigmoid(gate_logits)  # (B, T_act, 1)

        # Store for auxiliary loss computation during training
        self._last_salience_logits = salience_logits
        self._last_gate_logits = gate_logits

        # 4. Select Top-k active patches and run Fast Local Symplectic Substepper
        BT = B * T_act
        z_in_flat = z_in_act.reshape(BT, P, D)
        z_vel_flat = z_vel_act.reshape(BT, P, D)
        z_slow_flat = z_slow_act.reshape(BT, P, D)
        sal_flat = salience_probs.reshape(BT, P)
        dil_flat = dilated_probs.reshape(BT, P)
        gate_flat = gate_probs.reshape(BT)

        # Unpack micro-actions from proprio+action slice (consistent across patches)
        pa_dim = self.proprio_dim_slice + self.action_dim_slice
        pa_vec = z_in_flat[:, 0, -pa_dim:]  # (BT, pa_dim)
        u_seq = self.micro_act_proj(pa_vec).view(BT, self.max_substeps, self.fast_dim)

        pos_all = self.spatial_pos_fast.expand(BT, -1, -1)  # (BT, P, fast_dim)

        if self.use_sparse and self.top_k < P:
            k = self.top_k
            topk_idx = torch.topk(dil_flat, k=k, dim=-1, sorted=False).indices  # (BT, k)
            idx_exp_d = topk_idx.unsqueeze(-1).expand(-1, -1, D)
            idx_exp_f = topk_idx.unsqueeze(-1).expand(-1, -1, self.fast_dim)

            z_in_sel = torch.gather(z_in_flat, 1, idx_exp_d)
            z_vel_sel = torch.gather(z_vel_flat, 1, idx_exp_d)
            if getattr(self, "strang_couple", False):
                z_slow_sel = torch.gather(z_slow_flat, 1, idx_exp_d)
                q0 = self.q_in_proj(torch.cat([z_slow_sel, z_in_sel], dim=-1))
                v0 = self.v_in_proj(torch.cat([z_slow_sel - z_in_sel, z_vel_sel], dim=-1))
            else:
                q0 = self.q_in_proj(z_in_sel)
                v0 = self.v_in_proj(z_vel_sel)
            pos_sel = torch.gather(pos_all, 1, idx_exp_f)
            sal_sel = torch.gather(sal_flat, 1, topk_idx).unsqueeze(-1)  # (BT, k, 1)
        else:
            k = P
            topk_idx = None
            if getattr(self, "strang_couple", False):
                q0 = self.q_in_proj(torch.cat([z_slow_flat, z_in_flat], dim=-1))
                v0 = self.v_in_proj(torch.cat([z_slow_flat - z_in_flat, z_vel_flat], dim=-1))
            else:
                q0 = self.q_in_proj(z_in_flat)
                v0 = self.v_in_proj(z_vel_flat)
            pos_sel = pos_all
            sal_sel = sal_flat.unsqueeze(-1)

        # Execute fast integration with adaptive gating
        if not self.use_adaptive_gate or self.max_substeps == 1:
            delta_q = self._fast_integrate(
                q0, v0, u_seq, pos_sel, n_substeps=self.max_substeps
            )
            self._last_gate_rate_tensor = gate_flat.new_tensor(1.0)
        elif self.training:
            # Differentiable dual-branch blending during training so gate receives gradients
            delta_coarse = self._fast_integrate(q0, v0, u_seq, pos_sel, n_substeps=1)
            delta_fine = self._fast_integrate(
                q0, v0, u_seq, pos_sel, n_substeps=self.max_substeps
            )
            g = gate_flat.view(BT, 1, 1)
            delta_q = (1.0 - g) * delta_coarse + g * delta_fine
            self._last_gate_rate_tensor = (gate_flat >= self.gate_threshold).float().mean().detach()
        else:
            # Sparse compute dispatch at inference:
            # Always run 1-step coarse update for free-space items, and M-step fine update
            # only for contact items — with zero .item() sync during forward.
            contact_mask = gate_flat >= self.gate_threshold
            self._last_gate_rate_tensor = contact_mask.float().mean().detach()
            contact_idx = torch.nonzero(contact_mask, as_tuple=False).squeeze(-1)
            if contact_idx.numel() == 0:
                delta_q = self._fast_integrate(q0, v0, u_seq, pos_sel, n_substeps=1)
            elif contact_idx.numel() == BT:
                delta_q = self._fast_integrate(
                    q0, v0, u_seq, pos_sel, n_substeps=self.max_substeps
                )
            else:
                free_idx = torch.nonzero(~contact_mask, as_tuple=False).squeeze(-1)
                delta_q = torch.empty_like(q0)
                delta_q[free_idx] = self._fast_integrate(
                    q0[free_idx],
                    v0[free_idx],
                    u_seq[free_idx],
                    pos_sel[free_idx],
                    n_substeps=1,
                )
                delta_q[contact_idx] = self._fast_integrate(
                    q0[contact_idx],
                    v0[contact_idx],
                    u_seq[contact_idx],
                    pos_sel[contact_idx],
                    n_substeps=self.max_substeps,
                )

        # Soft salience weighting preserves gradient flow to salience_head
        delta_emb = self.fast_out_proj(delta_q) * (0.5 + 0.5 * sal_sel)  # (BT, k, D)

        # Scatter-add local fast correction back into slow global prediction
        if topk_idx is not None:
            z_out_flat = z_slow_flat.clone()
            idx_exp_d = topk_idx.unsqueeze(-1).expand(-1, -1, D)
            z_out_flat.scatter_add_(1, idx_exp_d, delta_emb.to(z_out_flat.dtype))
        else:
            z_out_flat = z_slow_flat + delta_emb.to(z_slow_flat.dtype)

        # Couple fast contact summary into proprio channels across all patches
        proprio_delta = self.proprio_delta_head(delta_q.mean(dim=1)).to(z_out_flat.dtype)  # (BT, proprio_dim)
        p_start = D - pa_dim
        p_end = D - self.action_dim_slice
        z_out_flat = z_out_flat.clone()
        z_out_flat[:, :, p_start:p_end] = z_out_flat[:, :, p_start:p_end] + proprio_delta.unsqueeze(1)

        if last_only and not self.training and T > 1:
            z_out = z_slow.clone()
            z_out[:, -1:, :, :] = z_out_flat.view(B, 1, P, D)
            return z_out.view(B, N, D)

        return z_out_flat.view(B, N, D)

    def compute_aux_loss(
        self, z_src: torch.Tensor, z_tgt: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute self-supervised auxiliary losses for salience & contact gate using
        actual visual feature deltas ||z_tgt - z_src||_2 (zero extra labels required).

        z_src, z_tgt: (B, T, P, D)
        """
        if self._last_salience_logits is None or self._last_gate_logits is None:
            zero = z_src.new_tensor(0.0)
            return zero, {}

        with torch.no_grad():
            vis_src = z_src[..., : self.visual_dim]
            vis_tgt = z_tgt[..., : self.visual_dim]
            patch_delta = (vis_tgt - vis_src).norm(dim=-1)  # (B, T, P)

            # Normalize per-frame patch delta to [0, 1] soft activity target
            p_max = patch_delta.max(dim=-1, keepdim=True).values.clamp(min=1e-4)
            salience_target = (patch_delta / p_max).clamp(0.0, 1.0)

            # Contact / high-curvature target: high peak patch motion relative to frame median
            # In free-space approach only small agent patches move smoothly;
            # during contact/pushing the T-block + pusher exhibit broad high-energy change.
            top_energy = patch_delta.topk(k=min(16, self.num_patches), dim=-1).values.mean(dim=-1)
            batch_med = top_energy.median()
            gate_target = (top_energy > batch_med).float().unsqueeze(-1)  # (B, T, 1)

        salience_loss = F.binary_cross_entropy_with_logits(
            self._last_salience_logits, salience_target
        )
        gate_loss = F.binary_cross_entropy_with_logits(
            self._last_gate_logits, gate_target
        )

        aux_total = (
            self.salience_loss_weight * salience_loss
            + self.gate_loss_weight * gate_loss
        )
        metrics = {
            "respa_salience_loss": salience_loss.detach(),
            "respa_gate_loss": gate_loss.detach(),
            "respa_gate_rate": (
                self._last_gate_rate_tensor
                if self._last_gate_rate_tensor is not None
                else z_src.new_tensor(1.0)
            ),
        }
        return aux_total, metrics
