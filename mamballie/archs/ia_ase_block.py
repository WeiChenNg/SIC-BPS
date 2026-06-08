"""Full IA-ASE Block — the core building block of MambaLLIE's restoration network.

Structure (from design doc section 4.4):
    Input features (B, C, H, W)
        ├── LayerNorm → Linear(C→expand*C) → SiLU → DWConv3×3
        │                                      │
        │                    ┌─────────────────┤
        │                    ▼                 ▼
        │              Δ/B Modulation    IA-ASE (illum prompts)
        │                    │                 │
        │                    └───→ SSM scan ←──┘
        │                             │
        ├── Linear → SiLU ──→ Element-wise multiply (gating)
        │                             │
        └─────── Residual add ←── Linear projection

Uses mamba_ssm's selective_scan_fn for the SSM operation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    selective_scan_fn = None

from .ia_ase import (
    IAASE,
    IllumFiLMGate,
    MonotonicDeltaModulation,
    PromptSidecarAdapter,
    SSMModulation,
)
from .ign import ign_inverse_reorder


class IAASEBlock(nn.Module):
    """Illumination-Aware Attentive State-Space Block.

    Single-direction SSM scanning with:
    - DWConv for local spatial features
    - IA-ASE prompts for non-causal global context
    - Δ/B modulation for illumination-adaptive scanning
    - Gating for feature selection
    """

    def __init__(self, dim, d_state=16, expand=2, dt_rank=None,
                 use_ia_ase=True, use_delta_b_mod=True,
                 conditioning_mode=None):
        """
        Args:
            dim: Input/output channel dimension.
            d_state: SSM state dimension (N).
            expand: Channel expansion factor for inner dimension.
            dt_rank: Rank for Δ projection. Default: ceil(dim/16).
            use_ia_ase: Whether to apply IA-ASE prompt modification.
            use_delta_b_mod: Whether to apply Δ/B illumination modulation.
        """
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_inner = dim * expand
        self.dt_rank = dt_rank or math.ceil(dim / 16)
        self.use_ia_ase = use_ia_ase
        self.use_delta_b_mod = use_delta_b_mod
        self.conditioning_mode = conditioning_mode
        self.legacy_use_ia_ase = conditioning_mode is None and use_ia_ase
        self.legacy_use_delta_b_mod = conditioning_mode is None and use_delta_b_mod
        self.use_film_gate = conditioning_mode == 'film_gate'
        self.use_delta_mono = conditioning_mode == 'delta_mono'
        self.use_prompt_adapter = conditioning_mode == 'prompt_adapter'

        # Pre-norm
        self.norm = nn.LayerNorm(dim)

        # Branch 1: SSM path
        self.in_proj = nn.Linear(dim, self.d_inner, bias=False)
        self.act = nn.SiLU()
        # DWConv for local spatial context (operates on sequence as 1D conv)
        self.dwconv = nn.Conv2d(
            self.d_inner, self.d_inner, kernel_size=3, padding=1,
            groups=self.d_inner, bias=True
        )

        # SSM parameters
        # Projects input to (dt_rank + 2*d_state) for Δ, B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        # Projects dt_rank to d_inner for step size
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A matrix: log-space initialization (like MambaIRv2)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        # D: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Branch 2: Gating path
        self.gate_proj = nn.Linear(dim, self.d_inner, bias=False)

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)

        # IA-ASE components
        if self.legacy_use_ia_ase:
            self.ia_ase = IAASE(d_state)

        if self.legacy_use_delta_b_mod:
            self.ssm_mod = SSMModulation(self.d_inner, d_state)

        if self.use_delta_mono:
            self.delta_mono = MonotonicDeltaModulation(self.d_inner)

        if self.use_film_gate:
            self.film_gate = IllumFiLMGate(dim)

        if self.use_prompt_adapter:
            self.prompt_adapter = PromptSidecarAdapter(dim, d_state)

        # Initialize dt_proj bias for proper Δ range
        self._init_dt_bias()

    def _init_dt_bias(self):
        """Initialize dt_proj bias so Δ values span a reasonable range."""
        dt_min, dt_max = 0.001, 0.1
        # Inverse softplus to get bias values
        dt_init = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        inv_softplus = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus)

    def forward(self, x, illum_map=None, P_illum=None, ign=None, tau=1.0,
                module_scale=1.0):
        """
        Args:
            x: (B, C, H, W) input features.
            illum_map: (B, 1, H, W) illumination map at this scale (optional).
            P_illum: (B, T, d_state) illumination prompts (optional, for IA-ASE).
            ign: IGN module instance, or None to skip reordering.
            tau: Gumbel-Softmax temperature for IGN.
            module_scale: float in [0, 1] — gradual activation of IA-ASE/Δ/B.
                          0 = pure SSM (no illumination influence), 1 = full.
        Returns:
            out: (B, C, H, W) output features (same shape as input).
        """
        B, C, H, W = x.shape
        L = H * W
        residual = x

        # Reshape to (B, L, C) for LayerNorm and linear projections
        x_flat = x.flatten(2).transpose(1, 2)  # (B, L, C)
        x_norm = self.norm(x_flat)

        # Branch 1: SSM path
        ssm_input = self.in_proj(x_norm)  # (B, L, d_inner)
        ssm_input = self.act(ssm_input)

        # DWConv: reshape to 2D, apply, reshape back
        ssm_2d = ssm_input.transpose(1, 2).reshape(B, self.d_inner, H, W)
        ssm_2d = self.dwconv(ssm_2d)
        ssm_input = ssm_2d.flatten(2).transpose(1, 2)  # (B, L, d_inner)

        # IGN: reorder sequence by illumination clusters before SSM scan
        ign_forward = None
        ign_inverse = None
        if ign is not None and illum_map is not None:
            illum_flat_ign = illum_map.flatten(2).transpose(1, 2)  # (B, L, 1)
            ssm_input, ign_forward, ign_inverse = ign(ssm_input, illum_flat_ign, tau, H, W)

        # SSM parameter projection
        x_dbl = self.x_proj(ssm_input)  # (B, L, dt_rank + 2*d_state)
        dt, B_ssm, C_ssm = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        # Δ projection: (B, L, dt_rank) → (B, L, d_inner) → (B, d_inner, L)
        dt = self.dt_proj(dt)  # (B, L, d_inner)
        dt = dt.transpose(1, 2).contiguous()  # (B, d_inner, L)

        # Reshape B and C for selective_scan: (B, 1, d_state, L)
        B_ssm = B_ssm.transpose(1, 2).contiguous().unsqueeze(1)  # (B, 1, d_state, L)
        C_ssm = C_ssm.transpose(1, 2).contiguous().unsqueeze(1)  # (B, 1, d_state, L)

        # A matrix
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # Illumination modulation of Δ and B
        if (self.legacy_use_delta_b_mod or self.use_delta_mono) and illum_map is not None:
            # Use illumination in the (possibly reordered) sequence order
            illum_flat = illum_map.flatten(2).transpose(1, 2)  # (B, L, 1)
            if ign_forward is not None:
                # Reorder illum to match IGN-sorted SSM input order
                illum_flat = torch.gather(
                    illum_flat, dim=1,
                    index=ign_forward.unsqueeze(-1).expand(-1, -1, 1)
                )
            if self.legacy_use_delta_b_mod:
                dt, B_ssm = self.ssm_mod(dt, B_ssm, illum_flat,
                                         module_scale=module_scale)
            else:
                dt = self.delta_mono(dt, illum_flat, module_scale=module_scale)

        # IA-ASE: modify C with illumination prompts
        if self.legacy_use_ia_ase and P_illum is not None:
            C_ssm = self.ia_ase(C_ssm, P_illum, module_scale=module_scale)

        # Prepare input for selective_scan: (B, d_inner, L)
        ssm_seq = ssm_input.transpose(1, 2).contiguous()  # (B, d_inner, L)

        # SSM scan — selective_scan_fn requires all tensors to share the same dtype.
        # Under AMP autocast, tensors may be mixed float16/float32, so we cast
        # everything to float32 and run outside autocast for numerical stability.
        if selective_scan_fn is not None and ssm_seq.is_cuda:
            with torch.amp.autocast('cuda', enabled=False):
                ssm_out = selective_scan_fn(
                    ssm_seq.float(), dt.float(), A,
                    B_ssm.squeeze(1).float(), C_ssm.squeeze(1).float(),
                    self.D.float(), z=None,
                    delta_bias=None,  # bias already in dt_proj
                    delta_softplus=True,
                    return_last_state=False,
                )  # (B, d_inner, L)
        else:
            # CPU fallback: use the reference scan when CUDA selective_scan is unavailable
            # or when this forward pass is running on non-CUDA tensors.
            ssm_out = self._ssm_naive(ssm_seq, dt, A, B_ssm.squeeze(1), C_ssm.squeeze(1))

        ssm_out = ssm_out.transpose(1, 2)  # (B, L, d_inner)

        # IGN: restore original spatial order after SSM scan
        if ign_inverse is not None:
            ssm_out = ign_inverse_reorder(ssm_out, ign_inverse)

        # Branch 2: Gating
        gate = self.act(self.gate_proj(x_norm))  # (B, L, d_inner)

        # Merge: element-wise multiply + project
        out = self.out_proj(ssm_out * gate)  # (B, L, C)

        illum_flat_orig = None
        if illum_map is not None and (self.use_film_gate or self.use_prompt_adapter):
            illum_flat_orig = illum_map.flatten(2).transpose(1, 2)  # (B, L, 1)

        if self.use_film_gate and illum_flat_orig is not None:
            out = self.film_gate(out, illum_flat_orig, module_scale=module_scale)

        if self.use_prompt_adapter and P_illum is not None:
            out = out + self.prompt_adapter(x_norm, P_illum, module_scale=module_scale)

        # Residual connection
        out = out.transpose(1, 2).reshape(B, C, H, W) + residual

        return out

    def _ssm_naive(self, x, dt, A, B, C):
        """Naive SSM scan for CPU testing (no CUDA kernels).

        Args:
            x: (B, D, L) input sequence.
            dt: (B, D, L) step sizes.
            A: (D, N) state matrix.
            B: (B, N, L) input matrix.
            C: (B, N, L) output matrix.
        Returns:
            y: (B, D, L) output.
        """
        B_batch, D, L = x.shape
        N = A.shape[1]

        # Apply softplus to dt
        dt = F.softplus(dt)

        y = torch.zeros_like(x)
        h = torch.zeros(B_batch, D, N, device=x.device, dtype=x.dtype)

        for l in range(L):
            dt_l = dt[:, :, l]  # (B, D)
            x_l = x[:, :, l]   # (B, D)
            B_l = B[:, :, l]   # (B, N)
            C_l = C[:, :, l]   # (B, N)

            # Discretize: Ā = exp(Δ * A)
            dA = torch.exp(dt_l.unsqueeze(-1) * A.unsqueeze(0))  # (B, D, N)
            dB = dt_l.unsqueeze(-1) * B_l.unsqueeze(1)  # (B, D, N)

            # State update: h = Ā * h + dB * x
            h = dA * h + dB * x_l.unsqueeze(-1)

            # Output: y = C * h + D * x
            y_l = (h * C_l.unsqueeze(1)).sum(-1) + self.D * x_l  # (B, D)
            y[:, :, l] = y_l

        return y
