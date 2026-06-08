"""IA-ASE: Illumination-Aware Attentive State-space Equation.

Core contribution of MambaLLIE. Contains:
1. IllumPromptGenerator — generates illumination-conditioned prompts P_illum
2. SSMModulation — modulates Δ (step size) and B (input matrix) by illumination
3. IAASE — the modified output equation C'_k = C_k + Attn(C_k, P_illum, P_illum)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _zero_init_linear(linear):
    """Zero-init a linear layer so the branch starts as an identity residual."""
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class IllumPromptGenerator(nn.Module):
    """Generate illumination-conditioned prompts for IA-ASE.

    Given features and an illumination map at a U-Net scale, produces T prompt
    vectors in d_state dimension (matching SSM's C matrix) by soft-pooling
    features across illumination zones.

    Generated once per scale, shared across all IA-ASE blocks at that scale.
    """

    def __init__(self, dim, d_state=16, num_prompts=8):
        """
        Args:
            dim: Feature channel dimension at this U-Net scale.
            d_state: SSM state dimension — prompts must match C's dimension.
            num_prompts: T — number of illumination zone prompts.
        """
        super().__init__()
        self.num_prompts = num_prompts
        self.d_state = d_state

        # MLP: illumination value → soft weights over T zones
        # Input is scalar L_k, output is T logits
        self.illum_to_weights = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_prompts),
        )

        # MLP: pooled features (dim) → prompt vectors (d_state)
        self.feature_to_prompt = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, d_state),
        )

    def forward(self, features, illum_map):
        """
        Args:
            features: (B, C, H, W) feature maps at current scale.
            illum_map: (B, 1, H, W) illumination map (downsampled to match).
        Returns:
            P_illum: (B, T, d_state) illumination-conditioned prompts.
        """
        B, C, H, W = features.shape
        L = H * W
        T = self.num_prompts

        # Flatten spatial dims
        feat_flat = features.flatten(2).permute(0, 2, 1)  # (B, L, C)
        illum_flat = illum_map.flatten(2).permute(0, 2, 1)  # (B, L, 1)

        # Compute soft assignment weights: (B, L, T)
        # softmax over T zones per pixel (each pixel gets a distribution over zones)
        weights = self.illum_to_weights(illum_flat)  # (B, L, T)
        weights = F.softmax(weights, dim=-1)  # normalize across zones per pixel

        # Weighted average pooling: normalize by the total assignment mass per
        # prompt so prompt magnitudes do not depend on image size or zone area.
        pooled = torch.bmm(weights.transpose(1, 2), feat_flat)  # (B, T, C)
        weights_sum = weights.sum(dim=1, keepdim=False).unsqueeze(-1)  # (B, T, 1)
        pooled = pooled / weights_sum.clamp_min(1e-6)

        # Project to d_state space for SSM C-matrix compatibility
        P_illum = self.feature_to_prompt(pooled)  # (B, T, d_state)

        return P_illum


class LearnedPromptBank(nn.Module):
    """Learned fixed prompt bank used for attribution control experiments."""

    def __init__(self, num_prompts=8, d_state=16, init_std=0.02):
        super().__init__()
        self.num_prompts = num_prompts
        self.d_state = d_state
        self.prompts = nn.Parameter(torch.randn(num_prompts, d_state) * init_std)

    def forward(self, features, illum_map=None):
        """Broadcast shared learned prompts across the batch."""
        batch_size = features.shape[0]
        return self.prompts.unsqueeze(0).expand(batch_size, -1, -1)


class SSMModulation(nn.Module):
    """Modulate SSM parameters Δ and B based on illumination.

    Δ'_k = Δ_k * (1 + α * sigmoid(Linear(L_k)))
    B'_k = B_k * (1 + β * sigmoid(Linear(L_k)))

    Dark regions → larger Δ → SSM accumulates more context.
    Bright regions → smaller Δ → efficient pass-through.
    """

    def __init__(self, d_inner, d_state):
        """
        Args:
            d_inner: Inner dimension of the SSM (d_model * expand).
            d_state: SSM state dimension (N).
        """
        super().__init__()
        # Learnable scaling factors, initialized to 0 for stable training start
        self.alpha = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))

        # Linear projections from illumination value to modulation factors
        self.delta_proj = nn.Linear(1, d_inner, bias=True)
        self.b_proj = nn.Linear(1, d_state, bias=True)

    def forward(self, delta, B_ssm, illum_flat, module_scale=1.0):
        """
        Args:
            delta: (B, d_inner, L) — step sizes from SSM projection.
            B_ssm: (B, 1, d_state, L) — input matrix B.
            illum_flat: (B, L, 1) — illumination values per token.
            module_scale: float in [0, 1] — gradual activation factor.
                          0 = identity (no modulation), 1 = full modulation.
        Returns:
            delta_mod: (B, d_inner, L) — modulated step sizes.
            B_mod: (B, 1, d_state, L) — modulated input matrix.
        """
        # Delta modulation: (B, L, 1) → (B, L, d_inner) → (B, d_inner, L)
        delta_scale = torch.sigmoid(self.delta_proj(illum_flat))  # (B, L, d_inner)
        delta_scale = delta_scale.permute(0, 2, 1)  # (B, d_inner, L)
        delta_mod = delta * (1.0 + module_scale * self.alpha * delta_scale)

        # B modulation: (B, L, 1) → (B, L, d_state) → (B, 1, d_state, L)
        b_scale = torch.sigmoid(self.b_proj(illum_flat))  # (B, L, d_state)
        b_scale = b_scale.permute(0, 2, 1).unsqueeze(1)  # (B, 1, d_state, L)
        B_mod = B_ssm * (1.0 + module_scale * self.beta * b_scale)

        return delta_mod, B_mod


class MonotonicDeltaModulation(nn.Module):
    """Modulate only Δ with a monotonic darkness prior.

    Darker tokens always receive a larger non-negative Δ multiplier, with the
    modulation strength learned per channel and initialized near zero.
    """

    def __init__(self, d_inner):
        super().__init__()
        self.raw_gain = nn.Parameter(torch.full((d_inner,), -12.0))

    def forward(self, delta, illum_flat, module_scale=1.0):
        """Apply bounded monotonic delta scaling.

        Args:
            delta: (B, d_inner, L)
            illum_flat: (B, L, 1)
            module_scale: float in [0, 1]
        """
        darkness = 1.0 - illum_flat.transpose(1, 2)  # (B, 1, L)
        gain = F.softplus(self.raw_gain).view(1, -1, 1)  # (1, d_inner, 1)
        return delta * (1.0 + module_scale * gain * darkness)


class IAASE(nn.Module):
    """Illumination-Aware ASE: modifies C matrix using illumination prompts.

    C'_k = C_k + softmax(C_k @ P_illum^T / sqrt(d)) @ P_illum

    This allows each token to query global information from similarly-lit
    regions, breaking the causal constraint of standard SSM scanning.
    """

    def __init__(self, d_state):
        """
        Args:
            d_state: SSM state dimension — this is the prompt dimension for ASE.
        """
        super().__init__()
        self.d_state = d_state
        self.scale = math.sqrt(d_state)

    def forward(self, C, P_illum, module_scale=1.0):
        """
        Args:
            C: (B, 1, d_state, L) — output matrix from SSM projection.
            P_illum: (B, T, d_state) — illumination prompts (T prompts).
            module_scale: float in [0, 1] — gradual activation factor.
                          0 = identity (C unchanged), 1 = full IA-ASE.
        Returns:
            C_prime: (B, 1, d_state, L) — modified output matrix.
        """
        B, K, N, L = C.shape  # K=1 for single-direction scan

        # Reshape C for attention: (B, L, d_state)
        C_flat = C.squeeze(1).permute(0, 2, 1)  # (B, L, N)

        # Attention: (B, L, N) @ (B, N, T) → (B, L, T)
        attn = torch.bmm(C_flat, P_illum.transpose(1, 2)) / self.scale
        attn = F.softmax(attn, dim=-1)  # (B, L, T)

        # Weighted sum of prompts: (B, L, T) @ (B, T, N) → (B, L, N)
        prompt_contribution = torch.bmm(attn, P_illum)  # (B, L, N)

        # Add to C with gradual activation: scale=0 → no change, scale=1 → full
        prompt_contribution = prompt_contribution.permute(0, 2, 1).unsqueeze(1)
        C_prime = C + module_scale * prompt_contribution

        return C_prime


class IllumFiLMGate(nn.Module):
    """Feature-level illumination FiLM gate applied outside the SSM core."""

    def __init__(self, dim, hidden_dim=32):
        super().__init__()
        self.to_gamma_beta = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim * 2),
        )
        _zero_init_linear(self.to_gamma_beta[-1])

    def forward(self, features, illum_flat, module_scale=1.0):
        """Apply y = y * (1 + gamma) + beta with zero-init safety."""
        gamma_beta = self.to_gamma_beta(illum_flat)  # (B, L, 2C)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        gamma = module_scale * gamma
        beta = module_scale * beta
        return features * (1.0 + gamma) + beta


class PromptSidecarAdapter(nn.Module):
    """Prompt adapter outside the SSM core, added as a sidecar residual."""

    def __init__(self, dim, d_state):
        super().__init__()
        self.scale = math.sqrt(d_state)
        self.q_proj = nn.Linear(dim, d_state, bias=False)
        self.out_proj = nn.Linear(d_state, dim, bias=True)
        _zero_init_linear(self.out_proj)

    def forward(self, x_norm, P_illum, module_scale=1.0):
        """Query prompts from normalized features and project back to dim."""
        q = self.q_proj(x_norm)  # (B, L, d_state)
        attn = torch.bmm(q, P_illum.transpose(1, 2)) / self.scale
        attn = F.softmax(attn, dim=-1)
        adapter = torch.bmm(attn, P_illum)  # (B, L, d_state)
        return module_scale * self.out_proj(adapter)
