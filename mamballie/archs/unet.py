"""Illumination-Aware Mamba Restoration Network (IA-MRN).

3-scale U-Net encoder-decoder with IA-ASE blocks.
- Encoder: 2-2-2 blocks at scales 48→96→192
- Bottleneck: 2 blocks at 192
- Decoder: 2-2-2 blocks at 192→96→48 with skip connections
- IGN applied at mid-scale (K=2) and bottleneck (K=4)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ia_ase import IllumPromptGenerator, LearnedPromptBank
from .ia_ase_block import IAASEBlock
from .ign import IGN, ign_inverse_reorder
from ..utils.probe_controls import should_apply_conditioning


class IAASEGroup(nn.Module):
    """Group of IA-ASE blocks at a single U-Net scale.

    Generates illumination prompts once, shared across all blocks in the group.
    Optionally applies IGN reordering before/after the SSM scans.
    """

    def __init__(self, dim, num_blocks, d_state=16, expand=2,
                 num_prompts=8, ign_k=0,
                 use_ia_ase=True, use_delta_b_mod=True,
                 conditioning_mode=None, conditioning_scope='all',
                 stage_name='encoder', prompt_source='illum'):
        """
        Args:
            dim: Channel dimension at this scale.
            num_blocks: Number of IA-ASE blocks.
            d_state: SSM state dimension.
            expand: SSM expansion ratio.
            num_prompts: Number of illumination prompts (T).
            ign_k: IGN cluster count (0 = no IGN).
            use_ia_ase: Whether to use IA-ASE prompts.
            use_delta_b_mod: Whether to use Δ/B modulation.
        """
        super().__init__()
        self.use_ia_ase = use_ia_ase
        self.use_ign = ign_k > 0
        self.d_state = d_state
        self.stage_name = stage_name
        if conditioning_mode is None:
            self.conditioning_mode = None
        elif should_apply_conditioning(stage_name, conditioning_scope):
            self.conditioning_mode = conditioning_mode
        else:
            self.conditioning_mode = 'none'

        # Prompt generator (shared across blocks)
        self.needs_prompts = (
            (conditioning_mode is None and use_ia_ase)
            or self.conditioning_mode == 'prompt_adapter'
        )
        if self.needs_prompts:
            if prompt_source == 'illum':
                self.prompt_gen = IllumPromptGenerator(
                    dim, d_state=d_state, num_prompts=num_prompts
                )
            elif prompt_source == 'learned_fixed':
                self.prompt_gen = LearnedPromptBank(
                    num_prompts=num_prompts, d_state=d_state
                )
            else:
                raise ValueError(f"Unsupported prompt_source: {prompt_source}")

        # IA-ASE blocks
        self.blocks = nn.ModuleList([
            IAASEBlock(dim, d_state, expand, use_ia_ase=use_ia_ase,
                       use_delta_b_mod=use_delta_b_mod,
                       conditioning_mode=self.conditioning_mode)
            for _ in range(num_blocks)
        ])

        # IGN module (optional)
        if self.use_ign:
            self.ign = IGN(ign_k, dim * expand)

    def forward(self, x, illum_map, tau=1.0, module_scale=1.0):
        """
        Args:
            x: (B, C, H, W) features.
            illum_map: (B, 1, H, W) illumination map at this spatial scale.
            tau: Gumbel-Softmax temperature for IGN.
            module_scale: float in [0, 1] — gradual activation of illumination
                          modules. 0 = pure SSM, 1 = full IA-ASE/Δ/B.
        Returns:
            x: (B, C, H, W) processed features.
        """
        # Generate prompts once for this scale
        P_illum = None
        if self.needs_prompts:
            P_illum = self.prompt_gen(x, illum_map)

        # Apply blocks (with optional IGN reordering)
        for block in self.blocks:
            x = block(x, illum_map=illum_map, P_illum=P_illum,
                      ign=self.ign if self.use_ign else None, tau=tau,
                      module_scale=module_scale)

        return x


class Downsample(nn.Module):
    """2x spatial downsampling via strided convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """2x spatial upsampling via transposed convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)

    def forward(self, x):
        return self.conv(x)


class IAMRN(nn.Module):
    """Illumination-Aware Mamba Restoration Network.

    3-scale U-Net with IA-ASE blocks, IGN reordering, and Δ/B modulation.
    """

    def __init__(self, channels=(48, 96, 192), num_blocks=(2, 2, 2),
                 bottleneck_blocks=2, d_state=16, expand=2, num_prompts=8,
                 ign_k=(0, 2, 0), bottleneck_ign_k=4,
                 use_ia_ase=True, use_delta_b_mod=True,
                 conditioning_mode=None, conditioning_scope='all',
                 prompt_source='illum'):
        """
        Args:
            channels: Channel widths at each encoder scale.
            num_blocks: Number of blocks per encoder/decoder scale.
            bottleneck_blocks: Number of blocks in bottleneck.
            d_state: SSM state dimension.
            expand: SSM expansion ratio.
            num_prompts: Number of illumination prompts.
            ign_k: IGN cluster count per encoder scale (0 = no IGN).
            bottleneck_ign_k: IGN cluster count for bottleneck (K=4).
            use_ia_ase: Global IA-ASE toggle.
            use_delta_b_mod: Global Δ/B modulation toggle.
        """
        super().__init__()
        self.num_scales = len(channels)

        # Shallow feature extraction
        self.shallow = nn.Conv2d(3, channels[0], 3, padding=1)

        # Encoder
        self.encoders = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for i in range(self.num_scales):
            self.encoders.append(IAASEGroup(
                dim=channels[i],
                num_blocks=num_blocks[i],
                d_state=d_state,
                expand=expand,
                num_prompts=num_prompts,
                ign_k=ign_k[i],
                use_ia_ase=use_ia_ase,
                use_delta_b_mod=use_delta_b_mod,
                conditioning_mode=conditioning_mode,
                conditioning_scope=conditioning_scope,
                stage_name='encoder',
                prompt_source=prompt_source,
            ))
            if i < self.num_scales - 1:
                self.downsamplers.append(Downsample(channels[i], channels[i + 1]))

        # Bottleneck (separate IGN config — K=4 per design doc)
        self.bottleneck = IAASEGroup(
            dim=channels[-1],
            num_blocks=bottleneck_blocks,
            d_state=d_state,
            expand=expand,
            num_prompts=num_prompts,
            ign_k=bottleneck_ign_k,
            use_ia_ase=use_ia_ase,
            use_delta_b_mod=use_delta_b_mod,
            conditioning_mode=conditioning_mode,
            conditioning_scope=conditioning_scope,
            stage_name='bottleneck',
            prompt_source=prompt_source,
        )

        # Decoder
        self.upsamplers = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(self.num_scales - 1, -1, -1):
            if i < self.num_scales - 1:
                self.upsamplers.append(Upsample(channels[i + 1], channels[i]))
            # Skip connection: concat encoder features → reduce channels
            self.skip_convs.append(nn.Conv2d(channels[i] * 2, channels[i], 1))
            self.decoders.append(IAASEGroup(
                dim=channels[i],
                num_blocks=num_blocks[i],
                d_state=d_state,
                expand=expand,
                num_prompts=num_prompts,
                ign_k=0,  # No IGN in decoder (spatial order matters for reconstruction)
                use_ia_ase=use_ia_ase,
                use_delta_b_mod=use_delta_b_mod,
                conditioning_mode=conditioning_mode,
                conditioning_scope=conditioning_scope,
                stage_name='decoder',
                prompt_source=prompt_source,
            ))

        # Reconstruction head
        self.recon = nn.Conv2d(channels[0], 3, 3, padding=1)

    def forward(self, x, illum_map, tau=1.0, module_scale=1.0):
        """
        Args:
            x: (B, 3, H, W) low-light input.
            illum_map: (B, 1, H, W) illumination map from IE.
            tau: Gumbel-Softmax temperature for IGN.
            module_scale: float in [0, 1] — gradual activation of illumination
                          modules (IA-ASE, Δ/B mod). 0 = pure SSM backbone,
                          1 = full illumination-aware processing.
        Returns:
            enhanced: (B, 3, H, W) enhanced image.
        """
        inp = x  # Save for global residual

        # Shallow features
        x = self.shallow(x)  # (B, channels[0], H, W)

        # Encoder path — save features for skip connections
        encoder_features = []
        illum_scales = [illum_map]

        for i in range(self.num_scales):
            # Downsample illumination map to match spatial scale
            if i > 0:
                illum_scales.append(
                    F.interpolate(illum_map, size=x.shape[2:], mode='bilinear', align_corners=False)
                )

            x = self.encoders[i](x, illum_scales[i], tau, module_scale=module_scale)
            encoder_features.append(x)

            if i < self.num_scales - 1:
                x = self.downsamplers[i](x)

        # Bottleneck
        illum_bottleneck = F.interpolate(
            illum_map, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        x = self.bottleneck(x, illum_bottleneck, tau, module_scale=module_scale)

        # Decoder path
        for i, (skip_conv, decoder) in enumerate(zip(self.skip_convs, self.decoders)):
            # Upsample (except for first decoder which connects to bottleneck at same scale)
            if i > 0:
                x = self.upsamplers[i - 1](x)

            # Skip connection
            enc_idx = self.num_scales - 1 - i  # reverse order
            skip = encoder_features[enc_idx]
            x = skip_conv(torch.cat([x, skip], dim=1))

            # Decoder blocks
            illum_dec = F.interpolate(
                illum_map, size=x.shape[2:], mode='bilinear', align_corners=False
            )
            x = decoder(x, illum_dec, tau, module_scale=module_scale)

        # Reconstruction + global residual
        enhanced = self.recon(x) + inp

        return enhanced
