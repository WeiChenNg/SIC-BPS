"""MambaLLIE: Top-level model combining Illumination Estimator + IA-MRN.

Two-stage pipeline:
1. IE produces illumination map L ∈ [0, 1]
2. IA-MRN restores the image guided by the illumination map
"""

import torch
import torch.nn as nn

from .ie import IlluminationEstimator
from .unet import IAMRN


class MambaLLIE(nn.Module):
    """MambaLLIE: Illumination-Aware Attentive State-Space Restoration
    for Low-Light Image Enhancement.
    """

    def __init__(self, channels=(48, 96, 192), num_blocks=(2, 2, 2),
                 bottleneck_blocks=2, d_state=16, expand=2, num_prompts=8,
                 ign_k=(0, 2, 0), bottleneck_ign_k=4,
                 use_ia_ase=True, use_delta_b_mod=True, use_ign=True,
                 conditioning_mode=None, conditioning_scope='all',
                 prompt_source='illum'):
        """
        Args:
            channels: Channel widths at each U-Net encoder scale.
            num_blocks: Number of IA-ASE blocks per encoder/decoder scale.
            bottleneck_blocks: Number of blocks in bottleneck.
            d_state: SSM state dimension.
            expand: SSM expansion ratio.
            num_prompts: T — number of illumination prompts.
            ign_k: IGN cluster count per encoder scale.
            bottleneck_ign_k: IGN cluster count for bottleneck.
            use_ia_ase: Enable IA-ASE illumination prompts.
            use_delta_b_mod: Enable Δ/B modulation.
            use_ign: Enable IGN reordering.
            conditioning_mode: Optional safe-conditioning mode for new probes.
            conditioning_scope: Where the safe-conditioning mode is applied.
        """
        super().__init__()

        # Stage 1: Illumination Estimator
        self.ie = IlluminationEstimator()

        # Stage 2: Illumination-Aware Mamba Restoration Network
        # If IGN is disabled, zero out all ign_k values
        if not use_ign:
            ign_k = tuple(0 for _ in ign_k)
            bottleneck_ign_k = 0

        self.restorer = IAMRN(
            channels=channels,
            num_blocks=num_blocks,
            bottleneck_blocks=bottleneck_blocks,
            d_state=d_state,
            expand=expand,
            num_prompts=num_prompts,
            ign_k=ign_k,
            bottleneck_ign_k=bottleneck_ign_k,
            use_ia_ase=use_ia_ase,
            use_delta_b_mod=use_delta_b_mod,
            conditioning_mode=conditioning_mode,
            conditioning_scope=conditioning_scope,
            prompt_source=prompt_source,
        )

    def forward(self, x, tau=1.0, module_scale=1.0, detach_illum=False):
        """
        Args:
            x: (B, 3, H, W) low-light input in [0, 1].
            tau: Gumbel-Softmax temperature for IGN (anneals during training).
            module_scale: float in [0, 1] — gradual activation of illumination
                          modules. 0 = pure SSM backbone, 1 = full IA-ASE/Δ/B.
            detach_illum: If True, detach illum_map before passing to restorer.
                          Prevents SSM gradients from flowing back to IE,
                          reducing gradient coupling instability.
        Returns:
            enhanced: (B, 3, H, W) enhanced image.
            illum_map: (B, 1, H, W) predicted illumination map.
        """
        illum_map = self.ie(x)

        # Optionally detach: restorer uses illum_map for forward computation
        # but gradients don't flow back to IE through the restorer path.
        # IE still gets gradients from illum_consist and illum_smooth losses.
        illum_for_restorer = illum_map.detach() if detach_illum else illum_map

        enhanced = self.restorer(x, illum_for_restorer, tau,
                                 module_scale=module_scale)
        return enhanced, illum_map

    @classmethod
    def from_config(cls, cfg):
        """Construct MambaLLIE from a config dict (parsed from YAML).

        Args:
            cfg: dict with 'model' key containing architecture parameters.
        """
        m = cfg['model']
        return cls(
            channels=tuple(m['channels']),
            num_blocks=tuple(m['num_blocks']),
            bottleneck_blocks=m['bottleneck_blocks'],
            d_state=m['d_state'],
            expand=m['expand_ratio'],
            num_prompts=m['num_prompts'],
            ign_k=tuple(m.get('ign_k', [0, 0, 0])),
            bottleneck_ign_k=m.get('bottleneck_ign_k', 4),
            use_ia_ase=m.get('use_ia_ase', False),
            use_delta_b_mod=m.get('use_delta_b_mod', False),
            use_ign=m.get('use_ign', False),
            conditioning_mode=m.get('conditioning_mode'),
            conditioning_scope=m.get('conditioning_scope', 'all'),
            prompt_source=m.get('prompt_source', 'illum'),
        )
