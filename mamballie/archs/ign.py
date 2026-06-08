"""Illumination-Guided Neighboring (IGN).

Replaces MambaIRv2's SGN (Semantic Guided Neighboring) with illumination-based
pixel reordering. Groups pixels by illumination cluster, orders within clusters
by Hilbert curve, and inserts learnable separation tokens at boundaries.

Uses the same vectorized sort-based approach as MambaIRv2's SGN for efficiency
and gradient flow.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.hilbert import hilbert_curve_indices


def _index_reverse(index):
    """Compute inverse permutation. Vectorized version of MambaIRv2's index_reverse."""
    B, L = index.shape
    index_r = torch.zeros_like(index)
    ind = torch.arange(L, device=index.device).unsqueeze(0).expand(B, -1)
    index_r.scatter_(1, index, ind)
    return index_r


def _gather_by_index(x, index):
    """Gather sequence elements by index, handling feature dimension.

    Args:
        x: (B, L, D) features.
        index: (B, L) permutation indices.
    Returns:
        gathered: (B, L, D) reordered features.
    """
    D = x.shape[-1]
    return torch.gather(x, dim=1, index=index.unsqueeze(-1).expand(-1, -1, D))


class IGN(nn.Module):
    """Illumination-Guided Neighboring module.

    Reorders the scan sequence so similarly-lit pixels are adjacent,
    reducing Mamba's long-range decay problem for illumination-related features.

    Uses MambaIRv2-style sort-based reordering for efficiency:
    1. Assign each pixel a cluster via Gumbel-Softmax
    2. Sort by cluster assignment (stable sort preserves within-cluster order)
    3. Hilbert curve provides the base spatial order (instead of raster)
    """

    def __init__(self, K, dim):
        """
        Args:
            K: Number of illumination clusters (2 or 4).
            dim: Feature dimension (hidden dim of SSM input).
        """
        super().__init__()
        self.K = K
        self.dim = dim

        # Learnable cluster centers, initialized uniformly in [0, 1]
        centers = torch.linspace(0, 1, K + 2)[1:-1]  # exclude endpoints
        self.cluster_centers = nn.Parameter(centers)

        # Separation token MLP — transforms hidden state at group boundaries
        self.sep_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim),
        )

    def forward(self, x, illum_flat, tau, H, W):
        """Reorder sequence by illumination clusters with Hilbert intra-cluster order.

        Args:
            x: (B, L, D) — flattened feature sequence in raster order.
            illum_flat: (B, L, 1) — illumination value per token.
            tau: float — Gumbel-Softmax temperature (anneals 1.0 → 0.1).
            H, W: spatial dimensions (L = H * W).
        Returns:
            x_reordered: (B, L, D) — reordered sequence.
            sort_indices_reverse: (B, L) — indices to restore original order.
        """
        B, L, D = x.shape
        device = x.device

        # Step 0: move the raster sequence into Hilbert order so the stable sort
        # preserves Hilbert locality within each illumination cluster.
        hilbert_index = hilbert_curve_indices(H, W).to(device)
        hilbert_index = hilbert_index.unsqueeze(0).expand(B, -1)
        x_hilbert = _gather_by_index(x, hilbert_index)
        illum_hilbert = torch.gather(illum_flat, dim=1, index=hilbert_index.unsqueeze(-1))

        # Step 1: Compute cluster assignments in Hilbert order.
        illum = illum_hilbert.squeeze(-1)  # (B, L)
        centers = self.cluster_centers  # (K,)

        # Squared distance to each cluster center: (B, L, K)
        dists = (illum.unsqueeze(-1) - centers.unsqueeze(0).unsqueeze(0)) ** 2
        logits = -dists / (tau + 1e-8)

        if self.training:
            # Training keeps the straight-through Gumbel path for gradients.
            assignments = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
            cluster_ids = assignments.argmax(dim=-1)  # (B, L)
        else:
            # Evaluation must be deterministic; stochastic Gumbel sampling makes
            # validation/test PSNR fluctuate wildly and can collapse metrics.
            cluster_ids = logits.argmax(dim=-1)  # (B, L)

        # Step 2: Sort by cluster assignment. Stable sorting preserves the
        # existing Hilbert order within each cluster.
        _, sort_indices_hilbert = torch.sort(cluster_ids, dim=-1, stable=True)
        sort_indices = torch.gather(hilbert_index, dim=1, index=sort_indices_hilbert)
        sort_indices_reverse = _index_reverse(sort_indices)

        # Step 3: Reorder features by cluster
        x_reordered = _gather_by_index(x, sort_indices)

        # Step 4: Apply separation tokens at cluster boundaries (out-of-place)
        sorted_cluster_ids = torch.gather(cluster_ids, dim=1, index=sort_indices_hilbert)
        boundaries = torch.zeros(B, L, dtype=torch.bool, device=device)
        boundaries[:, 1:] = (sorted_cluster_ids[:, 1:] != sorted_cluster_ids[:, :-1])

        if boundaries.any():
            # Out-of-place: clone, transform boundary tokens, combine
            sep_output = self.sep_mlp(x_reordered[boundaries])
            x_reordered = x_reordered.clone()
            x_reordered[boundaries] = sep_output

        return x_reordered, sort_indices, sort_indices_reverse


def ign_inverse_reorder(x, inverse_indices):
    """Restore original spatial order after SSM scan on reordered sequence.

    Args:
        x: (B, L, D) — SSM output in reordered sequence.
        inverse_indices: (B, L) — inverse permutation indices.
    Returns:
        x_restored: (B, L, D) — features back in original order.
    """
    return _gather_by_index(x, inverse_indices)
