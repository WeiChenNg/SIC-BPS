"""Hilbert space-filling curve index generation for 2D grids.

Used by IGN to order pixels within illumination clusters while preserving
spatial locality better than raster scan.
"""

import functools

import torch


def _xy_to_hilbert_d(n, x, y):
    """Convert (x, y) coordinates to Hilbert curve distance for an n×n grid.

    Args:
        n: Grid size (must be power of 2).
        x, y: Coordinates in [0, n).
    Returns:
        d: Hilbert curve distance (index in the curve).
    """
    d = 0
    s = n // 2
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        # Rotate quadrant
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        s //= 2
    return d


@functools.lru_cache(maxsize=16)
def hilbert_curve_indices(H, W):
    """Generate Hilbert curve traversal indices for an H×W grid.

    For non-power-of-2 sizes, uses the smallest enclosing power-of-2 grid
    and filters to valid positions.

    Args:
        H: Grid height.
        W: Grid width.
    Returns:
        indices: LongTensor of shape (H*W,) — permutation giving Hilbert order.
    """
    # Use the larger dimension, rounded up to power of 2
    max_dim = max(H, W)
    n = 1
    while n < max_dim:
        n *= 2

    # Compute Hilbert distance for each (row, col) in the H×W grid
    positions = []
    for row in range(H):
        for col in range(W):
            d = _xy_to_hilbert_d(n, col, row)
            flat_idx = row * W + col
            positions.append((d, flat_idx))

    # Sort by Hilbert distance to get the traversal order
    positions.sort(key=lambda p: p[0])
    indices = torch.tensor([p[1] for p in positions], dtype=torch.long)
    return indices
