"""
Module-level Turbo LUT used to visualize float depth tensors as RGB. This
lives here (separate from ``tasks/depth.py``) so non-task code -- e.g.
``labels.mask_to_rgb`` -- can render depth without importing the full task.
"""

import numpy as np
import torch
from matplotlib import colormaps as cm

def get_turbo_lut(n: int = 256) -> torch.Tensor:
    """Build an ``(n,3)`` Turbo color lookup table."""
    turbo = cm.get_cmap("turbo")
    xs = np.linspace(0.0, 1.0, n)
    colors = turbo(xs)[:, :3]
    return torch.from_numpy(colors).float()

TURBO_LUT = get_turbo_lut(256)

def depth_to_turbo(x: torch.Tensor) -> torch.Tensor:
    """Per-image normalize an (H,W) depth tensor to [0,1] and color-map it through Turbo."""
    x = x.to(torch.float32)
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    idx = (x * (TURBO_LUT.shape[0] - 1)).round().long()
    rgb = TURBO_LUT[idx]                 # (H,W,3)
    return rgb.permute(2, 0, 1).contiguous()
