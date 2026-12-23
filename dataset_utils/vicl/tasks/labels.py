"""
Helpers that turn arbitrary label/mask/depth tensors into the standardized
``(3,H,W)`` RGB image that the VICL pipeline uses as the target for every task.
This is what allows different model architectures to be evaluated under the
same image-to-image protocol.
"""

from typing import Any, Optional
import numpy as np
import torch
from PIL import Image

from .palettes import hash_palette
from .transforms import _to_chw01
from .viz import depth_to_turbo

def mask_to_rgb(mask: Any, palette: Optional[torch.Tensor] = None, num_classes: Optional[int] = None) -> torch.Tensor:
    """Render any mask/label representation as a (3,H,W) RGB image.

    Handles per-class logits (CHW, C>3), integer label maps (HW), float depth
    (HW), and RGB inputs (CHW or HWC). Used to bring every task's GT/prediction
    into a single image space for unified evaluation.
    """
    if isinstance(mask, Image.Image):
        mask = torch.from_numpy(np.array(mask))
    elif isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)
    elif not torch.is_tensor(mask):
        raise ValueError(f"mask_to_rgb: unsupported input type {type(mask)}")

    t = mask.detach().cpu()

    if t.ndim == 3 and t.shape[0] > 3:
        lbl = t.argmax(dim=0).long()
        pal = palette if palette is not None else hash_palette(max(int(lbl.max()) + 1, num_classes or 0, 256))
        rgb = pal[lbl.clamp(min=0, max=pal.shape[0] - 1)]
        return rgb.permute(2, 0, 1).contiguous()

    if t.ndim == 2 and not t.is_floating_point():
        lbl = t.long()
        pal = palette if palette is not None else hash_palette(max(int(lbl.max()) + 1, num_classes or 0, 256))
        rgb = pal[lbl.clamp(min=0, max=pal.shape[0] - 1)]
        return rgb.permute(2, 0, 1).contiguous()

    if t.ndim == 2 and t.is_floating_point():
        return depth_to_turbo(t)

    if t.ndim == 3 and t.shape[0] in (1, 3):
        if t.dtype != torch.float32:
            t = t.float()
            if t.max() > 1.0:
                t = t / 255.0
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t.clamp(0, 1)

    if t.ndim == 3 and t.shape[-1] in (1, 3):
        return _to_chw01(t)

    raise ValueError(f"mask_to_rgb: unsupported tensor shape {tuple(t.shape)}")

def class_to_gray_levels(num_classes: int, device=None) -> torch.Tensor:
    """Evenly spaced gray levels in [0,1], one per class -- the alphabet for the grayscale segmentation target."""
    if num_classes <= 1:
        return torch.tensor([0.0], device=device)
    return torch.linspace(0.0, 1.0, steps=num_classes, device=device)

def labels_to_grayscale3(lbl_hw: torch.Tensor, levels01: torch.Tensor) -> torch.Tensor:
    """Map an (H,W) integer label map to a (3,H,W) grayscale image (each class -> one gray level)."""
    g = levels01[lbl_hw.long().clamp(0, levels01.numel() - 1)]  # (H,W)
    return g.unsqueeze(0).repeat(3, 1, 1)                       # (3,H,W)

def grayscale3_to_labels(gray: torch.Tensor, levels01: torch.Tensor) -> torch.Tensor:
    """Inverse of ``labels_to_grayscale3``: snap each pixel to the nearest class gray level."""
    if gray.ndim == 3:
        g = gray[0]
    elif gray.ndim == 2:
        g = gray
    else:
        raise ValueError(f"expected (3,H,W) or (H,W), got {tuple(gray.shape)}")

    g = g.detach().float()
    if g.max() > 1.0 + 1e-6:  # handle 0..255
        g = g / 255.0
    g = g.clamp(0.0, 1.0)

    dist = (g.unsqueeze(-1) - levels01.view(1, 1, -1)).abs()
    return dist.argmin(dim=-1).long()

def grayscale_to_rgb_chw(gray: torch.Tensor, palette01: torch.Tensor) -> torch.Tensor:
    """Decode a grayscale label image to its palette-colored RGB rendering."""
    C = int(palette01.shape[0])
    levels01 = class_to_gray_levels(C, device=gray.device)
    lbl = grayscale3_to_labels(gray, levels01)
    rgb = palette01[lbl.clamp(0, C - 1)]          # (H,W,3)
    return rgb.permute(2, 0, 1).contiguous()      # (3,H,W)