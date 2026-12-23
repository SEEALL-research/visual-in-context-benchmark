"""
Image / mask / depth / edge transforms used to bring every input to the model
resolution while preserving the semantics specific to each modality:

* RGB images use BICUBIC resize (smooth signal).
* Class label masks use NEAREST resize (must not invent new label values).
* Depth maps are normalized per-image to [0,1].
* Edge maps are downsampled with adaptive max-pool to preserve thin features
  that bilinear/bicubic resizing would smear out.
"""

from typing import Any
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

def default_image_transform(img: Image.Image, size: int = 224) -> torch.Tensor:
    """RGB PIL image -> (3,size,size) float tensor in [0,1]."""
    img = img.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = torch.from_numpy(np.array(img)).float() / 255.0
    return arr.permute(2, 0, 1)

def default_mask_transform(mask: Image.Image, size: int = 224) -> torch.Tensor:
    """Integer label mask -> (size,size) long tensor (NEAREST resize keeps class IDs intact)."""
    mask = mask.convert("L").resize((size, size), Image.NEAREST)
    arr = torch.from_numpy(np.array(mask)).long()
    return arr

def default_depth_transform(depth: Image.Image, size: int = 224) -> torch.Tensor:
    """PIL depth (any 16-bit/I/L mode) -> (size,size) float tensor min-max normalized to [0,1]."""
    depth = depth.convert("I") if depth.mode not in ("I", "I;16", "L") else depth
    depth = depth.resize((size, size), Image.BILINEAR)
    arr = np.array(depth).astype(np.float32)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min())
    else:
        arr = arr * 0.0
    return torch.from_numpy(arr)

def depth_to_chw(x: Any) -> torch.Tensor:
    """Add a channel dim so a (H,W) depth tensor/array becomes (1,H,W) float."""
    if torch.is_tensor(x):
        return x.unsqueeze(0).float()
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).unsqueeze(0).float()
    raise ValueError("unsupported depth type")

def _to_gray3_chw(x: torch.Tensor) -> torch.Tensor:
    """Luminance grayscale (Rec. 601) replicated to 3 channels -- input shape for colorization."""
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError("Expected CHW tensor with 3 channels.")
    r, g, b = x[0], x[1], x[2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.unsqueeze(0).repeat(3, 1, 1)

def _to_chw01(x: Any) -> torch.Tensor:
    """Coerce a PIL/np/tensor input into a (3,H,W) float tensor in [0,1]."""
    if isinstance(x, Image.Image):
        arr = np.array(x.convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            a = (a - a.min()) / (a.max() - a.min() + 1e-12)
            a = np.repeat(a[..., None], 3, axis=-1)
        if a.ndim == 3 and a.shape[-1] in (1, 3):
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 1) * 255.0
            a = a.astype(np.uint8)
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            t = torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
            return t
        if a.ndim == 3 and a.shape[0] in (1, 3):
            t = torch.from_numpy(a)
            if t.dtype != torch.float32:
                t = (t.float() / 255.0) if t.max() > 1.0 else t.float()
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            return t

    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.dtype != torch.float32:
            t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t

    raise ValueError(f"Unsupported type for _to_chw01: {type(x)}")

def default_inpaint_mask_transform(mask: Image.Image, size: int = 224, threshold: int = 128) -> torch.Tensor:
    """Binarize a grayscale mask at ``threshold`` -- 1 marks pixels to inpaint."""
    m = mask.convert("L").resize((size, size), Image.NEAREST)
    arr = np.array(m, dtype=np.uint8)
    bin_mask = (arr >= threshold).astype(np.float32)
    return torch.from_numpy(bin_mask)

def default_edge_transform(edge: Image.Image, size: int = 224) -> torch.Tensor:
    """Downsample an edge map to ``size`` via per-channel adaptive max-pool.

    Max-pool (instead of bicubic/bilinear) is what keeps single-pixel edges
    from being averaged into the background at the model resolution.
    Returns ``(3, size, size)`` float in ``[0,1]``.
    """
    # raw -> tensor (3,H,W) in [0,1]
    arr = np.array(edge.convert("RGB"), dtype=np.uint8)          # (H,W,3)
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0   # (3,H,W)

    # ONLY downsample op: maxpool to model size (per-channel)
    t = t.unsqueeze(0)                                           # (1,3,H,W)
    t = F.adaptive_max_pool2d(t, output_size=(size, size))        # (1,3,size,size)
    return t.squeeze(0).contiguous()                              # (3,size,size)
    