"""
Colorization task: input is the grayscale version of the image, target is the
original RGB. The benchmark pairs a gray query with gray-RGB context examples
so models predict color from contextual examples.
"""

from typing import Any, Callable, Dict, List, Optional
import torch

from .transforms import _to_gray3_chw

# Optional callable that returns the raw RGB image at original resolution
# (used to keep a high-res ground-truth target for evaluation/visualization).
RawRgbLoader = Optional[Callable[[int], Optional[torch.Tensor]]]

def build_colorization_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,                # resized (3,H,W) float [0,1]
    query_rgb_raw: Optional[torch.Tensor],  # raw (3,Hraw,Wraw) float [0,1]
    context_imgs: Dict[int, torch.Tensor],  # ci -> resized (3,H,W)
    load_context_raw_rgb: RawRgbLoader = None,
) -> Dict[str, Any]:
    """Pair a luminance-only input with the original RGB as supervision target."""
    # input is the same image converted to 3-channel grayscale; target keeps the original colors
    query = _to_gray3_chw(query_rgb)
    target = query_rgb
    target_raw = query_rgb_raw
    target_raw_shape = tuple(query_rgb_raw.shape[-2:]) if query_rgb_raw is not None else None

    contexts: List[Dict[str, Any]] = []
    for ci in cidxs:
        if ci not in context_imgs:
            continue
        c_rgb = context_imgs[ci]

        c_rgb_raw = load_context_raw_rgb(ci) if load_context_raw_rgb is not None else None
        c_rgb_raw_shape = tuple(c_rgb_raw.shape[-2:]) if c_rgb_raw is not None else None

        contexts.append({
            "index": ci,
            "image": _to_gray3_chw(c_rgb),
            "target": c_rgb,
            "target_raw": c_rgb_raw,
            "target_raw_shape": c_rgb_raw_shape,
        })

    return {
        "query": query,
        "target": target,
        "target_raw": target_raw,
        "target_raw_shape": target_raw_shape,
        "contexts": contexts,
        "label_map": None,
        "target_classes": None,
        "context_classes": None,
    }
