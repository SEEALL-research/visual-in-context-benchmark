"""
Flip task: target is the input image flipped horizontally or vertically.
Used as a sanity-check task that every model can attempt without any external
annotation, and that exposes whether models actually attend to the in-context
example direction.
"""

from typing import Any, Dict, List, Optional
import random
import torch


def _flip_rgb(rgb: torch.Tensor, mode: str) -> torch.Tensor:
    """Flip a (3,H,W) tensor along width (``horizontal``) or height (``vertical``)."""
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected rgb shape (3,H,W), got {tuple(rgb.shape)}")

    mode = mode.lower()
    if mode in ("h", "horizontal", "x"):
        return torch.flip(rgb, dims=[2])  # flip width
    if mode in ("v", "vertical", "y"):
        return torch.flip(rgb, dims=[1])  # flip height
    raise ValueError(f"Unknown flip mode: {mode}")


def build_flip_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,
    context_imgs: Dict[int, torch.Tensor],
    flip_mode: str = "horizontal",
    seed: int = 0,
    query_rgb_raw: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Pair each image with its flipped version; ``random`` picks H/V deterministically per query."""
    fm = flip_mode.lower().strip()
    if fm in ("rand", "random"):
        # deterministic per (seed, query) so the same item always gets the same axis
        rng = random.Random(seed * 1000003 + qidx * 9176)
        fm = "horizontal" if rng.random() < 0.5 else "vertical"
    elif fm in ("h", "horizontal", "x"):
        fm = "horizontal"
    elif fm in ("v", "vertical", "y"):
        fm = "vertical"
    else:
        raise ValueError(f"flip_mode must be horizontal/vertical/random, got {flip_mode}")

    target = _flip_rgb(query_rgb, fm)

    # raw/original-size target for corresponding query
    target_raw = _flip_rgb(query_rgb_raw, fm) if query_rgb_raw is not None else None
    target_raw_shape = tuple(target_raw.shape[-2:]) if target_raw is not None else None

    contexts = []
    for ci in cidxs:
        img = context_imgs[ci]
        contexts.append({
            "index": ci,
            "image": img,
            "target": _flip_rgb(img, fm),
            "target_raw": None,           # keep None
            "target_raw_shape": None,
        })

    return {
        "query": query_rgb,
        "target": target,
        "target_raw": target_raw,
        "target_raw_shape": target_raw_shape,
        "contexts": contexts,
        "label_map": None,
        "target_classes": None,
        "context_classes": None,
        "flip_mode": fm,
    }