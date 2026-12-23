"""
Rotation task: target is the input rotated by 90/180/270 degrees. Like flip,
this is an annotation-free probe task that tests whether models read the
spatial transformation off the in-context examples.
"""

from typing import Any, Dict, List, Optional
import torch

def _rot90(img: torch.Tensor, k: int) -> torch.Tensor:
    """Rotate a (3,H,W) tensor by ``k * 90`` degrees counter-clockwise."""
    return torch.rot90(img, k=k % 4, dims=(1, 2))

def build_rotation_sample(
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,
    context_imgs: Dict[int, torch.Tensor],
    angle_deg: int,
    query_rgb_raw: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Pair each image with its rotated version using a single, consistent angle."""
    if angle_deg not in (90, 180, 270):
        raise ValueError(f"angle_deg must be 90/180/270, got {angle_deg}")
    k = angle_deg // 90

    query = query_rgb
    target = _rot90(query_rgb, k=k)

    # raw/original-size target for query only; contexts intentionally skip raw
    target_raw = _rot90(query_rgb_raw, k=k) if query_rgb_raw is not None else None
    target_raw_shape = tuple(target_raw.shape[-2:]) if target_raw is not None else None

    contexts = []
    for ci in cidxs:
        clean_c = context_imgs[ci]
        rot_c = _rot90(clean_c, k=k)
        contexts.append({
            "index": ci,
            "image": clean_c,
            "target": rot_c,
            "target_raw": None,
            "target_raw_shape": None,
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
        "rotation_angle": angle_deg,
    }
