"""
Denoising task: noisy image as input, clean image as target. Both query and
context inputs are corrupted with the same noise process so the model learns
the mapping from in-context examples.
"""

from typing import Any, Callable, Dict, List, Optional
import torch


def build_denoising_sample(
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,
    context_imgs: Dict[int, torch.Tensor],
    apply_noise: Callable[[torch.Tensor, int, bool], Dict[str, Any]],
    query_rgb_raw: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Pair a noisy version of each image with the clean original as target.

    `apply_noise` is supplied by the dataset so the noise type/std and the
    deterministic per-index seed are configured consistently across query and
    contexts.
    """
    qn = apply_noise(query_rgb, qidx, True)
    query_noisy = qn["noisy"]

    target_raw = query_rgb_raw
    target_raw_shape = tuple(query_rgb_raw.shape[-2:]) if query_rgb_raw is not None else None

    contexts = []
    for ci in cidxs:
        clean_c = context_imgs[ci]
        cn = apply_noise(clean_c, ci, False)
        contexts.append({
            "index": ci,
            "image": cn["noisy"],
            "target": clean_c,
            "target_raw": None,
            "target_raw_shape": None,
        })

    return {
        "query": query_noisy,
        "target": query_rgb,
        "target_raw": target_raw,
        "target_raw_shape": target_raw_shape,
        "contexts": contexts,
        "label_map": None,
        "target_classes": None,
        "context_classes": None,
        "noise": qn.get("noise"),
        "noise_std": qn.get("std"),
    }