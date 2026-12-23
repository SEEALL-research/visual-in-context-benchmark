"""
Inpainting task: a procedural mask hides a region of the image and the model
must recover the original pixels. Using the same mask across the contexts
(``same_context_mask=True``) makes the in-context demonstration regular so the
benchmark isolates inpainting quality from mask variability.
"""

from typing import Any, Callable, Dict, List, Optional
import torch

RawRgbLoader = Optional[Callable[[int], Optional[torch.Tensor]]]
MaskGen = Callable[[int], torch.Tensor]  # fn(index)->(H,W) float {0,1}

def build_inpainting_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,                # resized (3,H,W)
    query_rgb_raw: Optional[torch.Tensor],  # raw (3,Hraw,Wraw) or None
    context_imgs: Dict[int, torch.Tensor],  # ci -> resized (3,H,W)
    gen_mask: MaskGen,
    same_context_mask: bool,
    inpaint_fill_value: float,
    load_context_raw_rgb: RawRgbLoader = None,
) -> Dict[str, Any]:
    """Mask out a region of the query/contexts and use the unmasked image as target.

    The mask is filled with ``inpaint_fill_value`` (e.g. 0) so masked regions
    look identical across query and contexts.
    """
    # query: apply procedural mask
    q_mask = gen_mask(qidx)                          # (H,W) float {0,1}
    m3 = q_mask.unsqueeze(0).expand_as(query_rgb)    # broadcast mask across channels
    fill = torch.full_like(query_rgb, float(inpaint_fill_value))

    query = query_rgb * (1.0 - m3) + fill * m3       # masked input the model sees
    target = query_rgb                                # full image is the supervision target
    target_raw = query_rgb_raw
    target_raw_shape = tuple(query_rgb_raw.shape[-2:]) if query_rgb_raw is not None else None

    contexts: List[Dict[str, Any]] = []
    for ci in cidxs:
        if ci not in context_imgs:
            continue
        c_rgb = context_imgs[ci]

        c_mask = q_mask if same_context_mask else gen_mask(ci)
        c_m3 = c_mask.unsqueeze(0).expand_as(c_rgb)
        c_fill = torch.full_like(c_rgb, float(inpaint_fill_value))
        c_masked = c_rgb * (1.0 - c_m3) + c_fill * c_m3

        c_rgb_raw = load_context_raw_rgb(ci) if load_context_raw_rgb is not None else None
        c_rgb_raw_shape = tuple(c_rgb_raw.shape[-2:]) if c_rgb_raw is not None else None

        contexts.append({
            "index": ci,
            "image": c_masked,
            "target": c_rgb,
            "target_raw": c_rgb_raw,
            "target_raw_shape": c_rgb_raw_shape,
            "mask": c_mask,   # (H,W)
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
