"""
Generic image-to-image builder used for tasks where the target is itself an
RGB image already rendered on disk (object detection boxes drawn on canvas,
edge maps, style-transferred images, keypoint visualizations, object-removal
inpainted images). The builder simply pairs the resized input/target for
supervision and keeps the raw target around for evaluation.
"""

from typing import Any, Dict, List, Optional, Callable
import torch

LoadTarget = Callable[[int], Optional[torch.Tensor]]

def build_img2img_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,
    context_imgs: Dict[int, torch.Tensor],
    load_target_resized: LoadTarget,   # resized target (model supervision)
    load_target_raw: LoadTarget,       # original-resolution target (CHW, or HW for numeric tasks)
) -> Dict[str, Any]:
    """Assemble (input, pre-rendered target) pairs for tasks whose GT is already an image.

    Raises ``FileNotFoundError`` if any required target is missing -- these
    tasks have no synthetic fallback because the target encodes the annotation.
    """
    # resized model target
    tgt_q = load_target_resized(qidx)
    if tgt_q is None:
        raise FileNotFoundError(f"[img2img] Missing resized target for query index {qidx}")

    # raw/original GT from target_dir_idx
    tgt_q_raw = load_target_raw(qidx)
    if tgt_q_raw is None:
        raise FileNotFoundError(f"[img2img] Missing raw target for query index {qidx}")
    tgt_q_raw_shape = tuple(tgt_q_raw.shape[-2:])

    contexts = []
    for ci in cidxs:
        tgt_c = load_target_resized(ci)
        if tgt_c is None:
            raise FileNotFoundError(f"[img2img] Missing resized target for context index {ci}")

        contexts.append(
            {
                "index": ci,
                "image": context_imgs[ci],   # resized input
                "target": tgt_c,             # resized target
                "target_raw": None,
                "target_raw_shape": None,
            }
        )

    return {
        "query": query_rgb,
        "target": tgt_q,
        "target_raw": tgt_q_raw,                 # original-resolution from target_dir_idx
        "target_raw_shape": tgt_q_raw_shape,     # shape: (Hraw, Wraw)
        "contexts": contexts,
        "label_map": None,
        "target_classes": None,
        "context_classes": None,
    }
