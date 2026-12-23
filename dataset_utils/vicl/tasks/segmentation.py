"""
Segmentation task: integer label map per pixel becomes a (3,H,W) image target,
either palette-colored RGB (``target_mode='rgb'``) or evenly-spaced grayscale
(``target_mode='grayscale'``). Both encodings are reversible, so the same
prediction can be decoded back to class IDs for IoU/accuracy evaluation.

The list of classes present in the query and the union over contexts is also
returned so downstream code can score only the classes a model could plausibly
predict from the in-context examples.
"""

from typing import Any, Callable, Dict, List, Optional
import torch

from .labels import mask_to_rgb, class_to_gray_levels, labels_to_grayscale3

LoadTarget = Callable[[int], Optional[torch.Tensor]]
GetPresent = Callable[[Optional[torch.Tensor]], torch.Tensor]

def build_segmentation_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,                 # resized (3,H,W)
    context_imgs: Dict[int, torch.Tensor],   # ci -> resized (3,H,W)
    load_target_resized: LoadTarget,         # returns (H,W) long internal IDs (already remapped+resized)
    load_target_raw: LoadTarget,             # returns (Hraw,Wraw) long internal IDs (already remapped)
    get_present_class_ids: GetPresent,       # ignores 255; clips to [0,num_classes)
    color_palette: torch.Tensor,             # (C,3) float [0,1]
    num_classes: Optional[int],
    target_mode: str="rgb",
) -> Dict[str, Any]:
    """Render the integer label map as a (3,H,W) RGB/grayscale image used as the model's target.

    Also returns the raw-resolution numeric label map (``label_map``) and the
    list of class IDs present in the query and contexts so evaluation code can
    restrict scoring to classes the model could see in-context.
    """
    # ---- numeric label maps (resized for supervision, raw for eval/viz) ----
    t_lbl_resized = load_target_resized(qidx)
    t_lbl_raw = load_target_raw(qidx)

    if t_lbl_resized is None:
        raise ValueError(f"[build_segmentation_sample] No segmentation label for query index {qidx}")

    query = query_rgb
    levels01 = class_to_gray_levels(int(num_classes or 256), device=query_rgb.device)

    if target_mode == "grayscale":
        target = labels_to_grayscale3(t_lbl_resized, levels01)
    else:
        target = mask_to_rgb(t_lbl_resized, palette=color_palette, num_classes=num_classes)

    # eval/debug: numeric label map at original resolution (no color encoding)
    label_map = t_lbl_raw

    # raw-colored target image at original resolution (for visualization / hi-res eval)
    target_raw = None
    target_raw_shape = None
    if t_lbl_raw is not None:
        if target_mode == "grayscale":
            target_raw = labels_to_grayscale3(t_lbl_raw, levels01)
        else:
            target_raw = mask_to_rgb(t_lbl_raw, palette=color_palette, num_classes=num_classes)
        target_raw_shape = tuple(t_lbl_raw.shape)

    # classes present: compute from RAW to avoid losing tiny regions during resize
    q_ids = get_present_class_ids(t_lbl_raw)
    target_classes = [int(x) for x in q_ids.tolist()] if q_ids.numel() > 0 else []

    # ---- contexts ----
    contexts: List[Dict[str, Any]] = []
    all_ctx_ids: List[torch.Tensor] = []

    for ci in cidxs:
        if ci not in context_imgs:
            continue

        c_lbl_resized = load_target_resized(ci)
        c_lbl_raw = load_target_raw(ci)

        if c_lbl_resized is None:
            continue

        if target_mode == "grayscale":
            c_tgt = labels_to_grayscale3(c_lbl_resized, levels01)
        else:
            c_tgt = mask_to_rgb(c_lbl_resized, palette=color_palette, num_classes=num_classes)


        c_tgt_raw = None
        c_tgt_raw_shape = None
        if c_lbl_raw is not None:
            if target_mode == "grayscale":
                c_tgt_raw = labels_to_grayscale3(c_lbl_raw, levels01)
            else:
                c_tgt_raw = mask_to_rgb(c_lbl_raw, palette=color_palette, num_classes=num_classes)
            c_tgt_raw_shape = tuple(c_lbl_raw.shape)

        # class IDs from RAW: nearest-resize can drop tiny regions, so compute
        # presence at original resolution (matches the query side).
        ctx_ids = get_present_class_ids(c_lbl_raw)
        if ctx_ids.numel() > 0:
            all_ctx_ids.append(ctx_ids)

        contexts.append({
            "index": ci,
            "image": context_imgs[ci],
            "target": c_tgt,
            "target_raw": c_tgt_raw,
            "target_raw_shape": c_tgt_raw_shape,
            "label_ids": ctx_ids,   # tensor (internal IDs)
        })

    if all_ctx_ids:
        ctx_union = torch.unique(torch.cat(all_ctx_ids))
        context_classes = [int(x) for x in ctx_union.tolist()]
    else:
        context_classes = []

    return {
        "query": query,
        "target": target,
        "target_raw": target_raw,
        "target_raw_shape": target_raw_shape,
        "contexts": contexts,
        "label_map": label_map,
        "target_classes": target_classes,
        "context_classes": context_classes,
        "seg_target_mode": target_mode
    }
