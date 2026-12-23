from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# ------------------ segmentation palette ------------------

_SEG_PALETTE_255: Optional[torch.Tensor] = None

def set_segmentation_palette(palette_255: torch.Tensor) -> None:
    """
    Set the global segmentation palette used by segmentation eval.

    This is a module-level singleton; call once during pipeline setup before
    any segmentation evaluation runs. The palette is read by
    ``eval_segmentation_sample`` via ``get_segmentation_palette()``.

    Args:
        palette_255: (C, 3) tensor or array of RGB colors, either in 0..255 or
            0..1 — values ≤ 1.0 are auto-scaled to 0..255 before storage.
    """
    global _SEG_PALETTE_255
    p = palette_255
    if not torch.is_tensor(p):
        p = torch.tensor(p)
    p = p.float()
    if p.max() <= 1.0 + 1e-6:
        p = p * 255.0
    _SEG_PALETTE_255 = p

def get_segmentation_palette() -> torch.Tensor:
    """
    Return the globally-set segmentation palette (C, 3) in 0..255.

    Raises RuntimeError if ``set_segmentation_palette`` has not been called yet.
    """
    if _SEG_PALETTE_255 is None:
        raise RuntimeError("Call set_segmentation_palette(...) first.")
    return _SEG_PALETTE_255

# ------------------ generic tensor helpers ------------------

def _ensure_chw01(x: Any) -> torch.Tensor:
    """
    Normalize any image-like input to a (3, H, W) float32 tensor in [0, 1].

    Handles the following input layouts automatically:
    - (H, W) grayscale  → broadcast to (3, H, W)
    - (H, W, 3) HWC     → permuted to (3, H, W)
    - (3, H, W) CHW     → used as-is
    - (1, H, W)         → broadcast to (3, H, W)
    - numpy arrays       → converted via torch.from_numpy
    - uint8 / 0-255 data → divided by 255

    The HWC vs CHW decision uses the heuristic: if the last dim is 3
    *and* the first dim is not 1 or 3, the tensor is assumed to be HWC.
    This holds for typical images where H and W are well above 3.

    Args:
        x: numpy array or torch tensor, 2D or 3D, any value range.

    Returns:
        (3, H, W) float32 tensor clamped to [0, 1].
    """
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif torch.is_tensor(x):
        t = x.detach().cpu()
    else:
        raise TypeError(f"_ensure_chw01: unsupported type {type(x)}")

    if t.ndim == 2:
        # HW -> 1HW -> 3HW
        t = t.unsqueeze(0)

    if t.ndim != 3:
        raise ValueError(f"_ensure_chw01 expects 2D/3D input, got {tuple(t.shape)}")

    # HWC -> CHW: last dim == 3 and first dim is a spatial size (not 1 or 3)
    if t.shape[-1] == 3 and t.shape[0] not in (1, 3):
        t = t.permute(2, 0, 1).contiguous()

    # ensure float
    if t.dtype != torch.float32:
        t = t.float()

    # uint8 / 0-255 range → normalize to [0, 1]
    if t.max() > 1.05:
        t = (t / 255.0)

    # if 1ch -> 3ch
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)

    return t.clamp(0.0, 1.0)

def _ensure_depth_1hw(x: Any) -> torch.Tensor:
    """
    Convert a numeric depth map to a (1, H, W) float32 tensor.

    Accepted layouts: (H, W), (1, H, W), or (H, W, 1). Values are kept
    as-is (metric depth, not normalized). NaN/Inf are preserved so callers
    can build validity masks downstream.

    Args:
        x: numpy array or torch tensor representing metric depth.

    Returns:
        (1, H, W) float32 tensor.
    """
    if x is None:
        raise ValueError("_ensure_depth_1hw: got None")

    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    elif torch.is_tensor(x):
        t = x.detach().cpu()
    else:
        raise TypeError(f"_ensure_depth_1hw: unsupported type {type(x)}")

    # (H, W, 1) HWC with single channel → (1, H, W)
    if t.ndim == 3 and t.shape[-1] == 1 and t.shape[0] not in (1,):
        t = t.permute(2, 0, 1).contiguous()

    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3 or t.shape[0] != 1:
        raise ValueError(f"_ensure_depth_1hw expects (H,W) or (1,H,W), got {tuple(t.shape)}")

    return t.float()

def _resize_to_match(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """
    Resize ``pred`` to the spatial size of ``tgt`` using bilinear interpolation.

    Args:
        pred: (C, H_p, W_p) float tensor — model prediction.
        tgt:  (C, H_t, W_t) float tensor — ground truth (only shape is used).

    Returns:
        pred resized to (C, H_t, W_t). Returns pred unchanged if sizes already match.
        ``align_corners=False`` is used to match standard image-resize conventions.
    """
    if pred.shape[-2:] == tgt.shape[-2:]:
        return pred
    H_tgt, W_tgt = tgt.shape[-2:]
    x = pred.unsqueeze(0).float()
    x_resized = F.interpolate(x, size=(H_tgt, W_tgt), mode="bilinear", align_corners=False)
    return x_resized.squeeze(0)

def resize_labels_nearest(lbl_hw: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
    """
    Resize an integer label map using nearest-neighbour interpolation.

    Nearest-neighbour is required here: bilinear interpolation would produce
    fractional label IDs that do not correspond to any valid class.

    Args:
        lbl_hw: (H, W) long tensor of integer class labels.
        out_hw: (H_out, W_out) target spatial size.

    Returns:
        (H_out, W_out) long tensor.
    """
    if lbl_hw.ndim != 2:
        raise ValueError(f"resize_labels_nearest expects (H,W), got {tuple(lbl_hw.shape)}")

    H_out, W_out = out_hw
    x = lbl_hw.unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)
    x_resized = F.interpolate(x, size=(H_out, W_out), mode="nearest")
    return x_resized.squeeze(0).squeeze(0).long()

def seg_cmap_to_palette(seg_cmap: dict[int, tuple[int, int, int]]) -> torch.Tensor:
    """
    Convert a class-ID → RGB color map to a dense palette tensor.

    Args:
        seg_cmap: mapping from integer class ID to (R, G, B) tuple in 0..255.
            Class IDs do not need to be contiguous; gaps are left as black (0, 0, 0).

    Returns:
        (C, 3) float32 tensor in 0..255, where C = max(class_id) + 1.
    """
    num_classes = max(seg_cmap.keys()) + 1
    pal = torch.zeros((num_classes, 3), dtype=torch.float32)
    for cid, (r, g, b) in seg_cmap.items():
        pal[cid] = torch.tensor([r, g, b], dtype=torch.float32)
    return pal  # (C,3)

# ------------------ context logging helpers ------------------

def _compute_used_contexts(sample: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """
    Determine which in-context support examples were actually used for this query.

    Reads optional meta keys injected by the evaluation wrapper:
        ``_vicl_use_multi_context`` (bool)  — True when multi-shot eval is active.
        ``_vicl_num_support``       (int)   — number of support shots requested.
        ``_vicl_context_idx``       (int)   — which single context to use (0-indexed).

    Fallback chain:
    1. Multi-context mode: use up to min(len(contexts), num_support, 7) contexts.
       The hard cap of 7 prevents unbounded logging columns in the result CSV.
    2. Single-context mode: use contexts[context_idx].
    3. If contexts list is empty or too short: return ([], []).

    Args:
        sample: the evaluation sample dict, expected to have a ``"contexts"`` key.

    Returns:
        (used_ctxs, used_ids) where ``used_ctxs`` is a list of context dicts and
        ``used_ids`` is a list of their IDs (extracted from query_index / index / id).
    """
    ctxs = sample.get("contexts", [])
    if not isinstance(ctxs, (list, tuple)):
        ctxs = []

    use_multi = bool(sample.get("_vicl_use_multi_context", False))
    num_support = int(sample.get("_vicl_num_support", 1))
    context_idx = int(sample.get("_vicl_context_idx", 0))

    def ctx_id(ctx: Dict[str, Any]):
        return ctx.get("query_index") or ctx.get("index") or ctx.get("id")

    if use_multi and num_support > 1:
        # Cap at 7 to avoid unbounded logging columns in output CSVs.
        k = min(len(ctxs), num_support, 7)
        used_ctxs = list(ctxs[:k])
        used_ids = [ctx_id(c) for c in used_ctxs]
        return used_ctxs, used_ids

    if len(ctxs) > context_idx:
        used = [ctxs[context_idx]]
        return used, [ctx_id(used[0])]

    return [], []

def _attach_context_logging(row: Dict[str, Any], sample: Dict[str, Any]) -> None:
    """
    Append context-ID columns to a result row dict in-place.

    Adds ``num_ctx`` (int) and ``ctx0``, ``ctx1``, … keys derived from the
    contexts that were actually used, as determined by ``_compute_used_contexts``.
    All task eval functions call this at the end so every CSV row records which
    support examples drove the prediction.

    Args:
        row:    result dict being built (mutated in-place).
        sample: evaluation sample dict containing context metadata.
    """
    _, used_ids = _compute_used_contexts(sample)
    row["num_ctx"] = len(used_ids)
    for j, cid in enumerate(used_ids):
        row[f"ctx{j}"] = cid
