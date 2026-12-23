from typing import Any, Dict, Optional, List, Tuple, Union

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from . import common
from .common import _ensure_chw01, resize_labels_nearest, _compute_used_contexts
from dataset_utils.vicl.tasks.labels import (
    class_to_gray_levels,
    grayscale3_to_labels,
    labels_to_grayscale3,
)

# ------------------ segmentation helpers ------------------

def labels_to_rgb_chw(labels: torch.Tensor, palette_255: torch.Tensor) -> torch.Tensor:
    """
    labels: (H,W) long
    palette_255: (C,3) in 0..255 or 0..1
    returns: (3,H,W) float in 0..1
    """
    if labels.ndim != 2:
        raise ValueError(f"labels_to_rgb_chw expects (H,W), got {tuple(labels.shape)}")

    pal = palette_255
    if not torch.is_tensor(pal):
        pal = torch.tensor(pal)
    pal = pal.float()
    if pal.max() > 1.0 + 1e-6:
        pal = pal / 255.0

    lbl = labels.long().cpu().clamp(min=0, max=pal.shape[0] - 1)
    rgb = pal[lbl]  # (H,W,3)
    return rgb.permute(2, 0, 1).contiguous()


def rgb_mask_to_labels(
    rgb_chw: torch.Tensor,
    palette_255: torch.Tensor,
    allowed_class_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    rgb_chw: (3,H,W) float in 0..1 or 0..255
    palette_255: (C,3) float in 0..255
    allowed_class_ids: optional subset of class ids to restrict decoding
    """
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3:
        raise ValueError(f"rgb_mask_to_labels expects (3,H,W), got {tuple(rgb_chw.shape)}")

    img = rgb_chw.detach().cpu().float()
    if img.max() <= 1.0 + 1e-6:
        img = img * 255.0

    H, W = img.shape[-2:]
    img_flat = img.view(3, -1).permute(1, 0)  # (N,3)

    pal = palette_255.detach().cpu().float()

    if allowed_class_ids is not None and allowed_class_ids.numel() > 0:
        allowed = allowed_class_ids.long().detach().cpu().view(-1)
        allowed = torch.unique(allowed)
        pal_sub = pal[allowed]  # (K,3)
        diff = img_flat[:, None, :] - pal_sub[None, :, :]
        dist2 = (diff ** 2).sum(dim=-1)
        sub_idx = dist2.argmin(dim=1)
        labels = allowed[sub_idx]
        return labels.view(H, W).long()

    diff = img_flat[:, None, :] - pal[None, :, :]
    dist2 = (diff ** 2).sum(dim=-1)
    return dist2.argmin(dim=1).view(H, W).long()


def restrict_labels_to_allowed_ids(pred_lbl: torch.Tensor, allowed: Optional[torch.Tensor]) -> torch.Tensor:
    """
    Map each predicted id to nearest allowed id (by absolute id distance).
    Useful for grayscale->labels decoding if you want the same "context restriction" idea.
    """
    if allowed is None or (torch.is_tensor(allowed) and allowed.numel() == 0):
        return pred_lbl

    a = allowed.detach().cpu().long().view(-1)
    a = torch.unique(a)
    if a.numel() == 0:
        return pred_lbl

    flat = pred_lbl.detach().cpu().long().view(-1, 1)     # (N,1)
    dist = (flat - a.view(1, -1)).abs()                   # (N,K)
    nn = dist.argmin(dim=1)
    out = a[nn].view_as(pred_lbl)
    return out


def jaccard_vicl(
    pred_lbl: torch.Tensor,
    tgt_lbl: torch.Tensor,
    num_classes: int,
):
    """
    Compute per-class Intersection-over-Union (Jaccard index) for semantic segmentation.

    Only classes that appear in the GT (``tgt_count > 0``) contribute to mean IoU.
    Classes predicted but absent from GT are set to NaN (false-positive-only case),
    so they do not inflate or deflate the mean — a class the model hallucinates
    simply does not count. Classes absent from both pred and GT are also NaN.

    Args:
        pred_lbl:    (H, W) long tensor of predicted class IDs.
        tgt_lbl:     (H, W) long tensor of GT class IDs.
        num_classes: total number of classes C (palette size).

    Returns:
        iou:       (C,) float32 — per-class IoU, NaN for absent/undefined classes.
        pred_count: (C,) float32 — predicted pixel count per class.
        tgt_count:  (C,) float32 — GT pixel count per class.
    """
    if pred_lbl.shape != tgt_lbl.shape:
        raise ValueError(f"Shape mismatch: {pred_lbl.shape} vs {tgt_lbl.shape}")

    pred = pred_lbl.view(-1).long()
    tgt  = tgt_lbl.view(-1).long()

    # Not "ignore index" — just keep evaluation well-defined for valid IDs.
    valid = (tgt >= 0) & (tgt < num_classes) & (pred >= 0) & (pred < num_classes)
    pred = pred[valid]
    tgt  = tgt[valid]

    same = pred == tgt
    inter = torch.bincount(pred[same], minlength=num_classes).float()
    pred_count = torch.bincount(pred, minlength=num_classes).float()
    tgt_count  = torch.bincount(tgt, minlength=num_classes).float()

    union = pred_count + tgt_count - inter

    iou = torch.empty(num_classes, dtype=torch.float32)
    iou[:] = float("nan")

    nonzero = union > 0
    iou[nonzero] = inter[nonzero] / union[nonzero]

    false_positive = (tgt_count == 0) & (pred_count > 0)
    iou[false_positive] = float("nan")

    return iou, pred_count, tgt_count


def hungarian_kmeans_miou(pred_img: torch.Tensor, tgt_lbl: torch.Tensor, seed: int = 0) -> Tuple[float, float]:
    """Encoding-invariant version: k-means pred pixels into k = #GT classes,
    match clusters to GT classes one-to-one (Hungarian, max total IoU).
    Returns (mIoU, pixel_acc)."""
    classes, gt = torch.unique(tgt_lbl.long().cpu(), return_inverse=True)
    k = int(classes.numel())
    X = pred_img.detach().cpu().float().reshape(pred_img.shape[0], -1).T.numpy()
    rng = np.random.default_rng(seed)
    fit = X[rng.choice(len(X), min(20000, len(X)), replace=False)]
    km = KMeans(n_clusters=min(k, len(np.unique(fit, axis=0))), n_init=10, random_state=seed).fit(fit)
    clu = torch.from_numpy(km.predict(X)).view(pred_img.shape[-2:]).long()
    clu = resize_labels_nearest(clu, tuple(gt.shape)).view(-1).numpy()
    kc = km.n_clusters
    inter = np.bincount(clu * k + gt.view(-1).numpy(), minlength=kc * k).reshape(kc, k)
    union = inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter
    iou = inter / np.maximum(union, 1)
    r, c = linear_sum_assignment(-iou)
    return float(iou[r, c].sum() / k), float(inter[r, c].sum() / gt.numel())


def eval_segmentation_vicl(
    pred_img: torch.Tensor,                  # (3,H,W) crop; RGB-mask or grayscale(3ch)
    tgt_labels: torch.Tensor,                # (H0,W0) long numeric GT
    palette_255: torch.Tensor,               # (C,3) 0..255 (for RGB decoding + debug)
    allowed_context_classes: Optional[torch.Tensor],
    num_classes: int,
    mode: str = "rgb",                       # "rgb" | "grayscale"
    return_debug: bool = False,
) -> Union[Dict[str, Any], Tuple[Dict[str, Any], Dict[str, torch.Tensor]]]:
    """
    Core segmentation evaluation logic supporting two prediction encoding modes.

    Modes:
        ``"rgb"``       — pred_img is an RGB color-coded mask; decoded by nearest-color
                          lookup against the palette (``rgb_mask_to_labels``).
        ``"grayscale"`` — pred_img is a 3-channel grayscale encoding; decoded via
                          ``grayscale3_to_labels`` using uniformly-spaced gray levels.

    Context-class restriction: if ``allowed_context_classes`` is provided, only those
    class IDs are considered during nearest-color/nearest-level decoding for metrics.
    This prevents the model from "cheating" by predicting classes not shown in the
    support set. A two-stage decode is used:
    - Stage 1 (debug only): decode to all possible class IDs (unconstrained).
    - Stage 2 (metrics):    decode restricted to allowed classes.

    Args:
        pred_img:                 (3, H, W) float [0, 1] model output.
        tgt_labels:               (H, W) or (1, H, W) long GT label map.
        palette_255:              (C, 3) float palette in 0..255.
        allowed_context_classes:  optional (K,) long tensor of class IDs seen in support.
                                  Pass None to allow all classes.
        num_classes:              total number of classes C.
        mode:                     ``"rgb"`` or ``"grayscale"``.
        return_debug:             if True, returns (row, debug_imgs); otherwise just row.

    Returns:
        When ``return_debug=False``: row dict with keys ``pixel_acc``, ``mean_iou``,
            and ``iou_0`` … ``iou_{C-1}`` (None for NaN classes).
        When ``return_debug=True``: (row, debug_imgs) where ``debug_imgs`` is a dict
            of (3, H, W) visualization tensors (keys depend on mode).
    """

    mode = str(mode).lower().strip()
    pal = palette_255.detach().cpu().float()

    # ---- decode prediction to label IDs ----
    if mode == "grayscale":
        levels01 = class_to_gray_levels(int(num_classes), device=pred_img.device)
        pred_lbl_all = grayscale3_to_labels(pred_img, levels01).cpu()
        pred_lbl_all = pred_lbl_all.clamp(0, int(num_classes) - 1)

        pred_lbl = restrict_labels_to_allowed_ids(pred_lbl_all, allowed_context_classes)
        pred_lbl = pred_lbl.clamp(0, int(num_classes) - 1)

    else:
        # Decode to full palette IDs (debug)
        pred_lbl_all = rgb_mask_to_labels(pred_img, pal, allowed_class_ids=None)

        # For metric decoding, restrict if context restriction exists; else restrict to [0..num_classes-1]
        if allowed_context_classes is not None and allowed_context_classes.numel() > 0:
            allowed_for_decode = allowed_context_classes
        else:
            allowed_for_decode = torch.arange(int(num_classes), dtype=torch.long)

        pred_lbl = rgb_mask_to_labels(pred_img, pal, allowed_class_ids=allowed_for_decode)

    # ---- GT shape handling ----
    if tgt_labels.ndim == 3 and tgt_labels.shape[0] == 1:
        tgt_labels = tgt_labels[0]
    if tgt_labels.ndim != 2:
        raise ValueError(f"tgt_labels must be (H,W) or (1,H,W), got {tuple(tgt_labels.shape)}")

    H_t, W_t = tgt_labels.shape
    if pred_lbl.shape != tgt_labels.shape:
        pred_lbl = resize_labels_nearest(pred_lbl, (H_t, W_t))
        pred_lbl_all = resize_labels_nearest(pred_lbl_all, (H_t, W_t))

    tgt_resized = tgt_labels.long().cpu()

    # ---- metrics (index-based) ----
    ious, _, tgt_count = jaccard_vicl(
        pred_lbl=pred_lbl,
        tgt_lbl=tgt_resized,
        num_classes=int(num_classes),
    )

    pix_acc = (pred_lbl == tgt_resized).float().mean()

    target_present = tgt_count > 0
    mean_iou = float(ious[target_present].nanmean().item()) if target_present.any() else float("nan")

    row: Dict[str, Any] = {
        "pixel_acc": float(pix_acc.item()),
        "mean_iou": mean_iou,
    }
    # Encoding-invariant version (k-means + Hungarian matching)
    row["mean_iou_hungarian"], row["pixel_acc_hungarian"] = hungarian_kmeans_miou(pred_img, tgt_resized)
    for c, v in enumerate(ious.tolist()):
        row[f"iou_{c}"] = None if np.isnan(v) else float(v)

    if not return_debug:
        return row

    # ---- debug images (always RGB visualizations + also grayscale viz) ----
    levels01_dbg = class_to_gray_levels(int(num_classes), device=tgt_resized.device)

    debug_imgs: Dict[str, torch.Tensor] = {}

    if mode == "grayscale":
        levels01_dbg = class_to_gray_levels(int(num_classes), device=tgt_resized.device)
        debug_imgs = {
            "dbg_pred_all_gray": labels_to_grayscale3(pred_lbl_all, levels01_dbg),
            "dbg_pred_ctx_gray": labels_to_grayscale3(pred_lbl, levels01_dbg),
            "dbg_tgt_gray":      labels_to_grayscale3(tgt_resized, levels01_dbg),
        }
    else:
        debug_imgs = {
            "dbg_pred_all": labels_to_rgb_chw(pred_lbl_all, pal),
            "dbg_pred_ctx": labels_to_rgb_chw(pred_lbl, pal),
            "dbg_tgt_lbl":  labels_to_rgb_chw(tgt_resized, pal),
        }
    return row, debug_imgs


# ------------------ public eval wrapper ------------------

def eval_segmentation_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Public entry point for segmentation evaluation, matching the ``EvalFn`` signature.

    Reads task configuration and context information from ``sample``, then delegates
    to ``eval_segmentation_vicl`` for metric computation.

    Required ``sample`` keys:
        ``label_map``        — (H, W) or (1, H, W) long tensor of numeric GT class IDs.
        ``seg_target_mode``  — ``"rgb"`` or ``"grayscale"`` (default ``"rgb"``).
        ``seg_num_classes``  — total number of classes C (default 256).
        ``contexts``         — list of context dicts, each optionally containing
                               ``"label_ids"`` (tensor of class IDs shown in that support).

    Context-class restriction: class IDs are collected from all used context dicts'
    ``"label_ids"`` fields and passed to ``eval_segmentation_vicl`` as
    ``allowed_context_classes``. If no context provides ``label_ids``, all classes
    are allowed.

    Args:
        sample:       evaluation sample dict (see required keys above).
        crop:         raw model output tensor.
        return_debug: if True, ``extra["debug_imgs"]`` contains segmentation visualizations.

    Returns:
        row: dict with keys ``id``, ``pixel_acc``, ``mean_iou``, ``iou_0`` … ``iou_{C-1}``,
            and context columns (``num_ctx``, ``ctx0``, …).
        extra: always contains ``tgt_vis_gray`` (GT label map as grayscale visualization).
            When ``return_debug=True``, also contains ``debug_imgs`` dict.
    """
    pal255 = common.get_segmentation_palette()  # (C,3) in 0..255

    mode = str(sample.get("seg_target_mode", "rgb")).lower().strip()
    num_classes = int(sample.get("seg_num_classes", 256))

    pred_img = _ensure_chw01(crop)  # (3,H,W) float in [0,1] typically

    tgt_labels = sample.get("label_map", None)
    if tgt_labels is None:
        raise ValueError("segmentation: sample missing label_map (numeric GT labels).")
    if not torch.is_tensor(tgt_labels):
        tgt_labels = torch.tensor(tgt_labels)

    # context restriction from USED contexts
    used_ctxs, used_ids = _compute_used_contexts(sample)
    allowed_classes: Optional[torch.Tensor] = None
    if used_ctxs:
        lids: List[torch.Tensor] = []
        for c in used_ctxs:
            lid = c.get("label_ids", None)
            if torch.is_tensor(lid) and lid.numel() > 0:
                lids.append(lid.view(-1).long().cpu())
        if lids:
            allowed_classes = torch.unique(torch.cat(lids, dim=0))

    row: Dict[str, Any] = {"id": sample["query_index"]}

    out = eval_segmentation_vicl(
        pred_img=pred_img,
        tgt_labels=tgt_labels,
        palette_255=pal255,
        allowed_context_classes=allowed_classes,
        num_classes=int(num_classes),
        mode=mode,
        return_debug=return_debug,
    )

    extra: Dict[str, Any] = {}

    # ---- ALWAYS attach GT grayscale visualization for saving ----
    # make tgt same H,W as pred for convenient qualitative dumps
    tgt_hw = tgt_labels
    if tgt_hw.ndim == 3 and tgt_hw.shape[0] == 1:
        tgt_hw = tgt_hw[0]
    tgt_hw = tgt_hw.long().cpu()

    if tgt_hw.shape != pred_img.shape[-2:]:
        tgt_hw = resize_labels_nearest(tgt_hw, pred_img.shape[-2:])

    levels01 = class_to_gray_levels(int(num_classes), device=tgt_hw.device)
    extra["tgt_vis_gray"] = labels_to_grayscale3(tgt_hw, levels01)

    if return_debug:
        row_metrics, dbg = out  # type: ignore[misc]
        row.update(row_metrics)
        extra["debug_imgs"] = dbg
    else:
        row.update(out)  # type: ignore[assignment]

    # attach context id logging HERE (eval owns it)
    row["num_ctx"] = len(used_ids)
    for j, cid in enumerate(used_ids):
        row[f"ctx{j}"] = cid

    return row, extra

