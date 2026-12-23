from typing import Any, Dict, Tuple

import numpy as np
import torch

try:
    from scipy.ndimage import label as cc_label
except ImportError:
    cc_label = None

from .common import _ensure_chw01, _resize_to_match, _attach_context_logging

# ------------------ object detection eval defaults --------------------------------------
DET_BIN_THR_DEFAULT = 0.5
DET_MIN_AREA_DEFAULT = 20
DET_IOU_THR_DEFAULT = 0.5  # mAP@0.5

# ------------------ helpers ----------------------

def _boxes_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    a: (N,4) xyxy, b: (M,4) xyxy
    returns IoU matrix: (N,M)
    """
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)

    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, (ax2 - ax1)) * np.maximum(0.0, (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1)) * np.maximum(0.0, (by2 - by1))
    union = area_a + area_b - inter + 1e-12

    return (inter / union).astype(np.float32)

def _extract_boxes_cc_from_channel(
    ch_hw: torch.Tensor,
    bin_thr: float,
    min_area: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ch_hw: (H,W) float in [0,1]
    returns:
      boxes: (K,4) xyxy in pixel coords
      scores: (K,) confidence score from mean intensity inside component
    """
    if cc_label is None:
        raise RuntimeError("scipy is required for connected components (scipy.ndimage.label).")

    ch = ch_hw.detach().cpu().float().clamp(0.0, 1.0).numpy()
    mask = (ch > bin_thr)

    lbl, n = cc_label(mask.astype(np.uint8))
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    boxes = []
    scores = []

    for k in range(1, n + 1):
        ys, xs = np.where(lbl == k)
        if ys.size == 0:
            continue

        area = ys.size
        if area < int(min_area):
            continue

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        box = [float(x1), float(y1), float(x2 + 1), float(y2 + 1)]
        boxes.append(box)

        scores.append(float(ch[ys, xs].mean()))

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    return np.array(boxes, dtype=np.float32), np.array(scores, dtype=np.float32)

def _extract_boxes_from_rgb_encoded(
    rgb_chw01: torch.Tensor,
    bin_thr: float = DET_BIN_THR_DEFAULT,
    min_area: int = DET_MIN_AREA_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract bounding boxes from an RGB-encoded prediction or GT image.

    The encoding scheme: each RGB channel independently encodes a set of objects —
    bright regions in the R channel are one group, bright regions in G another, etc.
    Connected-component analysis (CCA) is run separately per channel, and the
    resulting boxes from all channels are concatenated. This allows up to 3× the
    number of objects to be represented compared to a single-channel scheme,
    though class identity is not preserved.

    Args:
        rgb_chw01: (3, H, W) float tensor in [0, 1].
        bin_thr:   binarization threshold per channel (default ``DET_BIN_THR_DEFAULT``).
        min_area:  minimum connected-component area in pixels (default ``DET_MIN_AREA_DEFAULT``).

    Returns:
        boxes:  (K, 4) float32 array of xyxy boxes across all channels.
        scores: (K,) float32 array of per-box confidence (mean channel intensity).
    """
    if rgb_chw01.ndim != 3 or rgb_chw01.shape[0] != 3:
        raise ValueError(f"Expected (3,H,W), got {tuple(rgb_chw01.shape)}")

    boxes_all = []
    scores_all = []

    for c in range(3):  # R,G,B
        b, s = _extract_boxes_cc_from_channel(rgb_chw01[c], bin_thr=bin_thr, min_area=min_area)
        if b.shape[0] > 0:
            boxes_all.append(b)
            scores_all.append(s)

    if not boxes_all:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    return np.concatenate(boxes_all, axis=0), np.concatenate(scores_all, axis=0)

def _ap_single_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float,
) -> float:
    """
    Compute Average Precision (AP) for a single image, single class.

    Implements the standard VOC-style sliding-threshold AP:
    1. Sort predictions by descending confidence score.
    2. For each prediction, greedily match to the highest-IoU GT box that
       hasn't been matched yet (each GT box can only be matched once).
    3. Accumulate TP/FP, compute cumulative precision and recall.
    4. Apply the precision envelope (right-max) to remove zigzag.
    5. AP = area under the envelope PR curve (rectangular rule).

    Degenerate cases:
    - No GT boxes and no pred boxes → 1.0 (perfect).
    - No GT boxes but preds exist → 0.0 (all preds are false positives).
    - Preds exist but none match → 0.0.

    Args:
        pred_boxes:  (N, 4) xyxy float array, sorted by descending score (or unsorted).
        pred_scores: (N,) confidence scores.
        gt_boxes:    (M, 4) xyxy float array.
        iou_thr:     IoU threshold for a detection to count as a true positive.

    Returns:
        AP as a float in [0, 1].
    """
    if gt_boxes.shape[0] == 0:
        return 1.0 if pred_boxes.shape[0] == 0 else 0.0

    if pred_boxes.shape[0] == 0:
        return 0.0

    # Sort by descending confidence
    order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]

    ious = _boxes_iou_xyxy(pred_boxes, gt_boxes)  # (N,M)
    gt_used = np.zeros((gt_boxes.shape[0],), dtype=bool)

    tp = np.zeros((pred_boxes.shape[0],), dtype=np.float32)
    fp = np.zeros((pred_boxes.shape[0],), dtype=np.float32)

    for i in range(pred_boxes.shape[0]):
        j = int(np.argmax(ious[i]))
        best_iou = float(ious[i, j]) if gt_boxes.shape[0] > 0 else 0.0
        if best_iou >= iou_thr and not gt_used[j]:
            tp[i] = 1.0
            gt_used[j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    rec = tp_cum / (gt_boxes.shape[0] + 1e-12)
    prec = tp_cum / (tp_cum + fp_cum + 1e-12)

    # Right-max precision envelope: for each recall level, use the max precision
    # achievable at that or any higher recall (removes the PR curve's zigzag).
    prec_env = prec.copy()
    for i in range(len(prec_env) - 2, -1, -1):
        prec_env[i] = max(prec_env[i], prec_env[i + 1])

    # Pad recall/precision with sentinel values and integrate (rectangular rule).
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[prec_env[0]], prec_env, [0.0]])

    ap = 0.0
    for i in range(1, len(mrec)):
        ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)

# ------------------ public eval ------------------

def eval_obj_detection_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Evaluate an object detection prediction against an RGB-encoded ground truth.

    Both the model output and GT are treated as RGB-encoded box maps: bright regions
    in each channel indicate object locations (see ``_extract_boxes_from_rgb_encoded``).
    Boxes are extracted via connected-component analysis, then matched with AP@0.5.

    Required ``sample`` keys:
        ``target_raw`` or ``target`` — GT RGB-encoded box image.

    Args:
        sample:       evaluation sample dict.
        crop:         raw model output tensor.
        return_debug: if True, ``extra`` contains raw boxes and debug images.

    Returns:
        row: dict with keys ``id``, ``map50`` (AP@0.5), ``best_iou``, ``iou_thr``,
            ``num_pred``, ``num_gt``, plus context columns.
        extra: empty dict, or when ``return_debug=True``:
            ``debug_imgs``      — dict of visualization tensors,
            ``pred_boxes_xyxy`` — (N, 4) predicted boxes,
            ``pred_scores``     — (N,) confidence scores,
            ``gt_boxes_xyxy``   — (M, 4) GT boxes.
    """
    pred_rgb = _ensure_chw01(crop)

    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("detection: sample missing target_raw/target (RGB-encoded boxes).")

    tgt_rgb = _ensure_chw01(tgt)

    pred_rgb = _resize_to_match(pred_rgb, tgt_rgb)

    pred_boxes, pred_scores = _extract_boxes_from_rgb_encoded(
        pred_rgb,
        bin_thr=DET_BIN_THR_DEFAULT,
        min_area=DET_MIN_AREA_DEFAULT,
    )
    gt_boxes, _ = _extract_boxes_from_rgb_encoded(
        tgt_rgb,
        bin_thr=DET_BIN_THR_DEFAULT,
        min_area=DET_MIN_AREA_DEFAULT,
    )

    ap = _ap_single_image(pred_boxes, pred_scores, gt_boxes, iou_thr=DET_IOU_THR_DEFAULT)

    best_iou = 0.0
    if pred_boxes.shape[0] > 0 and gt_boxes.shape[0] > 0:
        best_iou = float(_boxes_iou_xyxy(pred_boxes, gt_boxes).max())

    row: Dict[str, Any] = {
        "id": sample["query_index"],
        "map50": float(ap),
        "best_iou": float(best_iou),
        "iou_thr": float(DET_IOU_THR_DEFAULT),
        "num_pred": int(pred_boxes.shape[0]),
        "num_gt": int(gt_boxes.shape[0]),
    }
    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["debug_imgs"] = {
            "dbg_pred_rgb": pred_rgb,
            "dbg_gt_rgb": tgt_rgb,
        }
        extra["pred_boxes_xyxy"] = pred_boxes
        extra["pred_scores"] = pred_scores
        extra["gt_boxes_xyxy"] = gt_boxes

    return row, extra
