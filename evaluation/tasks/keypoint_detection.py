from typing import Any, Dict, List, Tuple

import torch
import numpy as np
try:
    from scipy.ndimage import label as cc_label
except ImportError:
    cc_label = None

from .common import _ensure_chw01, _resize_to_match, _attach_context_logging
from .edge_detection import edge_f1_kmeans  # encoding-invariant version (k=2 k-means + Hungarian)

# Threshold on the redness score used to binarize pred/GT maps for pixel-level metrics.
KEYPOINT_REDNESS_THR_DEFAULT = 0.20
# Threshold on the redness score used to binarize the pred map before CCA point extraction.
KEYPOINT_CCA_THR_DEFAULT = 0.20
# Default GT drawing radius (pixels). PCK acceptance radius τ = 2 × KEYPOINT_RADIUS_PX_DEFAULT.
KEYPOINT_RADIUS_PX_DEFAULT = 5.0

def _redness_score_hw(rgb_chw01: torch.Tensor) -> torch.Tensor:
    """
    rgb_chw01: (3,H,W) in [0,1]
    Redness score robust to "dark red" edges:
      score = clamp(R - max(G,B), 0, 1)
    """
    if rgb_chw01.ndim != 3 or rgb_chw01.shape[0] != 3:
        raise ValueError(f"_redness_score_hw expects (3,H,W), got {tuple(rgb_chw01.shape)}")

    r = rgb_chw01[0]
    g = rgb_chw01[1]
    b = rgb_chw01[2]
    return (r - torch.maximum(g, b)).clamp(0.0, 1.0)

def _extract_points_from_components(score_hw: torch.Tensor, thr: float) -> List[Tuple[int, int]]:
    """
    Threshold score map -> CCA -> one point per component via argmax(score) within component.
    Returns (x,y) points.
    """
    if cc_label is None:
        return []  # graceful fallback if scipy missing

    s = score_hw.detach().cpu().float().numpy()
    mask = (s > float(thr)).astype(np.uint8)

    lbl, n = cc_label(mask)
    pts: List[Tuple[int, int]] = []
    if n == 0:
        return pts

    for k in range(1, n + 1):
        ys, xs = np.where(lbl == k)
        if ys.size == 0:
            continue
        vals = s[ys, xs]
        j = int(np.argmax(vals))
        pts.append((int(xs[j]), int(ys[j])))
    return pts

def _match_one_to_one(pred_pts: List[Tuple[int, int]], gt_pts: List[Tuple[int, int]], tau: float) -> int:
    """
    One-to-one matching (greedy by smallest distance among valid pairs <= tau).
    Returns number of matched GT points.
    """
    if not pred_pts or not gt_pts:
        return 0

    pairs = []
    for gi, (gx, gy) in enumerate(gt_pts):
        for pi, (px, py) in enumerate(pred_pts):
            d = float(np.hypot(px - gx, py - gy))
            if d <= tau:
                pairs.append((d, gi, pi))

    pairs.sort(key=lambda x: x[0])

    gt_used = set()
    pred_used = set()
    matched = 0
    for _, gi, pi in pairs:
        if gi in gt_used or pi in pred_used:
            continue
        gt_used.add(gi)
        pred_used.add(pi)
        matched += 1
    return matched

# NOTE: _mask_hw_to_rgb_chw and _score_hw_to_rgb_chw are identical to the
# versions in edge_detection.py. They are kept as local copies to avoid a
# circular import and because consolidating them into common.py is out of scope.

def _mask_hw_to_rgb_chw(mask_hw: torch.Tensor) -> torch.Tensor:
    """
    Convert a (H, W) binary mask to a (3, H, W) float RGB tensor for visualization.

    Mask values are broadcast across all three channels and clamped to [0, 1].
    """
    m = mask_hw.detach().cpu().float()
    if m.ndim != 2:
        raise ValueError(f"_mask_hw_to_rgb_chw expects (H,W), got {tuple(m.shape)}")
    return m.unsqueeze(0).repeat(3, 1, 1).clamp(0.0, 1.0)

def _score_hw_to_rgb_chw(score_hw: torch.Tensor) -> torch.Tensor:
    """
    Min-max normalize a (H, W) score map and broadcast to (3, H, W) for visualization.

    The 1e-8 guard prevents division by zero when all scores are identical.
    """
    s = score_hw.detach().cpu().float()
    if s.ndim != 2:
        raise ValueError(f"_score_hw_to_rgb_chw expects (H,W), got {tuple(s.shape)}")
    mn, mx = float(s.min().item()), float(s.max().item())
    s = (s - mn) / (mx - mn + 1e-8)
    return s.unsqueeze(0).repeat(3, 1, 1).clamp(0.0, 1.0)


def eval_keypoint_detection_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Keypoint-detection eval with two eval strategies:
    - Pixel-level: build “redness” score maps for pred/GT, threshold to masks, then compute
      Precision/Recall/F1 and IoU on the red keypoint area.
    - Point-level (PCK): run CCA on the thresholded pred redness map, take one point per
      component (argmax redness), then one-to-one match to GT points (sample["gt_keypoints_xy"])
      with threshold τ = 2 * r (r = GT drawing radius, sample["kp_radius_px"]).
    Pred is resized to GT resolution so pixels/coordinates align. If return_debug=True, also
    returns debug images and point lists.
    """
    pred_rgb = _ensure_chw01(crop)

    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("keypoint-detection: sample missing target_raw/target (GT red dots image).")
    tgt_rgb = _ensure_chw01(tgt)

    # eval in target_raw resolution
    pred_rgb = _resize_to_match(pred_rgb, tgt_rgb)

    thr_mask = float(sample.get("keypoint_red_thr", KEYPOINT_REDNESS_THR_DEFAULT))
    thr_cca = float(sample.get("keypoint_cca_thr", KEYPOINT_CCA_THR_DEFAULT))

    pred_score = _redness_score_hw(pred_rgb)  # (H,W)
    gt_score = _redness_score_hw(tgt_rgb)     # (H,W)

    # ---- Binary segmentation metrics ----
    pred_mask = (pred_score > thr_mask)
    gt_mask = (gt_score > thr_mask)

    tp = (pred_mask & gt_mask).sum().item()
    fp = (pred_mask & ~gt_mask).sum().item()
    fn = ((~pred_mask) & gt_mask).sum().item()

    eps = 1e-8
    precision = float(tp / (tp + fp + eps))
    recall = float(tp / (tp + fn + eps))
    f1 = float(2.0 * precision * recall / (precision + recall + eps))
    iou = float(tp / (tp + fp + fn + eps))

    # ---- PCK ----
    gt_xy = sample.get("gt_keypoints_xy", None)
    gt_pts: List[Tuple[int, int]] = []
    if gt_xy is not None:
        if torch.is_tensor(gt_xy):
            g = gt_xy.detach().cpu().long()
            gt_pts = [(int(x), int(y)) for x, y in g.tolist()]
        else:
            gt_pts = [(int(x), int(y)) for (x, y) in gt_xy]

    pred_pts = _extract_points_from_components(pred_score, thr=thr_cca)

    # PCK acceptance radius: τ = 2 × drawing radius (standard in PCK literature).
    # Note: KEYPOINT_RADIUS_PX_DEFAULT is always used here regardless of any
    # per-sample kp_radius_px field — the radius is a fixed benchmark parameter.
    r = KEYPOINT_RADIUS_PX_DEFAULT
    tau = 2.0 * r

    matched = _match_one_to_one(pred_pts, gt_pts, tau=tau)
    num_gt = len(gt_pts)
    pck = float(matched / (num_gt + 1e-12)) if num_gt > 0 else float("nan")

    row: Dict[str, Any] = {
        "id": sample["query_index"],
        "kp_precision": precision,
        "kp_recall": recall,
        "kp_f1": f1,
        "kp_f1_kmeans": edge_f1_kmeans(pred_rgb, gt_mask),  # encoding-invariant version (any dot colour)
        "kp_iou": iou,
        "kp_tp": float(tp),
        "kp_fp": float(fp),
        "kp_fn": float(fn),
        "kp_red_thr": float(thr_mask),

        "kp_pck": float(pck),
        "kp_tau": float(tau),
        "kp_radius_px": float(r),
        "kp_num_gt": int(num_gt),
        "kp_num_pred_pts": int(len(pred_pts)),
        "kp_num_matched": int(matched),
        "kp_cca_thr": float(thr_cca),
    }

    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["pred_pts_xy"] = pred_pts
        extra["gt_pts_xy"] = gt_pts
        extra["debug_imgs"] = {
            "dbg_pred_rgb": pred_rgb,
            "dbg_gt_rgb": tgt_rgb,
            "dbg_pred_score": _score_hw_to_rgb_chw(pred_score),
            "dbg_gt_score": _score_hw_to_rgb_chw(gt_score),
            "dbg_pred_mask": _mask_hw_to_rgb_chw(pred_mask),
            "dbg_gt_mask": _mask_hw_to_rgb_chw(gt_mask),
        }

    return row, extra