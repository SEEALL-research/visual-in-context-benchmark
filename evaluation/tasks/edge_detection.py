from typing import Any, Dict

import numpy as np
import torch

from sklearn.metrics import precision_recall_curve, auc
from sklearn.cluster import KMeans

from .common import _ensure_chw01, _resize_to_match, _attach_context_logging

# ------------------ edge eval defaults ------------------
EDGE_GT_THRESHOLD_DEFAULT = 0.5

# ------------------ helpers ------------------

def _rgb_mean01(chw01: torch.Tensor) -> torch.Tensor:
    """
    chw01: (3,H,W) float in [0,1]
    returns: (H,W) float in [0,1] = mean over channels
    """
    if chw01.ndim != 3 or chw01.shape[0] != 3:
        raise ValueError(f"_rgb_mean01 expects (3,H,W), got {tuple(chw01.shape)}")
    return chw01.mean(dim=0).clamp(0.0, 1.0)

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

def edge_pr_auc_from_scores(score_hw: torch.Tensor, gt_edge_hw: torch.Tensor) -> float:
    """
    Compute the area under the Precision-Recall curve for edge detection.

    Uses continuous prediction scores (not binarized) so the curve integrates
    over all thresholds, capturing overall detector quality independently of
    the fixed threshold used for F1 computation.

    Args:
        score_hw:   (H, W) float tensor of per-pixel edge scores in any range.
        gt_edge_hw: (H, W) bool/binary tensor of ground-truth edge pixels.

    Returns:
        PR-AUC as a float in [0, 1], or NaN if GT is all-edge or all-background
        (degenerate case where the PR curve is undefined).
    """
    s = score_hw.detach().cpu().float().reshape(-1).numpy()
    y = gt_edge_hw.detach().cpu().bool().reshape(-1).numpy().astype(np.uint8)

    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")

    precision, recall, _ = precision_recall_curve(y, s)
    return float(auc(recall, precision))

# ------------------ public eval ------------------

def edge_f1_kmeans(pred_rgb: torch.Tensor, gt_edge: torch.Tensor, seed: int = 0) -> float:
    """Encoding-invariant version: k=2 k-means on pred pixels; matches clusters
    to GT foreground via best F1 over both assignments (= Hungarian for k=2)."""
    X = pred_rgb.detach().cpu().float().reshape(pred_rgb.shape[0], -1).T.numpy()
    fit = X[np.random.default_rng(seed).choice(len(X), min(20000, len(X)), replace=False)]
    km = KMeans(n_clusters=min(2, len(np.unique(fit, axis=0))), n_init=10, random_state=seed).fit(fit)
    clu, gt = torch.from_numpy(km.predict(X)).view(gt_edge.shape), gt_edge.cpu().bool()
    f1s = []
    for c in (0, 1):
        pe = clu == c
        tp, fp, fn = (pe & gt).sum().item(), (pe & ~gt).sum().item(), (~pe & gt).sum().item()
        f1s.append(2 * tp / (2 * tp + fp + fn + 1e-8))
    return float(max(f1s))


def eval_edge_detection_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Evaluate an edge detection prediction against a binary ground-truth edge map.

    Both the prediction and GT are converted to grayscale by averaging RGB channels.
    GT edges are binarized at ``EDGE_GT_THRESHOLD_DEFAULT`` (0.5). Predictions are
    evaluated two ways:
    - **Fixed-threshold metrics**: precision, recall, F1 at the same 0.5 threshold.
    - **PR-AUC**: computed over all thresholds using continuous prediction scores,
      giving a threshold-independent quality estimate.

    Required ``sample`` keys:
        ``target_raw`` or ``target`` — GT edge image (any format accepted by
        ``_ensure_chw01``).

    Args:
        sample:       evaluation sample dict.
        crop:         raw model output tensor.
        return_debug: if True, ``extra["debug_imgs"]`` contains visualization tensors.

    Returns:
        row: dict with keys ``id``, ``edge_precision``, ``edge_recall``, ``edge_f1``,
            ``edge_tp``, ``edge_fp``, ``edge_fn``, ``edge_pr_auc``, plus context columns.
        extra: empty dict, or ``{"debug_imgs": {...}}`` when ``return_debug=True``.
    """
    pred_rgb = _ensure_chw01(crop)  # (3,h,w)

    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("edge-detection: sample missing target_raw/target (GT edge image).")

    tgt_rgb = _ensure_chw01(tgt)   # (3,H,W)

    pred_rgb = _resize_to_match(pred_rgb, tgt_rgb)

    gt_edge = (_rgb_mean01(tgt_rgb) > float(EDGE_GT_THRESHOLD_DEFAULT))  # (H,W) bool
    score = _rgb_mean01(pred_rgb)  # (H,W) continuous edge score

    # PR-AUC uses the continuous score; F1 uses a fixed threshold on the same score.
    edge_pr_auc = edge_pr_auc_from_scores(score, gt_edge)

    pred_edge = (score > float(EDGE_GT_THRESHOLD_DEFAULT))

    tp = (pred_edge & gt_edge).sum().item()
    fp = (pred_edge & ~gt_edge).sum().item()
    fn = ((~pred_edge) & gt_edge).sum().item()

    eps = 1e-8
    precision = float(tp / (tp + fp + eps))
    recall    = float(tp / (tp + fn + eps))
    f1        = float(2.0 * precision * recall / (precision + recall + eps))

    row: Dict[str, Any] = {
        "id": sample["query_index"],
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "edge_tp": float(tp),
        "edge_fp": float(fp),
        "edge_fn": float(fn),
        "edge_pr_auc": float(edge_pr_auc),
        "edge_f1_kmeans": edge_f1_kmeans(pred_rgb, gt_edge),  # encoding-invariant version
    }

    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["debug_imgs"] = {
            "dbg_pred_rgb": pred_rgb,
            "dbg_gt_rgb": tgt_rgb,
            "dbg_score": _score_hw_to_rgb_chw(score),
            "dbg_pred_edge": _mask_hw_to_rgb_chw(pred_edge),
            "dbg_gt_edge": _mask_hw_to_rgb_chw(gt_edge),
        }

    return row, extra
