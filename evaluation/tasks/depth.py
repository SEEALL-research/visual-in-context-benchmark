from typing import Any, Dict, Tuple

import numpy as np
import torch

from sklearn.metrics import mean_absolute_error, mean_squared_error

from .common import _ensure_chw01, _ensure_depth_1hw, _resize_to_match, _compute_used_contexts

# ------------------ depth helpers + metrics ------------------

def _decode_turbo_rgb_to_bins(
    pred_rgb_chw01: torch.Tensor,   # (3,H,W) in [0,1]
    turbo_lut_01: torch.Tensor,     # (B,3) in [0,1]
) -> torch.Tensor:
    """
    Nearest-color decode: each pixel -> argmin_k ||rgb - lut[k]||^2
    Returns (H,W) long.
    """
    if pred_rgb_chw01.ndim != 3 or pred_rgb_chw01.shape[0] != 3:
        raise ValueError(f"pred_rgb must be (3,H,W), got {tuple(pred_rgb_chw01.shape)}")

    img = pred_rgb_chw01.detach().cpu().float().clamp(0.0, 1.0)
    lut = turbo_lut_01.detach().cpu().float()
    if lut.max() > 1.05:
        lut = (lut / 255.0)

    H, W = img.shape[1], img.shape[2]
    pix = img.permute(1, 2, 0).reshape(-1, 3)        # (N,3)
    diff = pix[:, None, :] - lut[None, :, :]         # (N,B,3)
    dist2 = (diff * diff).sum(dim=-1)                # (N,B)
    idx = dist2.argmin(dim=1).view(H, W).long()      # (H,W)
    return idx

def _bins_to_center_depth_1hw(
    bin_ids_hw: torch.Tensor,       # (H,W) long
    bin_centers: torch.Tensor,      # (B,) float (metric depth)
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Map (H,W) bin ids -> (1,H,W) metric depth using bin centers.
    """
    if bin_ids_hw.ndim != 2:
        raise ValueError(f"bin_ids must be (H,W), got {tuple(bin_ids_hw.shape)}")
    centers = bin_centers.detach().cpu().float().view(-1)
    b = bin_ids_hw.detach().cpu().long().clamp(0, centers.numel() - 1)
    d = centers[b]                                  # (H,W)
    return d.unsqueeze(0)                           # (1,H,W)

# TODO: depth_metrics_sklearn is not called anywhere in the codebase.
#       eval_depth_sample computes the same metrics inline. Consider removing
#       this function if it is not needed for standalone use.
def depth_metrics_sklearn(pred_depth_1hw: torch.Tensor,
                          tgt_depth_1hw: torch.Tensor,
                          eps: float = 1e-12) -> dict:
    """
    Compute standard depth regression metrics between prediction and ground truth.

    NOTE: This function is not currently called by any evaluation pipeline.
    ``eval_depth_sample`` replicates its logic inline. Kept for potential
    standalone or debugging use.

    Args:
        pred_depth_1hw: predicted metric depth, shape (1, H, W) or (H, W).
        tgt_depth_1hw:  GT metric depth, shape (1, H, W) or (H, W).
        eps: small constant added to denominators to avoid division by zero.

    Returns:
        dict with keys: ``mse``, ``mae``, ``rmse``, ``abs_rel``, ``delta1``.
        All values are NaN if no valid (finite) pixel pairs exist.
    """
    p = pred_depth_1hw.detach().cpu()
    t = tgt_depth_1hw.detach().cpu()
    if p.ndim == 3: p = p[0]
    if t.ndim == 3: t = t[0]

    valid = torch.isfinite(p) & torch.isfinite(t)
    if valid.sum().item() == 0:
        return {"mae": np.nan, "rmse": np.nan, "abs_rel": np.nan, "delta1": np.nan}

    p = p[valid].numpy().astype(np.float64)
    t = t[valid].numpy().astype(np.float64)

    mae = mean_absolute_error(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))
    mse = mean_squared_error(t, p)

    abs_rel = np.mean(np.abs(p - t) / (np.abs(t) + eps))

    ratio = np.maximum(p / (t + eps), t / (p + eps))
    delta1 = np.mean(ratio < 1.25)

    return {"mse": float(mse), "mae": float(mae), "rmse": float(rmse), "abs_rel": float(abs_rel), "delta1": float(delta1)}

def eval_depth_sample(
    pred_crop: torch.Tensor,
    sample: Dict[str, Any],
    return_debug: bool = False
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Evaluate a depth estimation prediction against numeric ground truth.

    Depth is encoded in the model output as an RGB image using the Turbo colormap.
    This function decodes that RGB image back to metric depth via nearest-color
    lookup in the Turbo LUT, then computes regression metrics against the GT.

    Required ``sample`` keys:
        ``depth_bin_centers`` (B,) tensor/list — metric depth value at the centre
            of each Turbo colormap bin (same discretisation used during GT encoding).
        ``depth_turbo_lut`` (B, 3) tensor/list — the Turbo LUT in [0, 1] or [0, 255]
            (auto-detected). Must match the LUT used when colorizing the GT images.
        ``target_raw_resized`` | ``label_map`` | ``target_raw`` — numeric GT depth
            map (H, W) or (1, H, W). Keys are tried in that order.

    Args:
        pred_crop:    raw model output, any layout accepted by ``_ensure_chw01``.
        sample:       evaluation sample dict (see required keys above).
        return_debug: if True, ``extra`` contains intermediate tensors.

    Returns:
        row: dict with scalar metrics —
            ``mae``      mean absolute error (metric units),
            ``rmse``     root mean squared error,
            ``abs_rel``  mean absolute relative error,
            ``delta1``   fraction of pixels where max(pred/gt, gt/pred) < 1.25.
            All values are NaN if no finite pixel pairs exist.
        extra: empty dict, or when ``return_debug=True``:
            ``pred_bins_hw``         (H, W) long — decoded bin IDs,
            ``pred_depth_center_1hw`` (1, H, W) — decoded metric depth,
            ``tgt_depth_1hw``        (1, H, W) — GT depth,
            ``tgt_vis``              original target image (may be None).
    """
    pred_rgb = _ensure_chw01(pred_crop)  # (3,h,w) in [0,1]

    bin_centers = sample.get("depth_bin_centers", None)
    if bin_centers is None:
        raise ValueError("depth: sample missing depth_bin_centers (tensor of shape (B,))")
    if not torch.is_tensor(bin_centers):
        bin_centers = torch.tensor(bin_centers)

    turbo_lut = sample.get("depth_turbo_lut", None)
    if turbo_lut is None:
        raise ValueError(
            "depth: sample missing depth_turbo_lut (B,3). "
            "Please output it from the dataset (same LUT you used to colorize targets)."
        )
    if not torch.is_tensor(turbo_lut):
        turbo_lut = torch.tensor(turbo_lut)

    tgt_numeric = sample.get("target_raw_resized", None)
    if tgt_numeric is None:
        tgt_numeric = sample.get("label_map", None)
    if tgt_numeric is None:
        tgt_numeric = sample.get("target_raw", None)
    if tgt_numeric is None:
        raise ValueError("depth: sample missing GT numeric depth (target_raw_resized/label_map/target_raw)")

    tgt_1hw = _ensure_depth_1hw(tgt_numeric)  # (1,H,W)

    # Decode: RGB → nearest Turbo bin → metric depth value
    pred_bins_hw = _decode_turbo_rgb_to_bins(pred_rgb, turbo_lut)              # (h,w)
    pred_depth_1hw = _bins_to_center_depth_1hw(pred_bins_hw, bin_centers)     # (1,h,w)

    # Align pred resolution to GT before computing pixel-wise errors
    pred_depth_1hw = _resize_to_match(pred_depth_1hw, tgt_1hw)                # (1,H,W)

    valid = torch.isfinite(pred_depth_1hw) & torch.isfinite(tgt_1hw)
    if valid.sum().item() == 0:
        row = {"mae": float("nan"), "rmse": float("nan"), "abs_rel": float("nan"), "delta1": float("nan")}
        return row, {}

    p = pred_depth_1hw[valid].detach().cpu().numpy().astype(np.float64)
    t = tgt_1hw[valid].detach().cpu().numpy().astype(np.float64)

    mae = float(mean_absolute_error(t, p))
    rmse = float(np.sqrt(mean_squared_error(t, p)))

    eps = 1e-12
    abs_rel = float(np.mean(np.abs(p - t) / (np.abs(t) + eps)))

    ratio = np.maximum(p / (t + eps), t / (p + eps))
    delta1 = float(np.mean(ratio < 1.25))

    row: Dict[str, Any] = {
        "mae": mae,
        "rmse": rmse,
        "abs_rel": abs_rel,
        "delta1": delta1,
    }

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["pred_bins_hw"] = pred_bins_hw
        extra["pred_depth_center_1hw"] = pred_depth_1hw
        extra["tgt_depth_1hw"] = tgt_1hw
        extra["tgt_vis"] = sample.get("target", None)

    return row, extra

def eval_depth_sample_entry(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Public entry point for depth evaluation, matching the ``EvalFn`` signature.

    Wraps ``eval_depth_sample`` to prepend the ``"id"`` key and append context
    logging columns (``num_ctx``, ``ctx0``, …) to the result row.

    Args:
        sample:       evaluation sample dict (see ``eval_depth_sample`` for required keys).
        crop:         raw model output tensor.
        return_debug: forwarded to ``eval_depth_sample``.

    Returns:
        (row, extra) — same structure as ``eval_depth_sample`` but with id/context fields added.
    """
    row: Dict[str, Any] = {"id": sample["query_index"]}
    row_metrics, extra = eval_depth_sample(crop, sample, return_debug=return_debug)
    row.update(row_metrics)

    _, used_ids = _compute_used_contexts(sample)
    row["num_ctx"] = len(used_ids)
    for j, cid in enumerate(used_ids):
        row[f"ctx{j}"] = cid

    return row, extra
