from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
except ImportError:
    peak_signal_noise_ratio = None
    structural_similarity = None

try:
    import lpips
    _HAS_LPIPS = True
except ImportError:
    lpips = None
    _HAS_LPIPS = False

from sklearn.metrics import mean_squared_error

from .common import _ensure_chw01, _resize_to_match, _attach_context_logging

# ------------------ LPIPS (lazy init) ------------------

_LPIPS_MODEL: Optional["lpips.LPIPS"] = None
_LPIPS_DEVICE: Optional[str] = None

def _get_lpips_model() -> Optional["lpips.LPIPS"]:
    """
    Lazily initialize and return the LPIPS VGG model (module-level singleton).

    The model is created on first call and cached in ``_LPIPS_MODEL``.
    Returns None if the ``lpips`` package is not installed.
    GPU is used when available.
    """
    global _LPIPS_MODEL, _LPIPS_DEVICE
    if not _HAS_LPIPS:
        return None
    if _LPIPS_MODEL is None:
        _LPIPS_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _LPIPS_MODEL = lpips.LPIPS(net="vgg").to(_LPIPS_DEVICE).eval()
    return _LPIPS_MODEL

# ------------------ image metrics ------------------

def _tensor_chw_to_uint8_hwc(x: torch.Tensor) -> np.ndarray:
    """
    Convert a (C, H, W) float tensor in [0, 1] to a (H, W, C) uint8 numpy array.

    Single-channel inputs are broadcast to 3 channels. Values are clamped,
    scaled to [0, 255], rounded, and cast to uint8 — the format expected by
    skimage's PSNR and SSIM functions.
    """
    t = x.detach().cpu().float()
    if t.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(t.shape)}")
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    t = t.clamp(0.0, 1.0) * 255.0
    t = t.round().byte()
    return t.permute(1, 2, 0).numpy()

def _compute_psnr_ssim(pred: torch.Tensor, tgt: torch.Tensor) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute PSNR and SSIM between prediction and target using skimage.

    Args:
        pred: (C, H, W) float tensor in [0, 1], already aligned to tgt resolution.
        tgt:  (C, H, W) float tensor in [0, 1].

    Returns:
        (psnr, ssim) as floats, or (None, None) if skimage is not installed or
        if computation raises an exception (e.g. constant images).
    """
    if peak_signal_noise_ratio is None or structural_similarity is None:
        return None, None

    pred_np = _tensor_chw_to_uint8_hwc(pred)
    tgt_np = _tensor_chw_to_uint8_hwc(tgt)

    try:
        psnr = float(peak_signal_noise_ratio(tgt_np, pred_np, data_range=255))
        ssim = float(structural_similarity(tgt_np, pred_np, channel_axis=-1, data_range=255))
    except Exception:
        psnr, ssim = None, None

    return psnr, ssim

def _compute_lpips(pred: torch.Tensor, tgt: torch.Tensor) -> Optional[float]:
    """
    Compute LPIPS (perceptual distance) between prediction and target.

    LPIPS expects inputs in [-1, 1]; this function handles the [0, 1] → [-1, 1]
    rescaling internally.

    OOM guard: if the longest spatial side exceeds 1024 px, both images are
    downsampled (bilinear) to keep the longest side at 1024 before passing to the
    LPIPS network. This avoids GPU OOM on high-resolution outputs while still
    computing a meaningful perceptual score.

    Args:
        pred: (C, H, W) float tensor in [0, 1].
        tgt:  (C, H, W) float tensor in [0, 1].

    Returns:
        LPIPS distance as a float (lower = more similar), or None if the lpips
        package is not installed.
    """
    model = _get_lpips_model()
    if model is None:
        return None
    device = next(model.parameters()).device

    # Downsample if too large to avoid GPU OOM on high-resolution outputs.
    max_image_size = 1024
    if tgt.shape[1] > max_image_size or tgt.shape[2] > max_image_size:
        largest_side = max(tgt.shape[1], tgt.shape[2])
        scale_factor = max_image_size / largest_side
        new_size = (int(tgt.shape[1] * scale_factor), int(tgt.shape[2] * scale_factor))
        tgt = F.interpolate(tgt.unsqueeze(0).float(), size=new_size, mode="bilinear", align_corners=False).squeeze(0)
        pred = _resize_to_match(pred, tgt)

    pred_t = pred.detach().float().to(device)
    tgt_t = tgt.detach().float().to(device)

    if pred_t.shape[0] == 1:
        pred_t = pred_t.repeat(3, 1, 1)
    if tgt_t.shape[0] == 1:
        tgt_t = tgt_t.repeat(3, 1, 1)

    pred_t = pred_t.clamp(0.0, 1.0) * 2.0 - 1.0
    tgt_t = tgt_t.clamp(0.0, 1.0) * 2.0 - 1.0

    with torch.no_grad():
        d = model(pred_t.unsqueeze(0), tgt_t.unsqueeze(0))
    return float(d.item())

def eval_image_generic(pred: torch.Tensor, tgt: torch.Tensor) -> Dict[str, Any]:
    """
    Compute image quality metrics between a prediction and a target image.

    pred is resized to match tgt's spatial size before metric computation.

    Args:
        pred: (C, H_p, W_p) float tensor in [0, 1].
        tgt:  (C, H_t, W_t) float tensor in [0, 1].

    Returns:
        dict with keys:
            ``mse``   — mean squared error (float),
            ``rmse``  — root mean squared error (float),
            ``psnr``  — peak signal-to-noise ratio in dB (float or None if skimage missing),
            ``ssim``  — structural similarity index (float or None if skimage missing),
            ``lpips`` — perceptual distance, lower = more similar (float or None if lpips missing).
    """
    pred = pred.float()
    tgt = tgt.float()
    pred = _resize_to_match(pred, tgt)

    psnr, ssim = _compute_psnr_ssim(pred, tgt)
    lp = _compute_lpips(pred, tgt)

    pred_np = pred.detach().cpu().numpy().reshape(-1)
    tgt_np  = tgt.detach().cpu().numpy().reshape(-1)
    mse = float(mean_squared_error(tgt_np, pred_np))
    rmse = float(np.sqrt(mse))
    return {"mse": mse, "rmse": rmse, "psnr": psnr, "ssim": ssim, "lpips": lp}

# ------------------ task eval wrappers ------------------

def eval_colorization_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Evaluate a colorization prediction using image quality metrics (MSE, RMSE, PSNR, SSIM, LPIPS).

    Required ``sample`` keys: ``target_raw`` or ``target`` (ground-truth color image).

    Returns:
        (row, extra): row contains ``id``, metric keys from ``eval_image_generic``, and context
        columns. extra is empty or ``{"tgt_vis": ..., "pred_vis": ...}`` when ``return_debug=True``.
    """
    pred = _ensure_chw01(crop)
    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("colorization: sample missing target/target_raw")
    tgt = _ensure_chw01(tgt)

    row: Dict[str, Any] = {"id": sample["query_index"]}
    row.update(eval_image_generic(pred, tgt))
    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["tgt_vis"] = tgt
        extra["pred_vis"] = _resize_to_match(pred, tgt)
    return row, extra

# NOTE: eval_inpainting_sample and eval_colorization_sample are currently identical
# in implementation — both compute image quality metrics against the target image.
# They exist as separate entry points to allow per-task metric tracking in the CSV.
def eval_inpainting_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Evaluate an inpainting prediction using image quality metrics (MSE, RMSE, PSNR, SSIM, LPIPS).

    Required ``sample`` keys: ``target_raw`` or ``target`` (ground-truth inpainted image).

    Returns:
        (row, extra): row contains ``id``, metric keys from ``eval_image_generic``, and context
        columns. extra is empty or ``{"tgt_vis": ..., "pred_vis": ...}`` when ``return_debug=True``.
    """
    pred = _ensure_chw01(crop)
    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("inpainting: sample missing target/target_raw")
    tgt = _ensure_chw01(tgt)

    row: Dict[str, Any] = {"id": sample["query_index"]}
    row.update(eval_image_generic(pred, tgt))
    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["tgt_vis"] = tgt
        extra["pred_vis"] = _resize_to_match(pred, tgt)
    return row, extra

def eval_generic_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Fallback evaluator for unknown or generic image-to-image tasks.

    Computes image quality metrics if a target image is present in ``sample``.
    If no target is found (``target_raw`` and ``target`` are both absent),
    returns an empty row without raising an error — this allows the pipeline
    to process samples where evaluation is not meaningful.

    Returns:
        (row, extra): row contains ``id`` always, plus metric keys when target exists.
        extra is empty or ``{"tgt_vis": ..., "pred_vis": ...}`` when ``return_debug=True``
        and a target was found.
    """
    pred = _ensure_chw01(crop)
    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)

    row: Dict[str, Any] = {"id": sample["query_index"]}
    extra: Dict[str, Any] = {}

    if tgt is None:
        return row, extra

    tgt = _ensure_chw01(tgt)
    row.update(eval_image_generic(pred, tgt))
    _attach_context_logging(row, sample)

    if return_debug:
        extra["tgt_vis"] = tgt
        extra["pred_vis"] = _resize_to_match(pred, tgt)

    return row, extra

def eval_denoising_sample(sample: Dict[str, Any], crop: torch.Tensor, return_debug: bool = False):
    """
    Evaluate a denoising prediction using image quality metrics (MSE, RMSE, PSNR, SSIM, LPIPS).

    Required ``sample`` keys: ``target_raw`` or ``target`` (clean ground-truth image).

    Returns:
        (row, extra): row contains ``id``, metric keys from ``eval_image_generic``, and context
        columns. extra is empty or ``{"tgt_vis": ..., "pred_vis": ...}`` when ``return_debug=True``.
    """
    pred = _ensure_chw01(crop)
    tgt = sample.get("target_raw", None)
    if tgt is None:
        tgt = sample.get("target", None)
    if tgt is None:
        raise ValueError("denoising: sample missing target/target_raw")
    tgt = _ensure_chw01(tgt)

    row: Dict[str, Any] = {"id": sample["query_index"]}
    row.update(eval_image_generic(pred, tgt))
    _attach_context_logging(row, sample)

    extra: Dict[str, Any] = {}
    if return_debug:
        extra["tgt_vis"] = tgt
        extra["pred_vis"] = _resize_to_match(pred, tgt)
    return row, extra

