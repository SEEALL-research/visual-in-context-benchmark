"""
Depth estimation task: raw metric depth is quantized into a fixed number of
bins and rendered with the Turbo colormap so every model can produce an RGB
image as its prediction. The decoded bin centers and raw metric depth are also
returned so unified evaluation can compare against the ground truth in either
representation.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

LoadTarget = Callable[[int], Optional[torch.Tensor]]

# ---------------- turbo LUT ----------------

def get_turbo_lut(num_bins: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Build a (num_bins,3) [0,1] Turbo lookup table used to colorize depth bins.

    Falls back to a grayscale ramp if matplotlib is not installed; predictions
    rendered with the fallback are still consistent across query and contexts.
    """
    try:
        import matplotlib.cm as cm  # type: ignore
        import numpy as np  # type: ignore

        cmap = cm.get_cmap("turbo", num_bins)
        arr = cmap(np.linspace(0, 1, num_bins))[:, :3]  # (B,3)
        lut = torch.tensor(arr, dtype=torch.float32, device=device)
        return lut.clamp(0.0, 1.0)
    except Exception:
        # fallback: simple grayscale (won't crash; but you should install matplotlib)
        x = torch.linspace(0, 1, num_bins, device=device)
        return torch.stack([x, x, x], dim=1)


def depth_raw_to_bins(
    depth_hw: torch.Tensor,
    *,
    num_bins: int,
    depth_min: float,
    depth_max: float,
    ignore_index: int = 255,
    invalid_value: Optional[float] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Quantize metric depth into bin indices over the global ``[depth_min, depth_max]`` range.

    Non-finite samples or pixels matching ``invalid_value`` are tagged with
    ``ignore_index`` so downstream coloring/eval can mask them out.
    Input: (H,W) float metric depth. Output: (H,W) long bin ids in ``[0..B-1]``.
    """
    d = depth_hw.float()

    bad = ~torch.isfinite(d)
    if invalid_value is not None:
        bad = bad | (d == float(invalid_value))

    denom = max(depth_max - depth_min, eps)
    x = (d - depth_min) / denom
    x = x.clamp(0.0, 1.0)

    idx = (x * (num_bins - 1)).round().long()
    idx[bad] = ignore_index
    return idx


def bins_to_turbo_rgb(
    bins_hw: torch.Tensor,
    lut_01: torch.Tensor,
    *,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Render quantized depth bins as a (3,H,W) RGB image via the Turbo LUT.

    Pixels equal to ``ignore_index`` are forced to black, giving a stable image
    target the model can be supervised on.
    """
    b = bins_hw.long()
    H, W = b.shape
    B = lut_01.shape[0]

    bb = b.clamp(0, B - 1)
    rgb = lut_01[bb]  # (H,W,3)
    if ignore_index is not None:
        rgb[b == ignore_index] = 0.0
    return rgb.permute(2, 0, 1).contiguous()


def resize_depth_hw(depth_hw: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize a (H,W) metric depth map to the model input resolution."""
    H_out, W_out = out_hw
    x = depth_hw.unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)
    x = F.interpolate(x, size=(H_out, W_out), mode="bilinear", align_corners=False)
    return x.squeeze(0).squeeze(0)


# ---------------- main builder ----------------

def build_depth_sample(
    *,
    qidx: int,
    cidxs: List[int],
    query_rgb: torch.Tensor,                 # resized (3,H,W)
    context_imgs: Dict[int, torch.Tensor],   # ci -> resized (3,H,W)

    load_target_resized: LoadTarget,         # (H,W) float (ignored; see note below)
    load_target_raw: LoadTarget,             # (Hraw,Wraw) float metric

    # binning params
    num_bins: int = 256,
    depth_min: float = 0.0,
    depth_max: float = 10.0,
    invalid_value: Optional[float] = None,
    ignore_index: int = 255,

    # debugging only
    debug_return_bin_ids: bool = False,
) -> Dict[str, Any]:
    """Convert raw metric depth into the unified Turbo-RGB target the benchmark uses.

    Pipeline per item: load raw metric depth -> resize to model size -> quantize
    to ``num_bins`` over ``[depth_min, depth_max]`` -> color via Turbo. The
    decoded bin centers and resized metric GT are also returned so eval code can
    score predictions either as RGB images or as numeric depth maps.

    NOTE: ``load_target_resized`` is part of the dataset contract but unused
    here -- the builder always rebuilds the Turbo target from raw depth.
    """

    query = query_rgb
    H, W = query_rgb.shape[-2], query_rgb.shape[-1]

    device = query_rgb.device
    turbo_lut = get_turbo_lut(num_bins, device=device)         # (B,3) float [0,1]
    bin_centers = depth_min + ((torch.arange(num_bins, device=device).float() + 0.5) / num_bins) * (depth_max - depth_min)

    # ---------- query ----------
    q_depth_raw = load_target_raw(qidx)  # (Hraw,Wraw) metric
    target_raw = q_depth_raw
    target_raw_shape = tuple(q_depth_raw.shape) if q_depth_raw is not None else None

    q_depth_resized_metric: Optional[torch.Tensor] = None
    q_bin_ids: Optional[torch.Tensor] = None
    target: Optional[torch.Tensor] = None
    target_depth_center: Optional[torch.Tensor] = None

    if q_depth_raw is not None:
        q_depth_raw = q_depth_raw.to(device).float()
        q_depth_resized_metric = resize_depth_hw(q_depth_raw, (H, W))  # (H,W) metric
        q_bin_ids = depth_raw_to_bins(
            q_depth_resized_metric,
            num_bins=num_bins,
            depth_min=depth_min,
            depth_max=depth_max,
            ignore_index=ignore_index,
            invalid_value=invalid_value,
        )
        target = bins_to_turbo_rgb(q_bin_ids, turbo_lut, ignore_index=ignore_index)
        # decoded metric depth from bin centers (useful for eval/debug)
        target_depth_center = bin_centers[q_bin_ids.clamp(0, num_bins - 1)].unsqueeze(0)  # (1,H,W)
        if ignore_index is not None:
            target_depth_center[:, q_bin_ids == ignore_index] = float("nan")

    # ---------- contexts ----------
    contexts: List[Dict[str, Any]] = []
    for ci in cidxs:
        if ci not in context_imgs:
            continue

        c_depth_raw = load_target_raw(ci)
        c_raw_shape = tuple(c_depth_raw.shape) if c_depth_raw is not None else None

        c_tgt: Optional[torch.Tensor] = None
        c_bin_ids: Optional[torch.Tensor] = None
        c_depth_resized_metric: Optional[torch.Tensor] = None
        c_depth_center: Optional[torch.Tensor] = None

        if c_depth_raw is not None:
            c_depth_raw = c_depth_raw.to(device).float()
            c_depth_resized_metric = resize_depth_hw(c_depth_raw, (H, W))
            c_bin_ids = depth_raw_to_bins(
                c_depth_resized_metric,
                num_bins=num_bins,
                depth_min=depth_min,
                depth_max=depth_max,
                ignore_index=ignore_index,
                invalid_value=invalid_value,
            )
            c_tgt = bins_to_turbo_rgb(c_bin_ids, turbo_lut, ignore_index=ignore_index)
            c_depth_center = bin_centers[c_bin_ids.clamp(0, num_bins - 1)].unsqueeze(0)
            if ignore_index is not None:
                c_depth_center[:, c_bin_ids == ignore_index] = float("nan")

        ctx: Dict[str, Any] = {
            "index": ci,
            "image": context_imgs[ci],
            "target": c_tgt,                        # Turbo RGB
            "target_raw": c_depth_raw,              # numeric metric (raw) OR None
            "target_raw_shape": c_raw_shape,
            "target_raw_resized": c_depth_resized_metric,  # numeric metric at (H,W)
            "target_depth_center": c_depth_center,  # (1,H,W) decoded centers
        }
        if debug_return_bin_ids:
            ctx["label_map"] = c_bin_ids           # bin ids, debugging only
        contexts.append(ctx)

    out: Dict[str, Any] = {
        "query": query,
        "target": target,                           # Turbo RGB (model target)
        "target_raw": target_raw,                   # raw numeric GT (metric)
        "target_raw_shape": target_raw_shape,
        "target_raw_resized": q_depth_resized_metric,     # numeric metric at (H,W)
        "target_depth_center": target_depth_center,       # (1,H,W)
        "depth_bin_centers": bin_centers,                 # (B,)
        "depth_turbo_lut": turbo_lut,                     # (B,3)
        "contexts": contexts,
        "target_classes": None,
        "context_classes": None,
    }

    # For backward-compat eval code that looks at label_map first:
    # put numeric resized GT depth there (NOT bins).
    out["label_map"] = q_depth_resized_metric

    if debug_return_bin_ids:
        out["dbg_bin_ids"] = q_bin_ids

    return out
