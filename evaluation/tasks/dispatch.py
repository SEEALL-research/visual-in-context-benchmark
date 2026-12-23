from typing import Optional, Callable, Dict, Any, Tuple
import torch

from .image_quality import eval_colorization_sample, eval_inpainting_sample, eval_denoising_sample, eval_generic_sample
from .segmentation import eval_segmentation_sample
from .depth import eval_depth_sample_entry
from .edge_detection import eval_edge_detection_sample
from .object_detection import eval_obj_detection_sample
from .keypoint_detection import eval_keypoint_detection_sample
"""
    Signature shared by all per-task evaluation functions:
    eval_fn(sample: Dict, crop: Tensor, return_debug: bool = False)
        -> (row: Dict[str, Any], extra: Dict[str, Any])
    ``row`` is a flat dict of scalar metrics (written to CSV).
    ``extra`` carries optional debug tensors / raw data (not logged by default).
"""
EvalFn = Callable[[Dict[str, Any], torch.Tensor], Tuple[Dict[str, Any], Dict[str, Any]]]

def get_eval_fn(task: Optional[str]) -> EvalFn:
    """
    Return the evaluation function for a given task name.

    Task name matching is case-insensitive. Unknown task names fall back to
    ``eval_generic_sample``, which computes image-quality metrics if a target
    image is present and returns an empty row otherwise.

    Known task names and their eval functions:
        "colorization"       → eval_colorization_sample
        "inpainting"         → eval_inpainting_sample
        "denoising"          → eval_denoising_sample
        "segmentation"       → eval_segmentation_sample
        "depth"              → eval_depth_sample_entry
        "edge-detection"     → eval_edge_detection_sample
        "object-detection"   → eval_obj_detection_sample
        "keypoint-detection" → eval_keypoint_detection_sample
        <anything else>      → eval_generic_sample (fallback)

    Args:
        task: task name string (or None for fallback).

    Returns:
        An EvalFn callable.
    """
    t = str(task or "").lower()

    if t == "colorization":
        return eval_colorization_sample
    if t == "inpainting":
        return eval_inpainting_sample
    if t == "denoising":
        return eval_denoising_sample
    if t == "segmentation":
        return eval_segmentation_sample
    if t == "depth":
        return eval_depth_sample_entry
    if t == "edge-detection":
        return eval_edge_detection_sample
    if t == "object-detection":
        return eval_obj_detection_sample
    if t == "keypoint-detection":
        return eval_keypoint_detection_sample
    return eval_generic_sample
