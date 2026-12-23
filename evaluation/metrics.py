from .tasks.common import (
    set_segmentation_palette,
    seg_cmap_to_palette,
    resize_labels_nearest,
)
from .tasks.dispatch import get_eval_fn

eval_fn = get_eval_fn

__all__ = [
    "get_eval_fn",
    "set_segmentation_palette",
    "seg_cmap_to_palette",
    "resize_labels_nearest",
]
