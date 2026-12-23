"""IMProv setup helpers.

Registry key ``"improv"``.  Loads ``IMProvPipeline`` from a HuggingFace
Hub directory (or a local path) and returns an ``IMProvWrapper`` together
with a ``runner_cfg`` dict ready for ``IMProvWrapper.run_vicl_batched``.

Typical YAML config block::

    models:
      IMPROV:
        hf_dir: "xvjiarui/IMProv-v1-0"   # HF Hub id or local path
        image_size: 224
        guidance_scale: 1.0
        num_inference_steps: 1
        choice_temperature: 0.0
        context_examples: 1              # 1-shot only (2x2 grid)
        batch_size: 1
        max_batches: null                # null = run all
        num_workers: 4
        qualitative_max: 20
        qualitative_prob: 0.05
        qualitative_seed: 0
        seed: 42
"""


import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

# The IMProv package is vendored under ``models/improv/IMProv`` and is not
# pip-installed; its modules import each other as the top-level ``improv``
# package, so the containing dir must be on ``sys.path`` before importing it
# (mirrors the bootstrap in improv_wrapper.py and the other model helpers).
_IMPROV_ROOT = (Path.cwd() / "models" / "improv" / "IMProv").resolve()
assert _IMPROV_ROOT.exists(), f"IMProv folder not found: {_IMPROV_ROOT}"
if str(_IMPROV_ROOT) not in sys.path:
    sys.path.insert(0, str(_IMPROV_ROOT))

from models.improv.IMProv.improv.pipelines.pipeline_improv import IMProvPipeline


# ---------------------------------------------------------------------------
# Mask helper (kept here for symmetry with mae_vqgan_helpers)
# ---------------------------------------------------------------------------


def generate_mask_for_evaluation_improv(
    image_size: int = 224,
    padding: int = 1,
) -> Tuple[torch.Tensor, int]:
    """Binary mask that hides the bottom-right quadrant of the 2×2 grid.

    IMProv represents the mask as a ``(1, 1, H, W)`` float tensor where
    ``1`` means *masked* (to be inpainted) and ``0`` means *visible*.

    Returns
    -------
    mask : torch.Tensor
        Shape ``(1, 1, image_size, image_size)``, dtype float32.
    num_masked_pixels : int
        Number of masked pixels (useful for logging / sanity checks).
    """
    mask = torch.zeros(1, 1, image_size, image_size, dtype=torch.float32)

    # Bottom-right quadrant starts at the midpoint.
    mid = image_size // 2
    mask[:, :, mid:, mid:] = 1.0

    num_masked = int(mask.sum().item())
    return mask, num_masked


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_improv(
    hf_dir: str,
    device: str = "cuda",
) -> IMProvPipeline:
    """Load ``IMProvPipeline`` from *hf_dir* (Hub id or local path).

    The pipeline is returned in eval mode and moved to *device*.
    """
    print(f"[IMProv] Loading pipeline from {hf_dir!r} …")
    pipeline = IMProvPipeline.from_pretrained(
        pretrained_model_name_or_path=hf_dir,
        low_cpu_mem_usage=False
        )
    _device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    pipeline = pipeline.to(_device)
    return pipeline


# ---------------------------------------------------------------------------
# Public setup entry-point
# ---------------------------------------------------------------------------


IMPROV_MAX_CONTEXT_EXAMPLES = 1  # 1-shot only (2x2 grid)


def setup_improv(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: Optional[str | Path] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build ``IMProvWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["IMPROV"]``.  The ``hf_dir`` key may be
    either a HuggingFace Hub model id (e.g. ``"xvjiarui/IMProv-v1-0"``) or
    an absolute / relative local path.

    ``model_weight_downloads_dir`` is accepted for API symmetry with
    ``setup_maevqgan`` but is not used: IMProv weights are managed by the
    ``diffusers``/HF Hub cache automatically.

    IMProv is 1-shot only (2x2 grid) and asserts ``context_examples == 1``.

    Returns
    -------
    wrapper : IMProvWrapper
    runner_cfg : dict
        Ready to be unpacked into ``wrapper.run_vicl_batched(**runner_cfg)``.
    """
    from model_utils.improv_utils.improv_wrapper import IMProvWrapper  # local import

    all_models_cfg = config_data.get("models", {})
    improv_cfg = all_models_cfg["IMPROV"]

    hf_dir: str = improv_cfg["hf_dir"]
    image_size: int = int(improv_cfg.get("image_size", 224))
    context_examples: int = int(improv_cfg.get("context_examples", 1))
    assert 1 <= context_examples <= IMPROV_MAX_CONTEXT_EXAMPLES, (
        f"[IMProv] context_examples={context_examples} is unsupported: "
        f"IMProv is 1-shot only and requires context_examples=1 (2x2 grid)."
    )

    runner_cfg: Dict[str, Any] = {
        "batch_size": int(improv_cfg.get("batch_size", 1)),
        "max_batches": improv_cfg.get("max_batches", None),
        "num_workers": int(improv_cfg.get("num_workers", 4)),
        "guidance_scale": float(improv_cfg.get("guidance_scale", 1.0)),
        "num_inference_steps": int(improv_cfg.get("num_inference_steps", 1)),
        "choice_temperature": float(improv_cfg.get("choice_temperature", 0.0)),
        "seed": int(improv_cfg.get("seed", 42)),
        "qualitative_max": int(improv_cfg.get("qualitative_max", 20)),
        "qualitative_prob": float(improv_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": improv_cfg.get("qualitative_seed", 0),
        # 1-shot context
        "num_support": 1,
        "use_multi_context": False,
        "context_idx": 0,
        # pipeline resolution
        "image_size": image_size,
        "context_examples": context_examples,
    }

    pipeline = load_improv(hf_dir=hf_dir, device="cuda")

    wrapper = IMProvWrapper(
        pipeline=pipeline,
        device="cuda",
        image_size=image_size,
    )

    print(
        f"[IMProv] Wrapper initialised. "
        f"context_examples={context_examples}, image_size={image_size}."
    )
    return wrapper, runner_cfg