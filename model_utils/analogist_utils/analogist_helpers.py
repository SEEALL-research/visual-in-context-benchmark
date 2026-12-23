"""Analogist setup helpers (Gu et al., "Analogist: Out-of-the-box Visual
In-Context Learning with Image Diffusion Model", SIGGRAPH 2024).

Registry key ``"analogist"``. Adds the vendored ``Analogist-master`` repo to
``sys.path`` so its modules are importable, then constructs the
``AnalogistWrapper`` and ``runner_cfg`` dict that the shared pipeline runner
expects.
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict
import os

ROOT = Path.cwd()
print(ROOT)

ANALOGIST_ROOT = (ROOT / "models" / "analogist" / "Analogist").resolve()
assert ANALOGIST_ROOT.exists(), f"Analogist-master folder not found: {ANALOGIST_ROOT}"

sys.path.insert(0, str(ANALOGIST_ROOT))

# Only ``Analogist`` is needed here; it pulls in its own pipeline/scheduler/
# attention-editor modules internally. Importing those here too is redundant
# and depends on fragile namespace-package resolution of an ambiguous
# top-level ``models`` (project ./models vs the vendored inner models/).
from analogist import Analogist


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_analogist(
    seed: int = 42,
    num_images_per_prompt: int = 8,
    strength: float = 0.98,
    guidance_scale: float = 15.0,
    sac_start_layer: int = 3,
    sac_end_layer: int = 11,
    cam_start_layer: int = 3,
    cam_end_layer: int = 11,
    scale_sac: float = 1.3,
    device: str = "cuda",
) -> Analogist:
    """Construct and return a ready-to-use ``Analogist`` instance.

    ``Analogist.__init__`` expects an ``argparse.Namespace``. We build one
    here from explicit keyword arguments so callers are not coupled to
    argparse. The ``runwayml/stable-diffusion-inpainting`` weights are
    fetched from HuggingFace Hub on first use (cached by ``diffusers``).
    """
    args = argparse.Namespace(
        seed=seed,
        num_images_per_prompt=num_images_per_prompt,
        strength=strength,
        guidance_scale=guidance_scale,
        sac_start_layer=sac_start_layer,
        sac_end_layer=sac_end_layer,
        cam_start_layer=cam_start_layer,
        cam_end_layer=cam_end_layer,
        scale_sac=scale_sac,
        # Unused at init but present in the original argparse spec.
        res=512,
        input_grid="",
        prompt_file="",
        output_dir="",
    )
    _orig_cwd = os.getcwd()
    try:
        os.chdir(ANALOGIST_ROOT)
        model = Analogist(args)
    finally:
        os.chdir(_orig_cwd)
 
    return model


# ---------------------------------------------------------------------------
# Mask helpers (mirror generate_mask_for_evaluation_4x4 in mae_vqgan_utils)
# ---------------------------------------------------------------------------

def generate_mask_for_analogist_2x2():
    """Inpainting mask for the 2×2 grid layout.

    Analogist uses a pre-built binary PNG mask (``assets/mask_image_inpainting.png``)
    that exposes the bottom-right quadrant for inpainting. This function is a
    no-op placeholder kept for API symmetry with the MAE-VQGAN backend: the
    actual mask is loaded once inside ``Analogist.__init__`` and applied by
    ``Analogist.inpaint``.

    Returns ``None`` so ``AnalogistWrapper.run_vicl_batched`` can detect that
    no external mask injection is needed.
    """
    return None, None


# ---------------------------------------------------------------------------
# Top-level setup  (mirrors setup_maevqgan exactly)
# ---------------------------------------------------------------------------

ANALOGIST_MAX_CONTEXT_EXAMPLES = 1  # 1-shot only (2x2 grid + fixed 2x2 mask/index_sa.pkl)


def setup_analogist(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: str | Path,
):
    """Build ``AnalogistWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["ANALOGIST"]``. Unlike MAE-VQGAN there is
    no separate weight download step: ``diffusers`` fetches
    ``runwayml/stable-diffusion-inpainting`` from HuggingFace Hub and caches
    it locally on first use.

    ``try_true_batch`` is forced to ``False`` because Analogist's
    ``regester_attention_editor`` re-registers per call and is only stable at
    ``B=1``. Analogist is 1-shot only (2×2 grid) and asserts
    ``context_examples == 1``.

    Returns
    -------
    wrapper : AnalogistWrapper
    runner_cfg : dict
        Keys match those produced by ``setup_maevqgan`` so both wrappers
        are interchangeable in the shared pipeline runner.
    """
    from model_utils.analogist_utils.analogist_wrapper import AnalogistWrapper

    all_models_cfg_dict = config_data.get("models", {})
    analogist_cfg = all_models_cfg_dict["ANALOGIST"]

    # --- Inference hyperparameters (all optional; fall back to Analogist defaults) ---
    seed                  = int(analogist_cfg.get("seed",                   42))
    num_images_per_prompt = int(analogist_cfg.get("num_images_per_prompt",   8))
    strength              = float(analogist_cfg.get("strength",           0.98))
    guidance_scale        = float(analogist_cfg.get("guidance_scale",     15.0))
    sac_start_layer       = int(analogist_cfg.get("sac_start_layer",         3))
    sac_end_layer         = int(analogist_cfg.get("sac_end_layer",          11))
    cam_start_layer       = int(analogist_cfg.get("cam_start_layer",         3))
    cam_end_layer         = int(analogist_cfg.get("cam_end_layer",          11))
    scale_sac             = float(analogist_cfg.get("scale_sac",           1.3))
    analogist_image_size  = int(analogist_cfg.get("image_size",            512))
    context_examples      = int(analogist_cfg.get("context_examples",        1))
    assert 1 <= context_examples <= ANALOGIST_MAX_CONTEXT_EXAMPLES, (
        f"[ANALOGIST] context_examples={context_examples} is unsupported: "
        f"Analogist is 1-shot only and requires context_examples=1 (2x2 grid)."
    )

    runner_cfg = {
        "batch_size":       int(analogist_cfg.get("batch_size",      1)),
        "max_batches":      analogist_cfg.get("max_batches",         10),
        "num_workers":      int(analogist_cfg.get("num_workers",      4)),
        "qualitative_max":  int(analogist_cfg.get("qualitative_max",  2)),
        "qualitative_prob": float(analogist_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": analogist_cfg.get("qualitative_seed",     0),
        "max_support":      context_examples,
        "image_size":       analogist_image_size,
        "try_true_batch":   False,   # forced: attention editor is B=1 only
        "context_examples": context_examples,
    }

    # --- Model loading (HuggingFace Hub; no manual download needed) ---
    print("[ANALOGIST] Loading runwayml/stable-diffusion-inpainting …")
    model = load_analogist(
        seed=seed,
        num_images_per_prompt=num_images_per_prompt,
        strength=strength,
        guidance_scale=guidance_scale,
        sac_start_layer=sac_start_layer,
        sac_end_layer=sac_end_layer,
        cam_start_layer=cam_start_layer,
        cam_end_layer=cam_end_layer,
        scale_sac=scale_sac,
        device="cuda",
    )
    print("[ANALOGIST] Model loaded.")

    # Init value for fn_gen_mask is the 2×2 variant; run_vicl_batched
    # re-selects based on num_support before each call — same pattern as
    # MaeVqganWrapper.
    wrapper = AnalogistWrapper(
        model=model,
        fn_gen_mask=generate_mask_for_analogist_2x2,
        fn_gen_image=None,   # Analogist.inpaint owns the full forward; no
                             # separate fn_gen_image hook is needed.
        device="cuda",
        image_size=analogist_image_size,
        analogist_root=ANALOGIST_ROOT,
    )

    print("[ANALOGIST] Wrapper initialized.")
    return wrapper, runner_cfg