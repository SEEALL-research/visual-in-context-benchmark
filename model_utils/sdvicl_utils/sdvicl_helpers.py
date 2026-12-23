"""
Setup helper for the SD-VICL baseline (cross-image attention based
appearance transfer / visual ICL).

Model
-----
A reimplementation of "Cross-Image Attention" / appearance-transfer style
ViCL on top of Stable Diffusion. Uses DDPM inversion to obtain latents and
noise for each input image, then runs the SD UNet with cross-image
attention layers active to swap features from the context pairs into the
query.

Responsibility of this file
---------------------------
- Build the model-side ``RunConfig`` (timesteps, attention ranges,
  AdaIN range, swap guidance scale, etc.).
- Construct ``AppearanceTransferModel`` and wrap it with ``SDVICLWrapper``.
- Set ``runner_cfg["continue_inference"]`` so the pipeline knows to enable
  the SimpleLogger continued-run mode.

Connection to ``pipeline_2.py``
-------------------------------
Registry key ``"sdvicl"``. The pipeline forwards ``continue_inference`` to
``run_vicl_batched``; the SimpleLogger uses it to skip rows already logged
in a previous run.

Important config keys (under ``models.SDVICL``)
-----------------------------------------------
``num_timesteps``                    : DDIM steps (default 100).
``cross_attn_64_range_*``            : timestep window for 64x64 cross-attn.
``cross_attn_32_range_*``            : timestep window for 32x32 cross-attn.
``adain_range_*``                    : timestep window for AdaIN.
``swap_guidance_scale``              : strength of cross-image swap (default 3.5).
``contrast_strength``                : contrast augmentation factor.
``skip_steps``                       : DDIM steps to skip at start.
``seed`` / ``temperature``           : sampling controls.
``latents_extraction_path``          : on-disk cache for inverted latents
                                       (sub-folder per ``num_timesteps``).
``image_size``                       : 512 by default.
``context_examples``                 : single int — number of (img, tgt)
                                       context pairs (effectively concatenated
                                       in the batch dim by the SD pipe).
``continue_inference``               : if True, SimpleLogger resumes.

Important: ``batch_size`` is forced to 1 (asserted at runtime) because the
SD batch dimension is reused as the cross-image-attention "samples" axis.
"""
from typing import Dict, Any, Tuple, Union
from pathlib import Path
from model_utils.download_model_weight import download_weights_for_sdvicl
from model_utils.sdvicl_utils.sdvicl_wrapper import SDVICLWrapper
from models.sdvicl.sdvicl_reimplementation.appearance_transfer_model import AppearanceTransferModel
from models.sdvicl.sdvicl_reimplementation.config import Range, RunConfig



def setup_sdvicl(config_data: Dict[str, Any], model_weight_downloads_dir: str | Path,) -> Tuple["SDVICLWrapper", Dict[str, Any]]:
    """Build ``SDVICLWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["SDVICL"]``, downloads weights, builds
    the ``RunConfig`` consumed by ``AppearanceTransferModel``, and wraps
    everything in ``SDVICLWrapper``.

    The cross-attn / AdaIN ranges, ``swap_guidance_scale``,
    ``contrast_strength``, ``skip_steps`` and ``temperature`` are baked
    into the ``RunConfig`` at construction time and are NOT re-read from
    ``runner_cfg`` by the pipeline. ``batch_size`` MUST be 1 (asserted by
    the wrapper) because the SD batch dim is reused as the per-image axis
    cross-image attention exchanges Q/K/V on. ``continue_inference``
    enables SimpleLogger's resume path.

    ``latents_extraction_path`` is the on-disk DDPM-inversion cache; the
    sub-folder ``num_timesteps_<N>`` is appended automatically so caches
    of different timestep counts do not collide.

    Returns
    -------
    (SDVICLWrapper, dict)
        ``runner_cfg`` carries ``batch_size``, ``max_batches``,
        ``num_workers``, ``image_size``, ``context_examples``, ``seed``
        and ``continue_inference``.
    """
    all_models_cfg = config_data.get("models", {})
    sdvicl_cfg = all_models_cfg["SDVICL"]

    # ---- inference settings ----

    # ---- generation settings (runner-level) ----
    num_timesteps       = int(sdvicl_cfg.get("num_timesteps", 100))
    cross_attn_64_range = Range(sdvicl_cfg.get("cross_attn_64_range_start", 10), sdvicl_cfg.get("cross_attn_64_range_end", 90))
    cross_attn_32_range = Range(sdvicl_cfg.get("cross_attn_32_range_start", 10), sdvicl_cfg.get("cross_attn_32_range_end", 70))
    adain_range         = Range(sdvicl_cfg.get("adain_range_start", 20), sdvicl_cfg.get("adain_range_end", 100))
    swap_guidance_scale = float(sdvicl_cfg.get("swap_guidance_scale", 3.5))
    contrast_strength   = float(sdvicl_cfg.get("contrast_strength", 1.67))
    skip_steps          = int(sdvicl_cfg.get("skip_steps", 0))  # both configs use 0; was incorrectly 32
    seed                = int(sdvicl_cfg.get("seed", 0))
    temperature         = float(sdvicl_cfg.get("temperature", 1.0))
    
    latents_extraction_path = Path(sdvicl_cfg.get("latents_extraction_path", None)) / f"num_timesteps_{num_timesteps}"

    # context_examples: single int from config
    context_examples = int(sdvicl_cfg.get("context_examples", 1))

    runner_cfg = {
        "batch_size": int(sdvicl_cfg.get("batch_size", 1)),
        "num_workers": int(sdvicl_cfg.get("num_workers", 4)),
        "seed": seed,
        "num_timesteps": num_timesteps,
        "cross_attn_64_range": cross_attn_64_range,
        "cross_attn_32_range": cross_attn_32_range,
        "adain_range": adain_range,
        "swap_guidance_scale": swap_guidance_scale,
        "contrast_strength": contrast_strength,
        "skip_steps": skip_steps,
        "latents_extraction_path": latents_extraction_path,
        "max_support": context_examples,  # kept for dataset k_context compat
        # num_timesteps, cross_attn_*_range, adain_range, swap_guidance_scale,
        # contrast_strength, skip_steps, temperature are baked into RunConfig/AppearanceTransferModel
        # at construction time and are NOT re-read from runner_cfg by the pipeline.
        "qualitative_max": int(sdvicl_cfg.get("qualitative_max", 2)),
        "qualitative_prob": float(sdvicl_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": sdvicl_cfg.get("qualitative_seed", 0),
        "image_size": int(sdvicl_cfg.get("image_size", 512)),
        "max_batches": sdvicl_cfg.get("max_batches", 10),
        "temperature": temperature,
        # context_examples: the single context size this run uses.
        # num_support is mapped from this value at the pipeline call site.
        "context_examples": context_examples,
        "continue_inference": bool(sdvicl_cfg.get("continue_inference", False)),
    }

    print("[SDVICL] Downloading model weights...")

    ckpt_dir = download_weights_for_sdvicl(out_dir=model_weight_downloads_dir)

    print("[SDVICL] Weights available at: {}".format(ckpt_dir["sdvicl_weights_dir"]))

    rnr_cfg = RunConfig(
        latents_extraction_path=latents_extraction_path,
        domain_name="",
        seed=seed,
        prompt="",
        num_timesteps=num_timesteps,
        use_masked_adain=False,
        cross_attn_64_range=cross_attn_64_range,
        cross_attn_32_range=cross_attn_32_range,
        adain_range=adain_range,
        swap_guidance_scale=swap_guidance_scale,
        contrast_strength=contrast_strength,
        object_noun="",
        skip_steps=skip_steps,
        path_to_weight_folder=ckpt_dir["sdvicl_weights_dir"],
        temperature=temperature,
    )

    model = AppearanceTransferModel(rnr_cfg)

    wrapper = SDVICLWrapper(model=model)

    print("[SVICL] Wrapper initialized.")
    return wrapper, runner_cfg