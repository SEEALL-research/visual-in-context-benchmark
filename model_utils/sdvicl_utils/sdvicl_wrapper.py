"""
SDVICL inference wrapper for ``pipeline_2``.

Image flow
----------
1. For each input (query + every context img + every context tgt) the
   wrapper inverts via DDPM (``invert``) to obtain a ``latents`` tensor and
   a sequence of noise tensors ``zs``. These are cached on disk under
   ``model.config.latents_extraction_path / <name>(.pt | _ddpm_noise.pt)``
   to amortise the cost across runs.
2. The wrapper sets the model's per-image latents/noise via
   ``set_latents`` / ``set_noise``, then drives ``model.pipe(...)`` over
   ``num_timesteps`` DDIM steps with cross-image attention enabled.
3. The output that lands in the slot of the original query (batch-dim
   index 0) is the predicted target image.

Latent file naming
------------------
- For tasks whose **input** is generated online (``inpainting``,
  ``denoising``, ``colorization``) the cache key is suffixed with the task
  name to avoid collisions with the raw-image cache.
- For tasks whose **target** is generated online (``rotation``, ``flip``)
  the suffix is added on the target side.
- Otherwise the raw image's stem is used.

Single-batch constraint
-----------------------
``batch_size == 1`` is required (asserted) because the SD batch dimension
is reused inside the model to carry [query, ctx_in_0, ctx_out_0, ...]
along which cross-image attention exchanges Q/K/V.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from evaluation.metrics import get_eval_fn

from models.sdvicl.sdvicl_reimplementation.utils.latent_utils import get_init_latents_and_noises
from models.sdvicl.sdvicl_reimplementation.config import Range
from models.sdvicl.sdvicl_reimplementation.utils.ddpm_inversion import invert

# ---- tiny helpers ----
def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


def _to_hwc01_rgb(x: Any) -> np.ndarray:
    """Convert PIL/np/torch to HWC float32 RGB in [0,1]."""
    if isinstance(x, Image.Image):
        return (np.asarray(x.convert("RGB")).astype(np.float32) / 255.0)

    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            mn, mx = float(a.min()), float(a.max())
            a = (a - mn) / (mx - mn + 1e-12)
            a = np.repeat(a[..., None], 3, axis=-1)
        elif a.ndim == 3:
            # CHW -> HWC if needed
            if a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
                a = np.transpose(a, (1, 2, 0))
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            if a.shape[-1] > 3:
                a = a[..., :3]
        else:
            raise ValueError(f"Unsupported ndarray shape: {a.shape}")

        a = a.astype(np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        return np.clip(a, 0.0, 1.0)

    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 2:
            a = t.float().numpy()
            mn, mx = float(a.min()), float(a.max())
            a = (a - mn) / (mx - mn + 1e-12)
            a = np.repeat(a[..., None], 3, axis=-1)
            return a.astype(np.float32)

        if t.ndim == 3:
            # CHW or HWC
            if t.shape[-1] == 3:
                a = t.float().numpy()
            else:
                a = t.float().permute(1, 2, 0).numpy()
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            if a.shape[-1] > 3:
                a = a[..., :3]
            if a.max() > 1.5:
                a = a / 255.0
            return np.clip(a, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unsupported type for image: {type(x)}")


def _resize_hwc01(img: np.ndarray, side: int) -> np.ndarray:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    pil = pil.resize((side, side), Image.BICUBIC)
    return (np.asarray(pil).astype(np.float32) / 255.0)


def _save_hwc01_png(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def _save_chw01_png(path: Path, x: torch.Tensor):
    """Save CHW float [0,1] as png."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = x.detach().float().cpu().clamp(0, 1)
    if t.ndim != 3:
        raise ValueError(f"Expected CHW, got {tuple(t.shape)}")
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


class SDVICLWrapper:
    """SDVICL VICL wrapper.

    Prompt format
    -------------
    Query and context images are concatenated along the SD batch
    dimension as::

        [query, ctx_img_0, ctx_tgt_0, ..., ctx_img_K, ctx_tgt_K]

    Each entry is DDPM-inverted into a (latent, noise) pair and fed to
    ``model.pipe`` with cross-image attention enabled. The output that
    lands in the slot of the original query (batch index 0) is the
    predicted target image.
    """

    def __init__(self, model):
        """``model`` is an ``AppearanceTransferModel`` built from a ``RunConfig``."""
        self.model = model

    def compute_or_load_latents_and_noise(self, image, latent_name):
        """
        Return ``(latents, zs)`` for one image, computed on the fly or
        loaded from the on-disk cache at
        ``self.model.config.latents_extraction_path / latent_name(.pt | _ddpm_noise.pt)``.

        DDPM inversion uses ``cfg_scale_src=3.5``, ``eta=1.0`` and the
        configured ``num_timesteps``. Inputs are assumed to be already in
        ``[0,1]`` and are shifted to ``[-1,1]`` before inversion (SD VAE
        convention). The result is always returned on cuda.
        """
        current_latent_file_name = Path(self.model.config.latents_extraction_path) / (latent_name + ".pt")
        current_noise_file_name = Path(self.model.config.latents_extraction_path) / (latent_name + "_ddpm_noise.pt")

        if current_latent_file_name.exists() and current_noise_file_name.exists():
            return torch.load(current_latent_file_name).to("cuda"), torch.load(current_noise_file_name).to("cuda")
        else:
            # Bring image into correct value interval
            image = image * 2.0 - 1.0  # Assuming input image is in [0,1], convert to [-1,1]

            zs, latents = invert(x0=image.unsqueeze(0).to('cuda'),
                                 pipe=self.model.pipe,
                                 prompt_src="",
                                 num_diffusion_steps=self.model.config.num_timesteps,
                                 cfg_scale_src=3.5,
                                 eta=1.0)

            torch.save(latents, current_latent_file_name)
            torch.save(zs, current_noise_file_name)

            return latents.to("cuda"), zs.to("cuda")

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/sdvicl_preds",
        device: str = "cuda",
        batch_size: int = 1,
        max_batches: int | None = None,
        try_true_batch: bool = False,   # unused for SDVICL; kept for API compatibility
        num_workers: int = 4,
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,  # maps to num_support>1 usage (prompt pairs)
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
        # SDVICL-specific knobs (passed through)
        continue_inference: bool = False,
    ):
        """
        Sequential SDVICL inference (DDPM-inversion + cross-image-attention SD).

        Per-sample steps
        ----------------
        1. (Optionally) skip if ``logger.query_ids_already_processed`` knows
           the query id (resume support).
        2. Build ``latent_names`` and ``images_to_process`` for
           ``[query, ctx_img_0, ctx_tgt_0, ..., ctx_img_K, ctx_tgt_K]``
           (online-generated inputs/targets get task-suffixed cache keys).
        3. Invert each through DDPM (``compute_or_load_latents_and_noise``).
        4. Set them on the model and run ``model.pipe(...)`` with
           cross-image attention enabled inside
           ``Range(start_step, end_step)``.
        5. Hand the predicted image to ``eval_fn`` and dump qualitative
           artifacts.

        ``batch_size != 1`` is rejected because the SD batch dim is reused as
        the per-image axis the cross-image attention layers exchange Q/K/V on.
        """

        assert batch_size == 1, "SDVICLWrapper only supports batch_size=1, as batchdim is used for  Q, K, V exchange in diffusion. Please set batch_size=1."

        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(num_workers, os.cpu_count() or 1),
            pin_memory=(device == "cuda"),
            collate_fn=_collate_as_list,
        )

        task = getattr(ds, "task", None)
        eval_fn = get_eval_fn(task)

        rng = random.Random(qualitative_seed or 0)
        qual_saved = 0
        global_idx = 0
        batches_done = 0

        print(f"[SDVICL] Running task={task} with batch_size={batch_size}, max_batches={max_batches or 'ALL'} on {device} …")

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                break

            B = len(batch_samples)
            if B == 0:
                continue

            # --- 1) build prompts ---
            prompts: List[np.ndarray] = []
            dbg_list: List[Dict[str, Any]] = []
            ids: List[int] = []
            latents_list: List[torch.Tensor] = []
            zs_list: List[torch.Tensor] = []

            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx + i))
                ids.append(idx) 

                if idx in logger.query_ids_already_processed if logger is not None and hasattr(logger, "query_ids_already_processed") else set():
                    print(f"[SDVICL] Skipping already processed query with id={idx}")
                    continue

                # In case input is image that was processed online
                if ds.task in ["inpainting", "denoising", "colorization"]:
                    latent_names = [Path(loader.dataset._image_path(idx)).stem + "_" + ds.task]
                else:
                    latent_names = [Path(loader.dataset._image_path(idx)).stem]

                images_to_process = [sample["query"]]

                for ctx_i, ctx in enumerate(sample.get("contexts", [])):
                    images_to_process.append(ctx["image"])
                    images_to_process.append(ctx["target"])
                    
                    # In case input is image that was processed online --> save latent / load latent to / form task specific location
                    if ds.task in ["inpainting", "denoising", "colorization"]:
                        latent_names.append(Path(loader.dataset._image_path(sample.get("context_indices", [])[ctx_i])).stem + "_" + ds.task)
                    else:
                        latent_names.append(Path(loader.dataset._image_path(sample.get("context_indices", [])[ctx_i])).stem)

                    # In case output is image that was processed online --> save latent / load latent to / form task specific location
                    if ds.task in ["rotation", "flip"]:
                        latent_names.append(Path(loader.dataset._image_path(sample.get("context_indices", [])[ctx_i])).stem + "_" + ds.task)
                    else:
                        if ds.lbl_dir is None or ds.target_dir_idx is None:
                            latent_names.append(Path(loader.dataset._image_path(sample.get("context_indices", [])[ctx_i])).stem)
                        else:
                            latent_names.append(Path(loader.dataset._label_path(sample.get("context_indices", [])[ctx_i])).stem)
                
                for curr_latent_name, curr_image in zip(latent_names, images_to_process):
                    current_latents, current_zs = self.compute_or_load_latents_and_noise(curr_image, curr_latent_name)
                    latents_list.append(current_latents)
                    zs_list.append(current_zs)

                # --- Inference ----
                self.model.set_latents(latents_list[0], latents_list[1:])
                self.model.set_noise(zs_list[0], zs_list[1:])

                init_latents, init_zs = get_init_latents_and_noises(model=self.model, cfg=self.model.config)

                self.model.pipe.scheduler.set_timesteps(self.model.config.num_timesteps)
                self.model.enable_edit = True  # Activate our cross-image attention layers
                start_step = min(self.model.config.cross_attn_32_range.start, self.model.config.cross_attn_64_range.start)
                end_step = max(self.model.config.cross_attn_32_range.end, self.model.config.cross_attn_64_range.end)

                latents = self.model.pipe(
                    prompt=[""] * len(init_zs),
                    latents=init_latents,
                    guidance_scale=1.0,
                    num_inference_steps=self.model.config.num_timesteps,
                    swap_guidance_scale=self.model.config.swap_guidance_scale,
                    callback=self.model.get_adain_callback(),
                    eta=1.0,
                    zs=init_zs,
                    generator=torch.Generator('cuda').manual_seed(self.model.config.seed),
                    cross_image_attention_range=Range(start=start_step, end=end_step),
                    output_type="latent"
                    ).images

                # VAE decode: predicted target lands in the query slot (batch index 0).
                with torch.no_grad():
                    image = self.model.pipe.vae.decode(
                        latents[:1] / self.model.pipe.vae.config.scaling_factor
                    ).sample
                pred = (image / 2 + 0.5).clamp(0, 1)[0]

                sample["_vicl_use_multi_context"] = bool(use_multi_context and num_support > 1)
                sample["_vicl_num_support"] = int(num_support)
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                # EXACTLY like other models get evaluated
                out = eval_fn(sample, pred, return_debug=want_qual)

                # support eval fns that return row OR (row, extra)
                if isinstance(out, tuple) and len(out) == 2:
                    row, extra = out
                else:
                    row, extra = out, {}

                # --- enforce stable ids for logging/filenames ---
                idx_for_files = row.get("id", None)
                if idx_for_files is None:
                    # many of your eval fns use "idx"
                    idx_for_files = row.get("idx", None)
                if idx_for_files is None:
                    idx_for_files = sample.get("query_index", sample.get("index", idx))
                idx_for_files = int(idx_for_files)

                row["id"] = idx_for_files
                row["query_index"] = idx_for_files

                if logger is not None:
                    logger.log(row)

                # --- qualitative saving (like PromptDiffusion wrapper) ---
                if want_qual:

                    #### ------------
                    ctxs = sample.get("contexts", [])
                    if not isinstance(ctxs, (list, tuple)):
                        ctxs = []

                    dbg_ctx = []
                    for i in range(num_support):
                        ctx = ctxs[context_idx + i]

                        # for qualitative: store views for debugging
                        dbg_ctx.append({
                            "x": _to_hwc01_rgb(ctx["image"]),
                            "y": _to_hwc01_rgb(ctx["target"]),
                            "index": ctx.get("index", None),
                        })
                    
                    dbg = {
                        "query_x": _to_hwc01_rgb(sample["query"]),
                        "query_y": _to_hwc01_rgb(sample.get("target", sample.get("target_raw", sample["query"])))
                                if sample.get("target", None) is not None else None,
                        "contexts": dbg_ctx,
                    }

                    # query input
                    _save_hwc01_png(out_dir / f"query_{idx_for_files:06d}.png", dbg["query_x"])

                    # first few contexts used
                    for j, c in enumerate(dbg["contexts"]):
                        _save_hwc01_png(out_dir / f"ctx{j}_query_{idx_for_files:06d}.png", c["x"])
                        _save_hwc01_png(out_dir / f"ctx{j}_target_{idx_for_files:06d}.png", c["y"])

                    # GT target (if exists)
                    if dbg.get("query_y") is not None:
                        _save_hwc01_png(out_dir / f"tgt_{idx_for_files:06d}.png", dbg["query_y"])

                    # prediction
                    _save_chw01_png(out_dir / f"pred_{idx_for_files:06d}.png", pred)

                    dbg_imgs = extra.get("debug_imgs", None) if isinstance(extra, dict) else None
                    if isinstance(dbg_imgs, dict):
                        for name, img in dbg_imgs.items():
                            # img might be CHW torch or HWC np; handle both
                            if torch.is_tensor(img):
                                _save_chw01_png(out_dir / f"{name}_{idx_for_files:06d}.png", img)
                            else:
                                _save_hwc01_png(out_dir / f"{name}_{idx_for_files:06d}.png", _to_hwc01_rgb(img))

                    qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        # flush logger if it supports it
        if logger is not None and hasattr(logger, "flush"):
            try:
                logger.flush()
            except Exception:
                pass

        print(f"[SDVICL] DONE with {task}. Saved to: {out_dir.resolve()}")
