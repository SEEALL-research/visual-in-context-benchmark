"""IMProv inference wrapper for ``pipeline_2``.

The pipeline is built around the ``IMProvPipeline`` (mask-based MAE
inpainting conditioned on text).  A 2x2 grid is constructed per sample:

    [ support_img | support_tgt ]
    [ query_img   | placeholder ]

The bottom-right quadrant (the query target) is masked so the model must
inpaint it.  After inference the predicted tile is cropped and handed to
``eval_fn``.

Context handling
----------------
- Single context  (``num_support == 1``): 2×2 grid using
  ``contexts[context_idx]``.
- Multi-context  (``num_support  > 1``): repeated 2×2 call once per
  context, then the predictions are averaged (probability-level ensemble).
  Up to ``num_support`` contexts are used; extras are silently dropped.

The wrapper is task-agnostic: ``eval_fn`` (selected from ``ds.task``)
consumes the cropped prediction tile.
"""

import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader

# The IMProv package is vendored under ``models/improv/IMProv`` and is not
# pip-installed. Its modules import each other as the top-level ``improv``
# package (e.g. pipeline_improv.py does ``from improv.modeling... import``),
# so the containing dir must be on ``sys.path`` before any improv import
# executes — mirroring the bootstrap used by the other model wrappers.
_IMPROV_ROOT = (Path.cwd() / "models" / "improv" / "IMProv").resolve()
assert _IMPROV_ROOT.exists(), f"IMProv folder not found: {_IMPROV_ROOT}"
if str(_IMPROV_ROOT) not in sys.path:
    sys.path.insert(0, str(_IMPROV_ROOT))

from improv.modeling.meta_arch.utils import create_grid_from_batch
from improv.pipelines.pipeline_improv import IMProvPipeline
from evaluation.metrics import get_eval_fn


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGE_SIZE = 224
PADDING = 1
TILE_SIDE = IMAGE_SIZE // 2 - PADDING  # 111 px per quadrant


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _collate_as_list(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preserve the original dict structure instead of stacking tensors."""
    return batch


def _to_chw01(x: Any) -> torch.Tensor:
    """Best-effort convert PIL / np / torch input to CHW float in [0, 1]."""
    if isinstance(x, Image.Image):
        arr = np.array(x.convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            a = (a - a.min()) / (a.max() - a.min() + 1e-12)
            a = np.repeat(a[..., None], 3, axis=-1)
        if a.ndim == 3 and a.shape[-1] in (1, 3):
            if a.dtype != np.uint8:
                a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            return torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
        if a.ndim == 3 and a.shape[0] in (1, 3):
            t = torch.from_numpy(a).float()
            if t.max() > 1.0:
                t = t / 255.0
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            return t.clamp(0, 1)

    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.dtype != torch.float32:
            t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        if t.ndim == 3 and t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t.clamp(0, 1)

    raise ValueError(f"Unsupported type for _to_chw01: {type(x)}")


def _resize_bilinear(chw: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(
        chw.unsqueeze(0), size=(side, side), mode="bilinear", align_corners=False
    ).squeeze(0)


def _resize_mask_maxpool(chw: torch.Tensor, side: int) -> torch.Tensor:
    """Downsample a binary / soft mask with max-pool to preserve thin edges."""
    x = chw.clamp(0, 1)
    if x.shape[0] == 3:
        x = x.max(dim=0, keepdim=True).values
    else:
        x = x[:1]
    x = F.adaptive_max_pool2d(x.unsqueeze(0), output_size=(side, side)).squeeze(0)
    return x.repeat(3, 1, 1)


def _save_any_rgb(path: Path, x: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = x.detach().cpu()
    if t.ndim == 2:
        t = t.unsqueeze(0).repeat(3, 1, 1)
    if t.max() <= 1.0:
        t = (t * 255).clamp(0, 255)
    arr = t.permute(1, 2, 0).byte().numpy()
    Image.fromarray(arr).save(path)


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------


class IMProvGridBuilder:
    """Utility that converts a sample dict into a 2×2 input grid + mask.

    The grid layout (each cell ``TILE_SIDE × TILE_SIDE``, padding 1 px)::

        [ support_img | support_tgt ]
        [ query_img   | zero_pad    ]

    The returned ``input_mask`` has 1 in the bottom-right quadrant
    (the region IMProv must inpaint).
    """

    _transform = T.Compose(
        [
            T.Resize(
                (TILE_SIDE, TILE_SIDE),
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.ToTensor(),
        ]
    )

    @classmethod
    def _pil_from_any(cls, x: Any) -> Image.Image:
        if isinstance(x, Image.Image):
            return x.convert("RGB")
        arr = _to_chw01(x).permute(1, 2, 0).numpy()
        return Image.fromarray((arr * 255).astype(np.uint8))

    # @classmethod
    # def _mask_pil_from_any(cls, x: Any, task: str) -> Image.Image:
    #     """Return a single-channel mask PIL, handling segmentation / depth."""
    #     if isinstance(x, Image.Image):
    #         return x.convert("L")
    #     chw = _to_chw01(x)
    #     if task == "segmentation":
    #         # Max-pool preserves thin boundaries.
    #         chw = _resize_mask_maxpool(chw, TILE_SIDE)
    #     gray = chw.mean(0)
    #     arr = (gray.numpy() * 255).clip(0, 255).astype(np.uint8)
    #     return Image.fromarray(arr, mode="L")

    @classmethod
    def build(
        cls,
        sample: Dict[str, Any],
        context_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(init_image, input_mask)`` ready for ``IMProvPipeline``.
 
        Both tensors are ``(1, C, H, W)`` where ``H = W = IMAGE_SIZE``.
        ``input_mask`` is binary ``{0, 1}`` and singles out the
        bottom-right quadrant.
 
        The support mask (``support_mask``) is kept as a **single-channel**
        ``(1, 1, H, W)`` tensor — never inflated to 3 channels — matching
        what the demo notebook passes to ``create_grid_from_batch``.  The
        earlier code that called ``.repeat(3, 1, 1)`` on the mask was the
        root cause of the white / washed-out support target in the grid.
        """
        task = str(sample.get("task", "")).lower()
        ctxs = sample.get("contexts", [])
        q_raw = sample["query"]
 
        # --- query image (always RGB) ---
        q_img_pil = cls._pil_from_any(q_raw)
        q_img_t = cls._transform(q_img_pil)  # (3, TILE_SIDE, TILE_SIDE)
 
        # --- support image + mask ---
        if ctxs and context_idx < len(ctxs):
            ctx = ctxs[context_idx]
            s_img_pil = cls._pil_from_any(ctx.get("image", q_img_pil))
            s_img_t = cls._transform(s_img_pil)  # (3, TILE_SIDE, TILE_SIDE)
 
            s_tgt_raw = ctx.get("target", None)
            if s_tgt_raw is not None:
                if task == "edge-detection":
                    # Edge maps: single-channel, max-pool to preserve thin lines
                    chw = _to_chw01(s_tgt_raw)
                    chw = _resize_mask_maxpool(chw, TILE_SIDE)  # (1, H, W)
                    gray = chw[0]
                    arr = (gray.numpy() * 255).clip(0, 255).astype(np.uint8)
                    s_mask_pil = Image.fromarray(arr, mode="L")
                    s_mask_t = cls._transform(s_mask_pil)       # (1, H, W)
                    s_mask_t = (s_mask_t > 0.5).float()
                else:
                    # Segmentation, depth, colorization etc: pass target through as RGB
                    # so the color information is preserved in the grid
                    s_mask_pil = cls._pil_from_any(s_tgt_raw)   # RGB
                    s_mask_t = cls._transform(s_mask_pil)        # (3, H, W)
            else:
                s_mask_t = torch.zeros(1, TILE_SIDE, TILE_SIDE)
 
        batch = {
            "support_img":  s_img_t.unsqueeze(0),   # (1, 3, TILE_SIDE, TILE_SIDE)
            "support_mask": s_mask_t.unsqueeze(0),  # (1, 1, TILE_SIDE, TILE_SIDE)
            "query_img":    q_img_t.unsqueeze(0),   # (1, 3, TILE_SIDE, TILE_SIDE)
        }
 
        init_image, input_mask = create_grid_from_batch(batch)
        return init_image, input_mask  # both (1, *, IMAGE_SIZE, IMAGE_SIZE)

    @classmethod
    def crop_prediction(
        cls,
        inpainted: torch.Tensor,
        input_mask: torch.Tensor,
        init_image: torch.Tensor,
    ) -> torch.Tensor:
        """Blend + crop the bottom-right prediction tile.

        ``inpainted`` is the raw pipeline output ``(1, C, H, W)`` in [0,1].
        Returns a CHW tensor in [0, 1].
        """
        blended = inpainted * input_mask.unsqueeze(1) + init_image * (
            1 - input_mask.unsqueeze(1)
        )
        blended = blended[0]  # (C, H, W)

        # Bottom-right quadrant: rows [H//2 :], cols [W//2 :]
        H, W = blended.shape[-2], blended.shape[-1]
        crop = blended[:, H // 2 :, W // 2 :]
        return crop.clamp(0, 1)

    @classmethod
    def compose_full_grid(
        cls,
        init_image: torch.Tensor,
        pred_crop: torch.Tensor,
    ) -> torch.Tensor:
        """Return the 2×2 grid with the model prediction in the bottom-right.

        ``init_image`` is the input grid ``(1, C, H, W)`` whose bottom-right
        quadrant is the zero-pad placeholder.  ``pred_crop`` is the predicted
        tile ``(C, h, w)`` (as produced by :meth:`crop_prediction`).  The crop
        is pasted into the bottom-right corner so the saved ``grid_out`` shows
        the support pair, the query, and the model's actual prediction —
        exactly what ``eval_fn`` consumed.

        Returns a CHW tensor in ``[0, 1]``.
        """
        grid = init_image[0].clone().clamp(0, 1)  # (C, H, W)
        H, W = grid.shape[-2], grid.shape[-1]
        qh, qw = pred_crop.shape[-2], pred_crop.shape[-1]
        grid[:, H - qh :, W - qw :] = pred_crop.to(grid.dtype).clamp(0, 1)
        return grid


# ---------------------------------------------------------------------------
# Main wrapper
# ---------------------------------------------------------------------------


class IMProvWrapper:
    """IMProv VICL inference wrapper.

    Parameters
    ----------
    pipeline:
        A loaded ``IMProvPipeline`` (already on ``device``).
    device:
        ``"cuda"`` or ``"cpu"``.
    image_size:
        Side length of the full grid (default 224, matching the
        pre-training resolution).
    """

    def __init__(
        self,
        pipeline: IMProvPipeline,
        device: str = "cuda",
        image_size: int = IMAGE_SIZE,
    ):
        self.pipeline = pipeline
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.image_size = int(image_size)
        self.pipeline = self.pipeline.to(self.device)

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _run_pipeline(
        self,
        init_image: torch.Tensor,
        input_mask: torch.Tensor,
        prompt: str,
        guidance_scale: float,
        num_inference_steps: int,
        choice_temperature: float,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Run ``IMProvPipeline`` and return the raw output tensor (1,C,H,W)."""
        init_image = init_image.to(self.device)
        input_mask = input_mask.to(self.device)
        batch_size = init_image.shape[0]

        gen_kwargs: Dict[str, Any] = {}
        if seed is not None:
            gen_kwargs["generator"] = torch.Generator(device=self.device).manual_seed(seed)

        with ExitStack() as stack:
            stack.enter_context(torch.no_grad())
            raw = self.pipeline(
                [prompt] * batch_size,
                image=init_image,
                mask_image=input_mask,
                height=init_image.shape[-2],
                width=init_image.shape[-1],
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                choice_temperature=choice_temperature,
                output_type="torch",
                **gen_kwargs,
            ).images

        return raw  # (1, C, H, W)

    # ------------------------------------------------------------------
    # Public batched entry-point
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds: Any,
        output_dir: str = "./output/preds",
        device: str = "cuda",
        batch_size: int = 4,
        max_batches: Optional[int] = None,
        num_workers: int = 4,
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,
        prompt: Optional[str] = None,
        guidance_scale: float = 1.0,
        num_inference_steps: int = 1,
        choice_temperature: float = 0.0,
        seed: int = 42,
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
        try_true_batch: bool = False,
        **kwargs: Any,
    ) -> None:
        """Batched IMProv inference + per-sample evaluation.

        Text conditioning
        -----------------
        Resolution order per sample (first non-empty wins):

        1. ``prompt`` argument — an explicit override applied to every sample.
        2. ``ds.prompts[query_index]`` — per-sample prompts precomputed by
           ``prompt_generation/generate_improv_prompts.py`` (default, or
           another family via ``prompt_column_prefix``) and attached by
           ``pipeline_2``.
           The easy-split column is used when the run uses the arbitrary/easy
           context split, the random column otherwise; ``pipeline_2`` picks the
           column, the wrapper just consumes the list.
        3. ``sample["prompt"]`` — whatever the dataset attached (``""`` if absent).

        Per-sample flow
        ---------------
        1. Build a 1-shot ``(1, C, IMAGE_SIZE, IMAGE_SIZE)`` 2×2 grid + mask
           via ``IMProvGridBuilder``.
        2. Run ``IMProvPipeline`` forward (one sample at a time; IMProv
           does not natively support true batching).
        3. Blend & crop the bottom-right prediction tile.
        4. Pass the crop to ``eval_fn`` and optionally save qualitatives.
        """
        assert not use_multi_context and num_support == 1, (
            f"[IMProv] num_support={num_support}, use_multi_context={use_multi_context} "
            f"is unsupported: IMProv is 1-shot only (2x2 grid)."
        )

        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = device
        self.pipeline = self.pipeline.to(device)

        if device == "cuda":
            torch.cuda.empty_cache()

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

        # Per-sample prompts from image_meta_data.csv (attached by pipeline_2,
        # indexed positionally by query_index). Absent -> per-sample fallback.
        prompts: Optional[List[Any]] = getattr(ds, "prompts", None)

        rng = random.Random(qualitative_seed or 0)
        qual_saved = 0
        global_idx = 0
        batches_done = 0

        print(
            f"[IMProv] Running task={task!r}, batch_size={batch_size}, "
            f"max_batches={max_batches or 'ALL'}, num_support={num_support}, "
            f"use_multi_context={use_multi_context}, device={device}"
        )

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                print("[IMProv] Reached max_batches limit.")
                break

            B = len(batch_samples)
            if B == 0:
                continue

            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx))

                # Text conditioning: an explicit ``prompt`` argument (chosen by
                # the user) overrides everything; otherwise use the precomputed
                # per-sample prompt from image_meta_data.csv, falling back to
                # whatever the dataset attached to the sample.
                if prompt is not None:
                    eff_prompt = prompt
                elif prompts is not None and idx < len(prompts) and prompts[idx]:
                    # The trailing truthiness check lets empty/None cells fall back.
                    eff_prompt = str(prompts[idx])
                else:
                    eff_prompt = str(sample.get("prompt", ""))

                # Grid construction and mask preparation
                init_image, input_mask = IMProvGridBuilder.build(
                    sample, context_idx=context_idx
                )

                print(eff_prompt)

                # IMProv pipeline inference
                raw = self._run_pipeline(
                    init_image,
                    input_mask,
                    prompt=eff_prompt,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    choice_temperature=choice_temperature,
                    seed=seed,
                )

                # Post-inference: crop prediction
                final_crop = IMProvGridBuilder.crop_prediction(
                    raw.cpu(), input_mask.cpu(), init_image.cpu()
                )

                want_qual = (qual_saved < qualitative_max) and (
                    rng.random() < qualitative_prob
                )

                sample["_vicl_use_multi_context"] = False
                sample["_vicl_num_support"] = 1
                sample["_vicl_context_idx"] = int(context_idx)

                row, extra = eval_fn(sample, final_crop, return_debug=want_qual)
                idx_for_files = row.get("id", None)
                if idx_for_files is None:
                    idx_for_files = sample.get("query_index", sample.get("index", idx))
                idx_for_files = int(idx_for_files)

                if logger is not None:
                    logger.log(row)

                if want_qual:
                    # Save the full grid (last context pass) with the model's
                    # averaged prediction pasted into the bottom-right quadrant,
                    # so grid_out shows what was actually predicted/evaluated.
                    grid_chw = IMProvGridBuilder.compose_full_grid(
                        init_image.cpu(), final_crop
                    )
                    _save_any_rgb(out_dir / f"grid_out_{idx_for_files:06d}.png", grid_chw)
                    _save_any_rgb(out_dir / f"pred_{idx_for_files:06d}.png", final_crop)

                    tgt_vis = extra.get("tgt_vis", None)
                    if tgt_vis is not None:
                        _save_any_rgb(out_dir / f"tgt_{idx_for_files:06d}.png", tgt_vis)

                    dbg = extra.get("debug_imgs", None)
                    if isinstance(dbg, dict):
                        for name, img in dbg.items():
                            _save_any_rgb(out_dir / f"{name}_{idx_for_files:06d}.png", img)

                    qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"[IMProv] DONE with {task!r}. Saved to: {out_dir.resolve()}")