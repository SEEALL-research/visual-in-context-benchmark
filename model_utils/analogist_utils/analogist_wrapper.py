"""analogist_wrapper.py — Analogist inference wrapper for pipeline_2.

Mirrors the structure and conventions of ``MaeVqganWrapper`` exactly:

  - ``build_grid_from_sample(sample, context_idx, num_support)``
    constructs the 1-shot 2×2 grid that Analogist's inpainting model
    expects, from the shared sample-dict format
    ``{query, target, contexts, task, query_index}``.

  - ``_stack_grids`` batches the above.

  - ``run_vicl_batched`` drives a DataLoader, calls the injected
    diffusion forward, and logs the ``eval_fn`` result row —
    matching ``MaeVqganWrapper``.

Grid layout (1-shot only, 2×2)
------------------------------
    ┌───────┬───────┐
    │  A    │  A'   │   (support image | support target)
    ├───────┼───────┤
    │  B    │  B'   │   (query image  | ← prediction here)
    └───────┴───────┘
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Resolve paths so local Analogist modules are importable regardless of cwd.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
_ANALOGIST_ROOT = (_HERE.parent / "Analogist-master").resolve()
if _ANALOGIST_ROOT.exists() and str(_ANALOGIST_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALOGIST_ROOT))

from analogist import Analogist                          # noqa: E402
from utils import prepare_output_dir                     # noqa: E402
from evaluation.metrics import get_eval_fn               # noqa: E402  (shared with MaeVqganWrapper)


# ---------------------------------------------------------------------------
# Shared collate (identical to MaeVqganWrapper)
# ---------------------------------------------------------------------------

def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


# ---------------------------------------------------------------------------
# Image helpers (mirror _to_chw01 / _resize_img_bilinear from MaeVqganWrapper)
# ---------------------------------------------------------------------------

def _to_chw01(x) -> torch.Tensor:
    """Convert PIL / np.ndarray / torch.Tensor to CHW float32 in [0, 1]."""
    if isinstance(x, Image.Image):
        arr = np.array(x.convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if isinstance(x, np.ndarray):
        a = x.astype(np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        if a.max() > 1.05:
            a = a / 255.0
        if a.shape[-1] in (1, 3):
            a = a if a.shape[-1] == 3 else np.repeat(a, 3, axis=-1)
            return torch.from_numpy(a).permute(2, 0, 1).clamp(0, 1)
        if a.shape[0] in (1, 3):
            t = torch.from_numpy(a)
            return (t.repeat(3, 1, 1) if t.shape[0] == 1 else t).clamp(0, 1)
    if torch.is_tensor(x):
        t = x.detach().cpu().float()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.max() > 1.05:
            t = t / 255.0
        if t.ndim == 3 and t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t.clamp(0, 1)
    raise ValueError(f"_to_chw01: unsupported type {type(x)}")


def _resize_bilinear(chw: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(
        chw.unsqueeze(0), size=(side, side), mode="bilinear", align_corners=False
    ).squeeze(0)


def _save_chw01_png(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = x.detach().float().cpu().clamp(0, 1)
    arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(str(path))


def _to_numpy_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    t = x.detach().cpu().float().clamp(0, 1)
    if t.ndim == 3:
        t = t.permute(1, 2, 0)
    return (t.numpy() * 255.0).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Grid constants — 2×2 layout padding (matches visual_prompting.py)
# ---------------------------------------------------------------------------
_PADDING_2X2 = 2          # pixels of white border between tiles
_TILE_2X2 = 224 // 2 - _PADDING_2X2   # 110 px per tile at 224 resolution


# ---------------------------------------------------------------------------
# Main wrapper class
# ---------------------------------------------------------------------------

class AnalogistWrapper:
    """Analogist VICL wrapper (1-shot 2×2 grid only).

    Backend hooks
    -------------
    ``fn_gen_mask`` and ``fn_gen_image`` are injected so the caller can
    swap in test-doubles or alternate schedulers without subclassing —
    the same pattern used by ``MaeVqganWrapper``.

    ``fn_gen_mask()``  → ``(ids_shuffle, len_keep)``
    ``fn_gen_image(grid_norm, model, ids_shuffle, len_keep, device=…)``
        → inpainted PIL images

    Context handling
    ----------------
    1-shot only (``num_support == 1``): standard 2×2 grid using a single
    context pair (Analogist's mask PNG and ``assets/index_sa.pkl`` are
    fixed to the 2×2 layout).
    """

    max_contexts: int = 1

    def __init__(
        self,
        model: Analogist,
        fn_gen_mask,
        fn_gen_image,
        device: str = "cuda",
        image_size: int = 224,
        analogist_root: Optional[Path] = None,
    ):
        self.model = model
        self.VP_GEN_MASK = fn_gen_mask
        self.VP_GEN_IMAGE = fn_gen_image
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.image_size = int(image_size)
        # Analogist opens "assets/index_sa.pkl" and other relative paths at
        # inference time (inside regester_attention_editor). Store the repo
        # root so _diffusion_forward can chdir there for each inpaint call.
        self._analogist_root: Optional[Path] = Path(analogist_root) if analogist_root else None

    # ------------------------------------------------------------------
    # Grid construction  (static — no model state needed)
    # ------------------------------------------------------------------

    @staticmethod
    def create_grid_from_images(
        s_img: torch.Tensor,
        s_tgt: torch.Tensor,
        q_img: torch.Tensor,
        q_tgt: torch.Tensor,
        padding: int = _PADDING_2X2,
    ) -> torch.Tensor:
        """Assemble a 2×2 canvas from four same-sized CHW tiles.

        Layout::

            ┌─────────┬─────────┐
            │  s_img  │  s_tgt  │
            ├─────────┼─────────┤
            │  q_img  │  q_tgt  │
            └─────────┴─────────┘
        """
        C, H, W = s_img.shape
        # Build at native grid_size*2 using exact make_grid paste offsets.
        # grid_size = H + int(padding*1.5) = 256 at process_size=253, p=2.
        p = padding
        grid_size = H + int(p * 1.5)        # 256
        canvas_size = grid_size * 2          # 512 — no upsampling needed
        canvas = torch.ones((C, canvas_size, canvas_size), dtype=torch.float32)
        canvas[:, p:p+H,              p:p+W]              = s_img
        canvas[:, p:p+H,              grid_size+p-1:grid_size+p-1+W] = s_tgt
        canvas[:, grid_size+p-1:grid_size+p-1+H, p:p+W]              = q_img
        canvas[:, grid_size+p-1:grid_size+p-1+H, grid_size+p-1:grid_size+p-1+W] = q_tgt
        return canvas

    @staticmethod
    def build_grid_from_sample(
        sample: Dict[str, Any],
        context_idx: int = 0,
        num_support: int = 1,
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Build the 1-shot 2×2 input grid for one sample.

        Parameters
        ----------
        sample:
            Dict with keys ``query``, ``target`` (optional), ``contexts``
            (list of ``{image, target}`` dicts), ``task``, ``query_index``.
        context_idx:
            Which context to use in single-support (2×2) mode.
        num_support:
            Must be 1 (Analogist is 1-shot only).

        Returns
        -------
        grid_chw01 : torch.Tensor  (3, H, W) in [0, 1]
        used_ctx_ids : list of context identifiers used
        """
        assert num_support == 1, (
            f"[Analogist] num_support={num_support} is unsupported: "
            f"Analogist is 1-shot only (2x2 grid)."
        )

        ctxs = sample.get("contexts", []) or []

        def ctx_id(c: Dict[str, Any]):
            return c.get("query_index") or c.get("index") or c.get("id")

        # ---- Single-context 2×2 layout ----
        # Match make_grid exactly: process_size = int(grid_size - p * 1.5)
        # where grid_size = image_size // 2, p = _PADDING_2X2
        grid_size = 256   # 512 // 2; canvas built natively at grid_size*2=512
        process_size = int(grid_size - _PADDING_2X2 * 1.5)  # 253

        q_img = _resize_bilinear(_to_chw01(sample["query"]), process_size)

        used: List[Any] = []
        if ctxs and context_idx < len(ctxs):
            ctx = ctxs[context_idx]
            used = [ctx_id(ctx)]
            s_img = _resize_bilinear(_to_chw01(ctx["image"]), process_size)
            c_tgt = ctx.get("target", None)
            s_tgt = (
                _resize_bilinear(_to_chw01(c_tgt), process_size)
                if c_tgt is not None
                else torch.zeros_like(s_img)
            )
        else:
            s_img = q_img.clone()
            s_tgt = torch.zeros_like(q_img)

        q_tgt = torch.zeros_like(q_img)   # placeholder — diffusion fills this
        grid = AnalogistWrapper.create_grid_from_images(
            s_img, s_tgt, q_img, q_tgt, padding=_PADDING_2X2
        )
        return grid, used

    @staticmethod
    def _stack_grids(
        samples: List[Dict[str, Any]],
        context_idx: int,
        num_support: int,
    ) -> Tuple[torch.Tensor, List[List[Any]]]:
        """Build and stack grids for a list of samples into (B, C, H, W)."""
        grids: List[torch.Tensor] = []
        used_ids: List[List[Any]] = []
        for smp in samples:
            g, used = AnalogistWrapper.build_grid_from_sample(
                smp, context_idx=context_idx, num_support=num_support
            )
            grids.append(g if torch.is_tensor(g) else torch.from_numpy(g))
            used_ids.append(used)
        return torch.stack(grids, dim=0), used_ids

    # ------------------------------------------------------------------
    # Prediction-tile crop  (mirrors _crop_pred_tile in MaeVqganWrapper)
    # ------------------------------------------------------------------

    @staticmethod
    def _crop_pred_tile(
        g_chw: torch.Tensor,
        num_rows: int = 2,
        num_cols: int = 2,
    ) -> torch.Tensor:
        """Crop the bottom-right prediction tile from the output grid."""
        H, W = g_chw.shape[-2], g_chw.shape[-1]
        tile_h = H // num_rows
        tile_w = W // num_cols
        crop = g_chw[
            :,
            (num_rows - 1) * tile_h : num_rows * tile_h,
            (num_cols - 1) * tile_w : num_cols * tile_w,
        ]
        side = min(crop.shape[-2], crop.shape[-1])
        h0 = (crop.shape[-2] - side) // 2
        w0 = (crop.shape[-1] - side) // 2
        return crop[:, h0 : h0 + side, w0 : w0 + side]

    # ------------------------------------------------------------------
    # Core inference helpers
    # ------------------------------------------------------------------

    def _prepare_latents(
        self,
        batch_size: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Sample shared initial noise, matching Analogist's own convention."""
        shape = (batch_size, 4, height // 8, width // 8)
        return randn_tensor(
            shape,
            generator=self.model.generator,
            dtype=torch.float16,
            device=torch.device(self.device),
        )

    def _diffusion_forward(
        self,
        grid_pil: Image.Image,
        prompt: str,
        height: int,
        width: int,
        latents: torch.Tensor,
    ) -> List[Image.Image]:
        """Run Analogist.inpaint for a single grid image + prompt.

        Analogist.regester_attention_editor opens ``assets/index_sa.pkl``
        as a relative path, so we chdir to the repo root for the duration
        of the call and restore the original working directory afterwards.
        """
        import os
        if self._analogist_root is not None:
            _orig = os.getcwd()
            try:
                os.chdir(self._analogist_root)
                return self.model.inpaint(prompt, grid_pil, latents, height, width)
            finally:
                os.chdir(_orig)
        return self.model.inpaint(prompt, grid_pil, latents, height, width)

    # ------------------------------------------------------------------
    # Batched VICL runner  (mirrors MaeVqganWrapper.run_vicl_batched)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/preds",
        device: str = "cuda",
        batch_size: int = 4,
        max_batches: Optional[int] = None,
        try_true_batch: bool = False,
        num_workers: int = 4,
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
    ):
        """Batched Analogist inference + per-sample evaluation.

        Per-batch flow
        --------------
        1. Build 1-shot 2×2 CHW grids in [0, 1] via ``_stack_grids``,
           resize to ``(image_size, image_size)``.
        2. Convert each grid to PIL and call ``_diffusion_forward``
           (the Stable Diffusion inpainting forward).
        3. Crop the bottom-right prediction tile via ``_crop_pred_tile``.
        4. ``eval_fn(sample, crop, return_debug=…)`` → ``(row, extra)``;
           call ``logger.log(row)`` if a logger is provided.
        5. Save qualitative outputs (grid, pred, tgt, debug_imgs) when sampled.

        Parameters match ``MaeVqganWrapper.run_vicl_batched`` exactly so the
        two wrappers can be swapped behind a common runner.
        """
        assert not use_multi_context and num_support == 1, (
            f"[Analogist] num_support={num_support}, use_multi_context={use_multi_context} "
            f"is unsupported: Analogist is 1-shot only (2x2 grid)."
        )

        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = device

        num_rows_crop = 2
        num_cols_crop = 2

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

        rng = random.Random(qualitative_seed or 0)
        qual_saved = 0
        global_idx = 0
        batches_done = 0

        # Retrieve prompt list from dataset if available (analogist is text-conditioned)
        prompts: Optional[List[str]] = getattr(ds, "prompts", None)
        # textual_prompt = "Red markers near bird location"
        textual_prompt = "Red circular markers on anatomic points of the bird"
        a_prompt = "best quality, extremely detailed"

        height = width = self.image_size

        print(
            f"[AnalogistWrapper] batch_size={batch_size}, "
            f"max_batches={max_batches or 'ALL'}, device={device}, "
            f"num_support=1 …"
        )


        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                print("[AnalogistWrapper] Reached max_batches limit.")
                break

            B = len(batch_samples)
            if B == 0:
                continue

            # ---- 1. Build + resize grids ----
            grids, _used_ids = AnalogistWrapper._stack_grids(
                batch_samples,
                context_idx=context_idx,
                num_support=1,
            )
            grids = F.interpolate(
                grids, size=(height, width), mode="bilinear", align_corners=False
            )  # (B, 3, H, W) in [0, 1]

            # ---- 2. Per-sample preprocessing ----
            pre_inputs: List[Dict[str, Any]] = []
            for i in range(B):
                sample_i = batch_samples[i]
                idx_in_ds = int(sample_i.get("query_index", global_idx + i))

                # Tensor → PIL conversion
                grid_np = (grids[i].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                grid_pil = Image.fromarray(grid_np)

                # Prompt resolution: uses precomputed Qwen3-VL-8B prompts (prompt_generation/generate_analogist_prompts.py).
                if prompts is not None and idx_in_ds < len(prompts) and prompts[idx_in_ds]:
                    sample_prompt = prompts[idx_in_ds]
                else:
                    sample_prompt = sample_i.get("prompt") or textual_prompt
                if a_prompt and not sample_prompt.endswith(a_prompt):
                    sample_prompt = f"{sample_prompt}, {a_prompt}"

                # B-tile paste: seed the B' quadrant with B content before inpaint
                # (grid construction — preprocessing)
                B_tile = grid_pil.crop((0, height // 2, width // 2, height))
                grid_pasted = grid_pil.copy()
                grid_pasted.paste(B_tile, (width // 2, height // 2))

                # Initial diffusion noise (input to denoising — not the forward pass)
                latents = self._prepare_latents(
                    self.model.num_images_per_prompt, height, width
                )

                pre_inputs.append({
                    "idx_in_ds": idx_in_ds,
                    "grid_pasted": grid_pasted,
                    "prompt": sample_prompt,
                    "latents": latents,
                })

            # ---- 3. Diffusion/inpainting forward pass ----
            out_images_list: List[List[Image.Image]] = []
            for inp in pre_inputs:
                out_images_list.append(
                    self._diffusion_forward(
                        inp["grid_pasted"], inp["prompt"], height, width, inp["latents"]
                    )
                )

            # ---- 4. Post-inference: save generated tiles and build pred_tiles ----
            pred_tiles: List[torch.Tensor] = []
            for i in range(B):
                inp = pre_inputs[i]
                out_images = out_images_list[i]

                # (per-sample gen_*.png dump removed — the full-split prediction
                # images are redundant with the metrics + gated qualitative pred_*.png)

                # Keep the FULL inpainted grid (A|A', B|B'). The B' prediction tile
                # is cropped from it below via _crop_pred_tile.
                best_grid = out_images[0] if out_images else inp["grid_pasted"]
                pred_tiles.append(_to_chw01(best_grid))

            # ---- 3. Crop pred tile + eval ----
            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx))

                # The pred is already the inpainted full grid from Analogist.
                # Crop the bottom-right quadrant (the B' prediction).
                g_chw = pred_tiles[i]
                if g_chw.shape[-2] == height and g_chw.shape[-1] == width:
                    # Full grid returned — crop the prediction tile.
                    crop = AnalogistWrapper._crop_pred_tile(g_chw, num_rows_crop, num_cols_crop)
                else:
                    # Already a cropped prediction.
                    crop = g_chw

                # Annotate sample with VICL metadata (matches MaeVqganWrapper)
                sample["_vicl_use_multi_context"] = False
                sample["_vicl_num_support"] = 1
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                row, extra = eval_fn(sample, crop, return_debug=want_qual)

                if logger is not None:
                    logger.log(row)

                # ---- Qualitative saves ----
                if want_qual:
                    idx_for_files = int(row.get("id", idx))
                    _save_chw01_png(g_chw, out_dir / f"grid_out_{idx_for_files:06d}.png")
                    _save_chw01_png(crop,  out_dir / f"pred_{idx_for_files:06d}.png")

                    tgt_vis = extra.get("tgt_vis", None)
                    if tgt_vis is not None:
                        _save_chw01_png(
                            _to_chw01(tgt_vis),
                            out_dir / f"tgt_{idx_for_files:06d}.png",
                        )

                    dbg = extra.get("debug_imgs", None)
                    if isinstance(dbg, dict):
                        for name, img in dbg.items():
                            _save_chw01_png(
                                _to_chw01(img),
                                out_dir / f"{name}_{idx_for_files:06d}.png",
                            )

                    qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"[AnalogistWrapper] DONE with {task}. Saved to: {out_dir.resolve()}")