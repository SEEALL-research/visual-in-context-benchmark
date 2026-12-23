"""MAE-VQGAN inference wrapper for ``pipeline_2``.

Uses a 1-shot 2x2 grid layout: ``[s_img | s_tgt; q_img | placeholder]``,
with the prediction taken from the bottom-right tile.

The grid is ImageNet-normalized for the MAE forward, then de-normalized
to ``[0, 1]`` before the predicted tile is cropped and handed to ``eval_fn``.
"""
import sys
from pathlib import Path
from evaluation.metrics import get_eval_fn
from torchvision.utils import save_image
ROOT = Path.cwd()

VP_ROOT = (ROOT / "models" / "mae_vqgan" / "visual_prompting").resolve()
assert VP_ROOT.exists(), f"visual_prompting folder not found: {VP_ROOT}"

sys.path.insert(0, str(VP_ROOT))

from evaluate.mae_utils import (
    generate_mask_for_evaluation,
    generate_image,
    generate_image_for_batch,
    generate_raw_prediction,
    imagenet_mean,
    imagenet_std,
)
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from matplotlib import colormaps as cm


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PADDING_2X2 = 1


def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


def get_turbo_lut(n: int = 256) -> torch.Tensor:
    """256x3 RGB LUT in [0,1] sampled from the matplotlib turbo colormap."""
    turbo = cm.get_cmap("turbo")
    xs = np.linspace(0.0, 1.0, n)
    colors = turbo(xs)[:, :3]
    return torch.from_numpy(colors).float()


TURBO_LUT = get_turbo_lut(256)


def _to_numpy_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    """Convert ``(H,W)`` depth-like or ``(C,H,W)`` floats to HWC uint8 RGB.

    Handles raw ``[0,1]``, ``[0,255]`` and ImageNet-normalized inputs.
    Single-channel ``(H,W)`` is colorized via the turbo LUT.
    """
    t = x.detach().cpu()

    if t.ndim == 2:
        g = t.float()
        mn, mx = float(g.min()), float(g.max())
        if mx > mn:
            g = (g - mn) / (mx - mn + 1e-12)
        else:
            g = g * 0.0

        idx = (g * (TURBO_LUT.shape[0] - 1)).round().long()
        rgb = TURBO_LUT[idx]
        return (rgb.numpy() * 255.0).round().astype(np.uint8)

    if t.ndim != 3:
        raise ValueError(f"_to_numpy_uint8_rgb expects (H,W) or (C,H,W), got {tuple(t.shape)}")

    if t.shape[0] == 1:
        g = t[0].float()
        g = (g - g.min()) / (g.max() - g.min() + 1e-12)
        return (g.unsqueeze(2).repeat(1, 1, 3).numpy() * 255.0).astype(np.uint8)

    if t.shape[0] != 3:
        t = t[:3]

    mn, mx = float(t.min()), float(t.max())

    if 0.0 <= mn <= 1.05 and 0.0 <= mx <= 1.05:
        return (t.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)

    if 0.0 <= mn and mx <= 260.0:
        return t.permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)

    # Fallback: treat as ImageNet-normalized and de-normalize.
    mean = torch.as_tensor(IMAGENET_MEAN)[None, None, :]
    std = torch.as_tensor(IMAGENET_STD)[None, None, :]
    x_hwc = t.permute(1, 2, 0)
    x_hwc = (x_hwc * std + mean).clamp(0, 1)
    return (x_hwc.numpy() * 255.0).astype(np.uint8)


def _save_any_rgb(path: Path, x: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_numpy_uint8_rgb(x)).save(path)


def _resize_img_bilinear(chw: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(chw.unsqueeze(0), size=(side, side), mode="bilinear", align_corners=False).squeeze(0)


def _resize_edge_maxpool(chw: torch.Tensor, side: int, threshold: float | None = None) -> torch.Tensor:
    """Downsample an edge map with adaptive max-pool so thin edges survive.

    Bilinear resize blurs single-pixel edges into background. Max-pool keeps
    the strongest edge response in each output bin. Output is repeated to
    3 channels because the MAE input expects RGB.
    """
    x = chw.clamp(0, 1)
    if x.shape[0] == 3:
        x = x.max(dim=0, keepdim=True).values
    else:
        x = x[:1]

    x = F.adaptive_max_pool2d(x.unsqueeze(0), output_size=(side, side)).squeeze(0)

    if threshold is not None:
        x = (x >= float(threshold)).float()

    return x.repeat(3, 1, 1)


def _to_chw01(x) -> torch.Tensor:
    """Best-effort convert PIL/np/torch input to CHW float in [0,1]."""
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
                a = np.clip(a, 0, 1) * 255.0
            a = a.astype(np.uint8)
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            return torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
        if a.ndim == 3 and a.shape[0] in (1, 3):
            t = torch.from_numpy(a)
            t = t.float()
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


def _get_grid_chw(g_full: torch.Tensor) -> torch.Tensor:
    """Normalize the model output grid to CHW float [0,1] (handles HWC and [0,255])."""
    if g_full.ndim == 3 and g_full.shape[0] not in (1, 3) and g_full.shape[-1] in (1, 3):
        g_chw = g_full.permute(2, 0, 1).contiguous()
    elif g_full.ndim == 3 and g_full.shape[0] in (1, 3):
        g_chw = g_full
    else:
        raise ValueError(f"Unexpected output shape for grid: {tuple(g_full.shape)}")

    if g_chw.min() >= 0 and g_chw.max() > 1.05 and g_chw.max() <= 260:
        g_chw = (g_chw / 255.0).clamp(0, 1)

    return g_chw


def _crop_tile(g_chw: torch.Tensor, row_idx: int, col_idx: int, num_rows: int, num_cols: int) -> torch.Tensor:
    H, W = g_chw.shape[-2], g_chw.shape[-1]
    tile_h = H // num_rows
    tile_w = W // num_cols
    y0, y1 = row_idx * tile_h, (row_idx + 1) * tile_h
    x0, x1 = col_idx * tile_w, (col_idx + 1) * tile_w
    return g_chw[:, y0:y1, x0:x1]


def _crop_pred_tile(
    g_chw: torch.Tensor,
    num_rows: int = 2,
    num_cols: int = 2,
    row_idx: Optional[int] = None,
    col_idx: Optional[int] = None,
) -> Tuple[torch.Tensor, int]:
    """Return the prediction tile (default bottom-right) cropped to a square."""
    if row_idx is None:
        row_idx = num_rows - 1
    if col_idx is None:
        col_idx = num_cols - 1

    tile = _crop_tile(g_chw, row_idx, col_idx, num_rows, num_cols)

    _, h, w = tile.shape
    square_side = min(h, w)

    y0 = max(0, (h - square_side) // 2)
    x0 = max(0, (w - square_side) // 2)
    crop = tile[:, y0 : y0 + square_side, x0 : x0 + square_side]
    return crop, square_side


def _save_out_grid(g_chw: torch.Tensor, idx: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_any_rgb(out_dir / f"grid_out_{idx:06d}.png", g_chw)


class MaeVqganWrapper:
    """MAE-VQGAN VICL wrapper.

    Backend hooks
    -------------
    - ``fn_gen_mask()`` -> ``(ids_shuffle, len_keep)``: which MAE patches
      stay visible (2x2 mask hiding the bottom-right query target tile).
    - ``fn_gen_image(grid_norm, model, ids_shuffle, len_keep, device=...)``
      -> ``(orig, im_paste, mask)``: runs the MAE forward and pastes the
      generated patches back into the visible image.

    The wrapper is task-agnostic: ``eval_fn`` (selected from
    ``ds.task``) consumes the cropped prediction tile. The only
    task-specific branch is ``edge-detection``, which uses max-pool when
    downscaling support targets so thin edges survive the resize.

    Context handling
    ----------------
    1-shot only: builds a 2x2 grid using ``contexts[context_idx]``.
    """

    def __init__(
        self,
        model: nn.Module,
        fn_gen_mask,
        fn_gen_image,
        device: str = "cuda",
        image_size: int = 224,
    ):
        self.model = model.eval()
        self.VP_GEN_MASK = fn_gen_mask
        self.VP_GEN_IMAGE = fn_gen_image
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.image_size = int(image_size)

    @staticmethod
    def create_grid_from_images(
        s_img: torch.Tensor,
        s_tgt: torch.Tensor,
        q_img: torch.Tensor,
        q_tgt: torch.Tensor,
        padding: int = 1,
    ) -> torch.Tensor:
        """Place 4 same-sized tiles into a 2x2 canvas with ``padding`` between them."""
        C, H, W = s_img.shape
        canvas = torch.zeros((C, 2 * H + 2 * padding, 2 * W + 2 * padding), dtype=torch.float32)
        canvas[:, :H, :W] = s_img
        canvas[:, :H, -W:] = s_tgt
        canvas[:, -H:, :W] = q_img
        canvas[:, -H:, -W:] = q_tgt
        return canvas

    @staticmethod
    def build_grid_from_sample(
        sample: Dict[str, Any],
        context_idx: int = 0,
        num_support: int = 1,
    ) -> tuple[torch.Tensor, list[Any]]:
        """Build the 1-shot 2x2 input grid for one sample.

        Returns ``(grid_chw01, used_ctx_ids)``.
        """
        assert num_support == 1, (
            f"[MAEVQGAN] num_support={num_support} is unsupported: "
            f"MAE-VQGAN is 1-shot only (2x2 grid)."
        )

        ctxs = sample.get("contexts", [])
        if not isinstance(ctxs, (list, tuple)):
            ctxs = []

        task = str(sample.get("task", "")).lower()

        def ctx_id(ctx: Dict[str, Any]):
            return ctx.get("query_index") or ctx.get("index") or ctx.get("id")

        # Single-context 2x2 layout.
        query_chw = _to_chw01(sample["query"])

        used: list[Any] = []
        if len(ctxs) > context_idx:
            ctx = ctxs[context_idx]
            used = [ctx_id(ctx)]
            s_img_chw = _to_chw01(ctx.get("image", query_chw))
            ctx_tgt = ctx.get("target", None)
        else:
            s_img_chw = query_chw
            ctx_tgt = None

        t_img_chw = _to_chw01(ctx_tgt) if ctx_tgt is not None else torch.zeros_like(s_img_chw)

        side = 224 // 2 - PADDING_2X2

        s_img = _resize_img_bilinear(s_img_chw, side)

        if task == "edge-detection":
            t_img = _resize_edge_maxpool(t_img_chw, side, threshold=None)
        else:
            t_img = _resize_img_bilinear(t_img_chw, side)

        q_img = _resize_img_bilinear(query_chw, side)

        # Query target placeholder.
        q_tgt = torch.zeros_like(q_img)

        grid = MaeVqganWrapper.create_grid_from_images(s_img, t_img, q_img, q_tgt, padding=PADDING_2X2)
        return grid, used

    @staticmethod
    def _stack_grids(
        samples: List[Dict[str, Any]],
        context_idx: int,
        num_support: int,
    ) -> tuple[torch.Tensor, list[list[Any]]]:
        grids: list[torch.Tensor] = []
        used_ids: list[list[Any]] = []

        for smp in samples:
            g, used = MaeVqganWrapper.build_grid_from_sample(
                smp,
                context_idx=context_idx,
                num_support=num_support,
            )
            if isinstance(g, np.ndarray):
                g = torch.from_numpy(g)
            grids.append(g)
            used_ids.append(used)

        return torch.stack(grids, dim=0), used_ids

    def _save_chw01_png(self, x: torch.Tensor, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        t = x.detach().float().cpu()
        if t.ndim != 3:
            raise ValueError(f"Expected CHW tensor, got {tuple(t.shape)}")
        t = t.clamp(0.0, 1.0)
        save_image(t, str(path))

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/preds",
        device: str = "cuda",
        batch_size: int = 4,
        max_batches: int | None = None,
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
        """Batched 1-shot MAE-VQGAN inference + per-sample evaluation.

        Per-batch flow:
          1. Build a 2x2 CHW grid in [0,1] for each sample, bilinear-resize
             to ``(B, 3, 224, 224)``, ImageNet-normalize.
          2. Run the MAE forward (per-sample loop unless
             ``try_true_batch=True``).
          3. De-normalize to [0, 1], crop the predicted bottom-right tile
             via ``_crop_pred_tile`` and pass it to ``eval_fn``.
        """
        assert not use_multi_context and num_support == 1, (
            f"[MAEVQGAN] num_support={num_support}, use_multi_context={use_multi_context} "
            f"is unsupported: MAE-VQGAN is 1-shot only (2x2 grid)."
        )
        self.VP_GEN_MASK = generate_mask_for_evaluation

        if try_true_batch:
            self.VP_GEN_IMAGE = generate_image_for_batch
        else:
            self.VP_GEN_IMAGE = generate_image

        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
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

        ids_shuffle_1, len_keep = self.VP_GEN_MASK()

        print(f"Running with batch_size={batch_size}, max_batches={max_batches or 'ALL'} on {device} …")

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                print("Reached max_batches limit.")
                break

            B = len(batch_samples)
            if B == 0:
                continue

            num_rows_crop, num_cols_crop = 2, 2

            grids, _used_ids = MaeVqganWrapper._stack_grids(
                batch_samples,
                context_idx=context_idx,
                num_support=1,
            )
            grids = F.interpolate(grids, size=(224, 224), mode="bilinear", align_corners=False)

            mean = torch.as_tensor(IMAGENET_MEAN, dtype=grids.dtype)[None, :, None, None]
            std = torch.as_tensor(IMAGENET_STD, dtype=grids.dtype)[None, :, None, None]
            grids_norm = ((grids - mean) / std).to(device, non_blocking=True)

            # Token (mask) construction + H2D transfer
            if try_true_batch:
                ids_shuffle = ids_shuffle_1.expand(B, -1).contiguous().to(device)
            else:
                ids_shuffle = ids_shuffle_1.to(device)

            num_patches = 14

            def _mae_forward_decode_gpu(g_norm):
                """MAE encoder+decoder forward and VQGAN decode; all on GPU."""
                mask_g, orig_g, x = generate_raw_prediction(
                    device, ids_shuffle, len_keep, self.model, g_norm
                )
                y = x.argmax(dim=-1)
                y_tok = self.model.vae.quantize.get_codebook_entry(
                    y.reshape(-1),
                    [y.shape[0], y.shape[-1] // num_patches, y.shape[-1] // num_patches, -1],
                )
                y_dec = self.model.vae.decode(y_tok)
                return y_dec, mask_g, orig_g

            if try_true_batch:
                gpu_results = [_mae_forward_decode_gpu(grids_norm)]
            else:
                gpu_results = [_mae_forward_decode_gpu(grids_norm[i : i + 1]) for i in range(B)]

            # --- CPU compositing ---
            # Mirrors ``decode_raw_predicion`` in mae_utils: de-normalize the
            # original grid, paste the VQGAN-decoded patches into the masked
            # region, and clip to uint8 range. The result matches the previous
            # ``generate_image`` output: a (B, 224, 224, 3) int HWC tensor.
            patch_size = self.model.patch_embed.patch_size[0]

            def _composite(y_dec, mask_g, orig_g):
                y_vis = F.interpolate(y_dec, size=(224, 224), mode="bilinear")
                y_vis = torch.einsum("nchw->nhwc", y_vis)
                y_vis = torch.clip(y_vis * 255, 0, 255).int().detach().cpu()

                m = mask_g.unsqueeze(-1).repeat(1, 1, patch_size ** 2 * 3)
                m = self.model.unpatchify(m)
                m = torch.einsum("nchw->nhwc", m).detach().cpu()

                o = torch.einsum("nchw->nhwc", orig_g)
                o = (o.cpu().detach() * imagenet_std + imagenet_mean)
                o = torch.clip(o * 255, 0, 255).int()

                return o * (1 - m) + y_vis * m

            out_batch = torch.cat([_composite(*r) for r in gpu_results], dim=0)

            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx))

                g_full = out_batch[i]
                g_chw = _get_grid_chw(g_full)
                crop, _ = _crop_pred_tile(g_chw, num_rows=num_rows_crop, num_cols=num_cols_crop)

                sample["_vicl_use_multi_context"] = False
                sample["_vicl_num_support"] = 1
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                row, extra = eval_fn(sample, crop, return_debug=want_qual)
                idx_for_files = row.get("id", None)
                if idx_for_files is None:
                    idx_for_files = sample.get("query_index", sample.get("index", idx))
                idx_for_files = int(idx_for_files)

                if logger is not None:
                    logger.log(row)

                if want_qual:
                    _save_out_grid(g_chw, idx, out_dir)
                    _save_any_rgb(out_dir / f"pred_{idx:06d}.png", _to_chw01(crop))

                    tgt_vis = extra.get("tgt_vis", None)
                    if tgt_vis is not None:
                        _save_any_rgb(out_dir / f"tgt_{idx:06d}.png", tgt_vis)

                    dbg = extra.get("debug_imgs", None)
                    if isinstance(dbg, dict):
                        for name, img in dbg.items():
                            _save_any_rgb(out_dir / f"{name}_{idx:06d}.png", img)

                    qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"DONE with {task}. Saved to: {out_dir.resolve()}")
