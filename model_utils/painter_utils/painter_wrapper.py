"""Painter inference wrapper for ``pipeline_2``.

Painter consumes a 2-panel ImageNet-normalized stack
``(3, 2*res, res)`` where the top half is the support pair and the
bottom half is the query (with a placeholder target). A precomputed
``bool_masked_pos`` keeps the top half visible and masks the bottom half;
the unpatchified output's bottom half is the predicted query target.

Painter is single-context only: ``num_support`` and ``use_multi_context``
are accepted for API parity but not used to expand the prompt.
"""
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from evaluation.metrics import get_eval_fn


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)


def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


def _to_chw01(x) -> torch.Tensor:
    """Best-effort convert PIL/np/torch to CHW float32 in [0,1]."""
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
                a = (np.clip(a, 0, 1) * 255.0).astype(np.uint8)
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
        t = x.detach()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        if t.ndim == 3 and t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t.clamp(0, 1)

    raise ValueError(f"Unsupported type for _to_chw01: {type(x)}")


def _resize_bilinear(chw: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(chw.unsqueeze(0), size=(side, side), mode="bilinear", align_corners=False).squeeze(0)


def _save_any_rgb(path: Path, chw01: torch.Tensor):
    """Save CHW float [0,1] tensor as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = chw01.detach().float().cpu().clamp(0, 1)
    hwc = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(hwc).save(path)


def _make_2x2_grid(
    tl: torch.Tensor, tr: torch.Tensor,
    bl: torch.Tensor, br: torch.Tensor,
    padding: int = 1,
) -> torch.Tensor:
    """Compose 4 same-sized square CHW tiles into a 2x2 canvas with padding."""
    assert tl.ndim == tr.ndim == bl.ndim == br.ndim == 3
    C, R, R2 = tl.shape
    assert R == R2, "tiles must be square"

    grid = torch.zeros((C, 2 * R + padding, 2 * R + padding), dtype=torch.float32)
    grid[:, 0:R, 0:R] = tl
    grid[:, 0:R, R + padding : R + padding + R] = tr
    grid[:, R + padding : R + padding + R, 0:R] = bl
    grid[:, R + padding : R + padding + R, R + padding : R + padding + R] = br
    return grid.clamp(0, 1)


class PainterWrapper:
    """Painter VICL wrapper.

    Builds a vertical stack of (support, query) image and target tensors,
    runs a single masked forward, and returns the bottom half of the
    unpatchified output as the prediction (resized back to the original
    query resolution).
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        res: int = 448,
    ):
        self.model = model.eval()
        self.res = int(res)
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model.to(self.device)

        # Cache the constant mask: hide the bottom half (the query target).
        n = self.model.patch_embed.num_patches
        bmp = torch.zeros(n, dtype=torch.float32)
        bmp[n // 2 :] = 1.0
        self.bool_masked_pos_1 = bmp.unsqueeze(0).to(self.device)

        self.mean = IMAGENET_MEAN.to(self.device).view(1, 3, 1, 1)
        self.std = IMAGENET_STD.to(self.device).view(1, 3, 1, 1)

    @staticmethod
    def _ctx_id(ctx: Dict[str, Any]):
        return ctx.get("query_index") or ctx.get("index") or ctx.get("id")

    def build_prompt_from_sample(
        self,
        sample: Dict[str, Any],
        context_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], List[Any]]:
        """Build the (img, tgt) pair for one query.

        Returns
        -------
        img_norm : (3, 2*res, res) ImageNet-normalized
        tgt_norm : (3, 2*res, res) ImageNet-normalized (bottom half is a placeholder)
        out_size : (W, H) original query image size — used to resize the
                   prediction back before evaluation.
        used_ctx_ids : list with one element (Painter is 1-shot).
        """
        ctxs = sample.get("contexts", [])
        if not isinstance(ctxs, (list, tuple)):
            ctxs = []

        q_img_raw = sample["query"]
        q_img_pil = q_img_raw if isinstance(q_img_raw, Image.Image) else None
        if q_img_pil is None and isinstance(q_img_raw, np.ndarray):
            q_img_pil = Image.fromarray(
                (np.clip(q_img_raw, 0, 1) * 255).astype(np.uint8)
            ).convert("RGB")
        out_size = q_img_pil.size if q_img_pil is not None else (self.res, self.res)

        used: List[Any] = []
        if len(ctxs) > context_idx:
            ctx = ctxs[context_idx]
            used = [self._ctx_id(ctx)]
            s_img_raw = ctx.get("image", q_img_raw)
            s_tgt_raw = ctx.get("target", None)
        else:
            s_img_raw = q_img_raw
            s_tgt_raw = None

        s_img = _to_chw01(s_img_raw)
        q_img = _to_chw01(q_img_raw)
        s_tgt = _to_chw01(s_tgt_raw) if s_tgt_raw is not None else torch.zeros_like(s_img)
        # Query target is unknown at inference -> placeholder.
        q_tgt = torch.zeros_like(q_img)

        s_img = _resize_bilinear(s_img, self.res)
        q_img = _resize_bilinear(q_img, self.res)
        s_tgt = _resize_bilinear(s_tgt, self.res)
        q_tgt = _resize_bilinear(q_tgt, self.res)

        img = torch.cat([s_img, q_img], dim=1)
        tgt = torch.cat([s_tgt, q_tgt], dim=1)

        img_norm = (img - IMAGENET_MEAN.view(3, 1, 1)) / IMAGENET_STD.view(3, 1, 1)
        tgt_norm = (tgt - IMAGENET_MEAN.view(3, 1, 1)) / IMAGENET_STD.view(3, 1, 1)

        return img_norm, tgt_norm, out_size, used

    def _stack_prompts(
        self,
        samples: List[Dict[str, Any]],
        context_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]], List[List[Any]]]:
        xs, ts, sizes, used_all = [], [], [], []
        for smp in samples:
            x, t, size, used = self.build_prompt_from_sample(smp, context_idx=context_idx)
            xs.append(x)
            ts.append(t)
            sizes.append(size)
            used_all.append(used)
        return torch.stack(xs, 0), torch.stack(ts, 0), sizes, used_all

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/preds_painter",
        batch_size: int = 4,
        max_batches: int | None = None,
        num_workers: int = 4,
        context_idx: int = 0,
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
        try_true_batch: bool = False,
        num_support: int = 1,
        use_multi_context: bool = False,
    ):
        """Iterate the VICL dataset and run Painter inference batch-by-batch.

        Per-batch flow:
          1. Build (img, tgt) prompts and stack to ``(B, 3, 2*res, res)``.
          2. Single masked forward through the Painter model (top half
             visible, bottom half masked via the cached
             ``bool_masked_pos``).
          3. Crop the bottom half of the unpatchified output, de-normalize
             to [0, 1], resize back to the original query size with
             nearest-neighbour, then call ``eval_fn``.

        ``num_support`` and ``use_multi_context`` are accepted for API
        parity but not used (Painter is single-context).
        """
        device = self.device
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

        print(f"Painter VICL: batch_size={batch_size}, max_batches={max_batches or 'ALL'}, device={device}")

        for _b, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                break
            if not batch_samples:
                continue

            B = len(batch_samples)

            x_b, t_b, out_sizes, _used_ids = self._stack_prompts(batch_samples, context_idx=context_idx)
            x_b = x_b.to(device, non_blocking=True)
            t_b = t_b.to(device, non_blocking=True)

            valid = torch.ones_like(t_b, device=device)

            bool_masked_pos = self.bool_masked_pos_1.expand(B, -1).contiguous()

            loss, y, mask = self.model(
                x_b.float(), t_b.float(), bool_masked_pos, valid.float()
            )
            y = self.model.unpatchify(y)
            # Defensive: handle BHWC outputs by transposing back to BCHW.
            if y.ndim == 4 and y.shape[1] != 3 and y.shape[-1] == 3:
                y = y.permute(0, 3, 1, 2).contiguous()

            y_full01 = (y * self.std + self.mean).clamp(0, 1)
            # Bottom half = predicted query target.
            pred_norm = y[:, :, self.res :, :]

            pred01 = (pred_norm * self.std + self.mean).clamp(0.0, 1.0)

            # De-normalize the inputs we fed the model so we can save them for debug.
            img_in01 = (x_b * self.std + self.mean).clamp(0, 1)
            tgt_in01 = (t_b * self.std + self.mean).clamp(0, 1)

            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx))

                ow, oh = out_sizes[i]
                pred_i = F.interpolate(pred01[i : i + 1], size=(oh, ow), mode="nearest").squeeze(0)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                row, extra = eval_fn(sample, pred_i, return_debug=want_qual)
                if logger is not None:
                    logger.log(row)

                if want_qual:
                    _save_any_rgb(out_dir / f"pred_{idx:06d}.png", pred_i)

                    dbg = extra.get("debug_imgs", None)
                    if isinstance(dbg, dict):
                        for name, img in dbg.items():
                            _save_any_rgb(out_dir / f"{name}_{idx:06d}.png", _to_chw01(img))

                    R = self.res
                    ctx_img = img_in01[i, :, :R, :].cpu()
                    qry_img = img_in01[i, :, R:, :].cpu()
                    ctx_tgt = tgt_in01[i, :, :R, :].cpu()
                    pred_R = pred01[i].cpu().clamp(0, 1)

                    grid_out_2x2 = _make_2x2_grid(ctx_img, ctx_tgt, qry_img, pred_R, padding=1)

                    _save_any_rgb(out_dir / f"grid_out_{idx:06d}.png", grid_out_2x2)

                    tgt_vis = extra.get("tgt_vis", None)
                    if tgt_vis is not None:
                        _save_any_rgb(out_dir / f"tgt_{idx:06d}.png", _to_chw01(tgt_vis))

                    qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"DONE Painter task={task}. Outputs in: {out_dir.resolve()}")
