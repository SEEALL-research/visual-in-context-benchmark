"""DeLVM inference wrapper used by ``pipeline_2.run_pipeline_2``.

Token sequence per query:
    [ctx_img_0, ctx_tgt_0, ..., ctx_img_K, ctx_tgt_K, query_img]
Each image is encoded by the VQGAN to 256 ids (16x16 codebook grid). The
model generates 256 new tokens, decoded back to the predicted query target.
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
from torchvision import transforms
from torchvision.utils import save_image

from evaluation.metrics import get_eval_fn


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


def _save_hwc01_png(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def _pil_rgb(x: Any, fallback_size: int = 256) -> Image.Image:
    """Best-effort convert common inputs to PIL RGB; fallback is a black square."""
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3):
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            t = t.float()
            if t.max() > 1.5:
                t = t / 255.0
            t = t.clamp(0, 1)
            arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr, mode="RGB")
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.float()
            if t.max() > 1.5:
                t = t / 255.0
            t = t.clamp(0, 1)
            arr = (t.numpy() * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr, mode="RGB")
    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        if a.ndim == 3 and a.shape[-1] in (1, 3):
            if a.shape[-1] == 1:
                a = np.repeat(a, 3, axis=-1)
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 1) * 255.0
                a = a.round().astype(np.uint8)
            return Image.fromarray(a, mode="RGB")

    return Image.new("RGB", (fallback_size, fallback_size), (0, 0, 0))


class DeLVMWrapper:
    """DeLVM (autoregressive vision LM) inference wrapper.

    Pipeline per query:
      1. Build a flat list of PIL images
         ``[(ctx_img, ctx_tgt) * K, query_img]``.
      2. VQGAN-encode each to 256 ids (16x16 grid) and concatenate.
      3. ``model.generate(..., max_new_tokens=256)`` to produce the
         predicted target token sequence.
      4. VQGAN-decode the final 256 tokens back to a (3, 256, 256) image.
    """

    def __init__(
        self,
        model: nn.Module,
        vq_model: nn.Module,
        generation_config,
        device: str = "cuda",
        image_size: int = 256,
    ):
        self.model = model.eval()
        self.vq_model = vq_model.eval()
        self.generation_config = generation_config
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.image_size = int(image_size)

        # Match DeLVM demo (Resize 256 + CenterCrop 256 + ToTensor)
        self.encode_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
            ]
        )

    @torch.no_grad()
    def _encode_imgs_to_ids(self, imgs_chw01: torch.Tensor) -> torch.Tensor:
        """Encode (N,3,H,W) [0,1] images to (N, 256) VQGAN token ids."""
        _q, indices = self.vq_model.encode(imgs_chw01)
        ids = indices.reshape(indices.shape[0], -1).long()
        return ids

    @torch.no_grad()
    def _decode_ids_to_img(self, out_ids: torch.Tensor) -> torch.Tensor:
        """Decode (B, 256) VQGAN ids back to (B, 3, 256, 256) images."""
        tokens = self.vq_model.quantize.get_codebook_entry_for_lvm(out_ids)
        B = tokens.shape[0]
        tokens = tokens.view(B, tokens.shape[1] // 16, 16, -1).permute(0, 3, 1, 2).contiguous()
        decoded = self.vq_model.decode(tokens)
        return decoded

    @staticmethod
    def _to_chw01(x: torch.Tensor) -> torch.Tensor:
        """Normalize a tensor to CHW float [0,1] on cpu (handles HWC and [-1,1])."""
        t = x.detach().float().cpu()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.max() > 1.5:
            if t.min() < 0.0:
                t = (t + 1.0) / 2.0
            else:
                t = t / 255.0
        return t.clamp(0, 1)

    def _build_sequence_pils(
        self,
        sample: Dict[str, Any],
        num_support: int = 1,
        context_idx: int = 0,
        use_multi_context: bool = False,
    ) -> Tuple[List[Image.Image], List[Any], Dict[str, Any]]:
        """Build the per-query prompt as a list of PIL RGB images.

        Order: ``[(ctx_img, ctx_tgt) * K, query_img]``. Single-context mode
        picks ``contexts[context_idx]``; multi-context mode takes the first
        ``num_support`` contexts. If no context is available, a black
        placeholder target is paired with the query image.

        Returns ``(seq_imgs, used_ctx_ids, debug_dict)`` where ``debug_dict``
        carries HWC [0,1] copies of the query and contexts for qualitative
        dumps.
        """
        ctxs = sample.get("contexts", [])
        if not isinstance(ctxs, (list, tuple)):
            ctxs = []

        def ctx_id(ctx: Dict[str, Any]):
            return ctx.get("query_index") or ctx.get("index") or ctx.get("id")

        query_pil = _pil_rgb(sample.get("query", None), fallback_size=self.image_size)

        seq_imgs: List[Image.Image] = []
        used: List[Any] = []
        dbg_ctx: List[Dict[str, Any]] = []

        if use_multi_context and num_support > 1:
            k = min(len(ctxs), int(num_support))
            for i in range(k):
                ctx = ctxs[i]
                used.append(ctx_id(ctx))

                c_img_pil = _pil_rgb(ctx.get("image", query_pil), fallback_size=self.image_size)
                c_tgt_pil = _pil_rgb(ctx.get("target", None), fallback_size=self.image_size)
                seq_imgs.extend([c_img_pil, c_tgt_pil])

                dbg_ctx.append(
                    {
                        "x": _to_hwc01_rgb(ctx.get("image", query_pil)),
                        "y": _to_hwc01_rgb(ctx.get("target", None)),
                        "index": ctx.get("index", None),
                    }
                )

        else:
            if len(ctxs) > int(context_idx):
                ctx = ctxs[int(context_idx)]
                used = [ctx_id(ctx)]

                c_img_pil = _pil_rgb(ctx.get("image", query_pil), fallback_size=self.image_size)
                c_tgt_pil = _pil_rgb(ctx.get("target", None), fallback_size=self.image_size)
                seq_imgs.extend([c_img_pil, c_tgt_pil])

                dbg_ctx.append(
                    {
                        "x": _to_hwc01_rgb(ctx.get("image", query_pil)),
                        "y": _to_hwc01_rgb(ctx.get("target", None)),
                        "index": ctx.get("index", None),
                    }
                )
            else:
                # Fall back to query-as-context with a black target placeholder.
                c_img_pil = query_pil
                c_tgt_pil = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
                seq_imgs.extend([c_img_pil, c_tgt_pil])

                dbg_ctx.append(
                    {
                        "x": _to_hwc01_rgb(query_pil),
                        "y": np.zeros((self.image_size, self.image_size, 3), dtype=np.float32),
                        "index": None,
                    }
                )

        seq_imgs.append(query_pil)

        qy = sample.get("target", None)
        dbg = {
            "query_x": _to_hwc01_rgb(sample.get("query", query_pil)),
            "query_y": _to_hwc01_rgb(qy) if qy is not None else None,
            "contexts": dbg_ctx,
        }

        return seq_imgs, used, dbg

    def _save_chw01_png(self, x: torch.Tensor, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        t = self._to_chw01(x)
        save_image(t, str(path))

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/preds",
        device: str = "cuda",
        batch_size: int = 2,
        max_batches: int | None = None,
        num_workers: int = 4,
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
        try_true_batch: bool = False,
        seed: Optional[int] = None,
        continue_inference: bool = False,
        **kwargs,
    ):
        """Run DeLVM autoregressive generation over the whole VICL dataset.

        Per-batch flow:
          1. Build flat PIL prompts and stack them into one tensor.
          2. VQGAN-encode all prompt images in one batched call.
          3. Reshape to ``(B, L*256)`` and call ``model.generate``.
          4. Take the last 256 generated tokens, VQGAN-decode them, clamp to
             ``[0, 1]`` and pass each prediction to ``eval_fn``.

        All samples in a batch must use the same number of context pairs
        (asserted). ``seed`` re-seeds ``random/numpy/torch`` before each
        ``generate`` call. ``try_true_batch`` is accepted for API parity
        but ignored — DeLVM always uses one ``model.generate`` per batch.

        ``continue_inference=True`` resumes a partial run: any query whose id
        is already present in ``logger.query_ids_already_processed`` (populated
        by ``SimpleLogger`` from a prior metrics CSV) is dropped from its batch
        before the expensive VQGAN encode + ``generate``. Every ``eval_fn``
        stamps ``row["id"] = sample["query_index"]``, so those ids compare
        directly against ``query_index``. The pipeline opens the logger in
        continued-run (append) mode when this is set.

        NOTE: qualitative-image bookkeeping (``qual_saved``/``rng``) restarts
        from zero on a resumed run, so a run finished across several jobs can
        emit more than ``qualitative_max`` qualitative samples in total. This
        matches the existing SDVICL/PromptDiffusion resume behaviour; metrics
        rows are unaffected.
        """
        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model.to(device)
        self.vq_model.to(device)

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

        # Resume support: ids already present in the partial metrics CSV.
        skip_ids = set()
        if continue_inference and logger is not None:
            skip_ids = set(getattr(logger, "query_ids_already_processed", None) or ())
        n_skipped = 0

        print(f"[DeLVM] Running with batch_size={batch_size}, max_batches={max_batches or 'ALL'}, seed={seed} on {device} …")
        if continue_inference:
            print(f"[DeLVM] continue_inference=True — {len(skip_ids)} query id(s) already logged will be skipped.")

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                print("[DeLVM] Reached max_batches limit.")
                break

            B_loaded = len(batch_samples)
            if B_loaded == 0:
                continue

            # Resolve stable per-sample ids *before* any resume filtering so the
            # ``global_idx`` fallback keeps counting every sample the loader
            # yields, skipped or not — a resumed run then assigns the same ids
            # as a fresh one even for datasets without ``query_index``.
            sample_ids = [
                int(s.get("query_index", global_idx + k)) for k, s in enumerate(batch_samples)
            ]
            global_idx += B_loaded
            # Counted before the skip check so ``max_batches`` keeps meaning
            # "the first N batches of the dataset" on fresh and resumed runs.
            batches_done += 1

            if skip_ids:
                keep = [k for k, sid in enumerate(sample_ids) if sid not in skip_ids]
                if len(keep) < B_loaded:
                    n_skipped += B_loaded - len(keep)
                    batch_samples = [batch_samples[k] for k in keep]
                    sample_ids = [sample_ids[k] for k in keep]
                if not batch_samples:
                    continue

            B = len(batch_samples)

            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            seqs: List[List[Image.Image]] = []
            used_ctx: List[List[Any]] = []
            flat_imgs: List[torch.Tensor] = []
            dbg_list: List[Dict[str, Any]] = []

            for smp in batch_samples:
                seq_pils, used, dbg = self._build_sequence_pils(
                    smp,
                    num_support=int(num_support),
                    context_idx=int(context_idx),
                    use_multi_context=bool(use_multi_context and num_support > 1),
                )
                seqs.append(seq_pils)
                used_ctx.append(used)
                dbg_list.append(dbg)

                for im in seq_pils:
                    t = self.encode_transform(im)[0:3, :, :]
                    flat_imgs.append(t)

            flat = torch.stack(flat_imgs, dim=0).to(device, non_blocking=True)

            flat_ids = self._encode_imgs_to_ids(flat)

            # Each prompt image -> 256 VQ ids; concat along the sequence axis.
            seq_lens = [len(s) for s in seqs]
            assert len(set(seq_lens)) == 1, (
                "For true batching, all samples must have same number of prompt images. "
                "Ensure same num_support/use_multi_context across the run."
            )
            L = seq_lens[0]
            flat_ids = flat_ids.view(B, L, -1)
            input_ids = flat_ids.reshape(B, L * 256)

            outputs = self.model.generate(
                input_ids=input_ids,
                generation_config=self.generation_config,
                max_new_tokens=256,
                return_dict_in_generate=True,
                output_scores=False,
                do_sample=True,
            )
            out_ids = outputs.sequences[:, -256:].long()

            pred_imgs = self._decode_ids_to_img(out_ids)

            for i in range(B):
                sample = batch_samples[i]
                idx = sample_ids[i]

                pred = self._to_chw01(pred_imgs[i])

                sample["_vicl_use_multi_context"] = bool(use_multi_context and num_support > 1)
                sample["_vicl_num_support"] = int(num_support)
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                row, extra = eval_fn(sample, pred, return_debug=want_qual)

                if logger is not None:
                    logger.log(row)

                if want_qual:
                    dbg = dbg_list[i]
                    self._save_chw01_png(pred, out_dir / f"pred_{idx:06d}.png")

                    idx_for_files = idx

                    _save_hwc01_png(out_dir / f"query_{idx_for_files:06d}.png", dbg["query_x"])
                    for j, c in enumerate(dbg.get("contexts", [])):
                        _save_hwc01_png(out_dir / f"ctx{j}_query_{idx_for_files:06d}.png", c["x"])
                        _save_hwc01_png(out_dir / f"ctx{j}_target_{idx_for_files:06d}.png", c["y"])

                    tgt_vis = extra.get("tgt_vis", None)
                    if tgt_vis is not None:
                        tv = _pil_rgb(tgt_vis, fallback_size=self.image_size)
                        tv_t = self.encode_transform(tv)[0:3, :, :]
                        self._save_chw01_png(tv_t, out_dir / f"tgt_{idx:06d}.png")

                    dbg = extra.get("debug_imgs", None)
                    if isinstance(dbg, dict):
                        for name, img in dbg.items():
                            im = _pil_rgb(img, fallback_size=self.image_size)
                            im_t = self.encode_transform(im)[0:3, :, :]
                            self._save_chw01_png(im_t, out_dir / f"{name}_{idx:06d}.png")

                    qual_saved += 1

            if device == "cuda":
                torch.cuda.empty_cache()

        if n_skipped:
            print(f"[DeLVM] Resume: skipped {n_skipped} already-processed query/queries.")
        print(f"[DeLVM] DONE with {task}. Saved to: {out_dir.resolve()}")
