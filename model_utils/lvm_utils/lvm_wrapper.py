"""LVM inference wrapper used by ``pipeline_2.run_pipeline_2``.

LVM is autoregressive over frames. For each query the wrapper feeds the
flat sequence ``[x_1, y_1, ..., x_K, y_K, x_q]`` (HWC float32 RGB in
``[0, 1]`` at ``lvm_side``) and asks the backend to generate one new
frame, the predicted target ``y_q``.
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


class LvmWrapper:
    """Build LVM prompts, run batched inference, and feed predictions to ``eval_fn``.

    Prompt format: ``[x1, y1, x2, y2, ..., xK, yK, xq]`` -> generate ``yq``.
    All frames are HWC float32 RGB in ``[0, 1]`` at ``lvm_side`` resolution
    (no ImageNet normalization). The number of context pairs is bounded by
    ``(context_frames - 2) // 2`` (one slot for the query, one for the
    prediction).
    """

    def __init__(
        self,
        backend,                   # LocalInferenceModel or MultiProcessInferenceModel
        lvm_side: int = 256,
        context_frames: int = 16,  # must match backend.context_frames
    ):
        self.backend = backend
        self.lvm_side = int(lvm_side)
        self.context_frames = int(context_frames)

        if hasattr(self.backend, "model"):
            self.backend.model.eval()

    def build_prompt_from_sample(
        self,
        sample: Dict[str, Any],
        context_idx: int = 0,
        num_support: int = 1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Build the flat frame sequence for one query.

        Parameters
        ----------
        sample : dict
            VICL sample with keys ``"query"``, ``"contexts"`` (list of
            ``{"image", "target", "index"}``) and optionally ``"target"``.
        context_idx : int
            Offset into ``sample["contexts"]`` (where to start picking pairs).
        num_support : int
            Requested number of context pairs. Capped by both available
            contexts and the LVM frame budget
            ``max_pairs = (context_frames - 2) // 2``.

        Returns
        -------
        prompt : np.ndarray
            Shape ``(2*K + 1, lvm_side, lvm_side, 3)`` float32 in ``[0, 1]``.
        dbg : dict
            ``{"query_x", "query_y", "contexts": [{"x","y","index"}, ...]}``
            for qualitative dumps.
        """
        ctxs = sample.get("contexts", [])
        if not isinstance(ctxs, (list, tuple)):
            ctxs = []

        # Reserve 1 frame for the query and 1 for the predicted output.
        max_pairs = max(0, (self.context_frames - 1 - 1) // 2)
        k = min(max(0, num_support), max_pairs, max(0, len(ctxs) - context_idx))

        frames: List[np.ndarray] = []

        dbg_ctx = []
        for i in range(k):
            ctx = ctxs[context_idx + i]
            x = _to_hwc01_rgb(ctx["image"])
            y = _to_hwc01_rgb(ctx["target"])
            frames.extend([x, y])

            dbg_ctx.append({
                "x": _to_hwc01_rgb(ctx["image"]),
                "y": _to_hwc01_rgb(ctx["target"]),
                "index": ctx.get("index", None),
            })

        xq = _resize_hwc01(_to_hwc01_rgb(sample["query"]), self.lvm_side)
        frames.append(xq)

        dbg = {
            "query_x": _to_hwc01_rgb(sample["query"]),
            "query_y": _to_hwc01_rgb(sample.get("target", sample.get("target_raw", sample["query"])))
                      if sample.get("target", None) is not None else None,
            "contexts": dbg_ctx,
        }

        prompt = np.stack(frames, axis=0).astype(np.float32)
        return prompt, dbg

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir: str = "./output/lvm_preds",
        device: str = "cuda",
        batch_size: int = 4,
        max_batches: int | None = None,
        try_true_batch: bool = False,   # unused for LVM; kept for API compatibility
        num_workers: int = 4,
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,
        logger: Optional[Any] = None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: Optional[int] = 0,
        n_candidates: int = 1,
        temperature: float = 1.0,
        top_p: float = 0.9,
        seed: Optional[int] = None,
    ):
        """Run LVM inference over the whole VICL dataset.

        Per-batch flow:
          1. Build a prompt list via ``build_prompt_from_sample``.
          2. Call ``self.backend(...)`` to generate ``n_candidates``
             predictions per sample. Output shape:
             ``[B][n_candidates][n_new][H, W, 3]``.
          3. Convert each prediction to CHW float ``[0, 1]``, run
             ``eval_fn`` and log a row per candidate (tagged with
             ``candidate_id``). Optionally dump qualitative artifacts.

        ``use_multi_context=False`` forces ``num_support=1`` for the prompt
        even when the dataset built more contexts. ``try_true_batch`` is
        ignored (the backend handles batching internally). Stable id order
        for filenames/logging: ``row["id"]`` -> ``row["idx"]`` ->
        ``sample["query_index"]`` -> ``sample["index"]`` -> running counter.
        """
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

        print(f"[LVM] Running task={task} with batch_size={batch_size}, max_batches={max_batches or 'ALL'} on {device} …")

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                break

            B = len(batch_samples)
            if B == 0:
                continue

            prompts: List[np.ndarray] = []
            dbg_list: List[Dict[str, Any]] = []
            ids: List[int] = []

            effective_num_support = num_support if use_multi_context else 1

            for i in range(B):
                sample = batch_samples[i]
                idx = int(sample.get("query_index", global_idx + i))
                ids.append(idx)

                prompt, dbg = self.build_prompt_from_sample(
                    sample,
                    context_idx=context_idx,
                    num_support=effective_num_support,
                )
                prompts.append(prompt)
                dbg_list.append(dbg)

            outputs = self.backend(
                prompts,
                n_new_frames=1,
                n_candidates=n_candidates,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=seed,
            )

            for i in range(B):
                sample = batch_samples[i]
                idx = ids[i]

                sample["_vicl_use_multi_context"] = bool(use_multi_context and num_support > 1)
                sample["_vicl_num_support"] = int(num_support)
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                for cand_id in range(n_candidates):
                    # backend returns per-candidate (new_images, elapsed);
                    # new_images has shape [F, H, W, C] (F = n_new_frames = 1),
                    # so [0][0] selects the array and its single generated frame.
                    pred_hwc = outputs[i][cand_id][0][0]
                    pred_chw = torch.from_numpy(pred_hwc).permute(2, 0, 1).float().clamp(0, 1)

                    out = eval_fn(sample, pred_chw, return_debug=want_qual)

                    if isinstance(out, tuple) and len(out) == 2:
                        row, extra = out
                    else:
                        row, extra = out, {}

                    idx_for_files = row.get("id", None)
                    if idx_for_files is None:
                        idx_for_files = row.get("idx", None)
                    if idx_for_files is None:
                        idx_for_files = sample.get("query_index", sample.get("index", idx))
                    idx_for_files = int(idx_for_files)

                    row["id"] = idx_for_files
                    row["query_index"] = idx_for_files
                    row["candidate_id"] = int(cand_id)

                    if logger is not None:
                        logger.log(row)

                    if want_qual and cand_id == 0:
                        dbg = dbg_list[i]

                        _save_hwc01_png(out_dir / f"query_{idx_for_files:06d}.png", dbg["query_x"])

                        for j, c in enumerate(dbg["contexts"]):
                            _save_hwc01_png(out_dir / f"ctx{j}_query_{idx_for_files:06d}.png", c["x"])
                            _save_hwc01_png(out_dir / f"ctx{j}_target_{idx_for_files:06d}.png", c["y"])

                        if dbg.get("query_y") is not None:
                            _save_hwc01_png(out_dir / f"tgt_{idx_for_files:06d}.png", dbg["query_y"])

                        _save_chw01_png(out_dir / f"pred_{idx_for_files:06d}.png", pred_chw)

                        dbg_imgs = extra.get("debug_imgs", None) if isinstance(extra, dict) else None
                        if isinstance(dbg_imgs, dict):
                            for name, img in dbg_imgs.items():
                                if torch.is_tensor(img):
                                    _save_chw01_png(out_dir / f"{name}_{idx_for_files:06d}.png", img)
                                else:
                                    _save_hwc01_png(out_dir / f"{name}_{idx_for_files:06d}.png", _to_hwc01_rgb(img))

                        qual_saved += 1

                global_idx += 1

            batches_done += 1
            if device == "cuda":
                torch.cuda.empty_cache()

        if logger is not None and hasattr(logger, "flush"):
            try:
                logger.flush()
            except Exception:
                pass

        print(f"[LVM] DONE with {task}. Saved to: {out_dir.resolve()}")
