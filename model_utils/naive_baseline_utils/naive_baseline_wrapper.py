"""Naive baseline wrapper for ``pipeline_2``.

Naive baselines do not perform any in-context learning. They use either
the query itself (``naive_baseline_query``) or a context target
(``naive_baseline_ctx_target``) as the prediction. Both modes produce a
CHW [0,1] tensor and call the same ``eval_fn`` used by the real models,
so metrics are directly comparable.
"""
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from evaluation.metrics import get_eval_fn


def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


def _to_chw01(x: Any) -> torch.Tensor:
    """Best-effort conversion to CHW float in [0,1]."""
    if isinstance(x, Image.Image):
        arr = np.array(x.convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            a = a.astype(np.float32)
            mn, mx = float(a.min()), float(a.max())
            a = (a - mn) / (mx - mn + 1e-12) if mx > mn else a * 0.0
            a = np.repeat(a[..., None], 3, axis=-1)
            return torch.from_numpy(a).permute(2, 0, 1).float().clamp(0, 1)

        if a.ndim == 3 and a.shape[-1] in (1, 3):
            if a.dtype == np.uint8:
                t = torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
            else:
                t = torch.from_numpy(a).permute(2, 0, 1).float()
                if t.max() > 1.0:
                    t = t / 255.0
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            return t.clamp(0, 1)

        if a.ndim == 3 and a.shape[0] in (1, 3):
            t = torch.from_numpy(a).float()
            if t.max() > 1.0:
                t = t / 255.0
            if t.shape[0] == 1:
                t = t.repeat(3, 1, 1)
            return t.clamp(0, 1)

        raise ValueError(f"_to_chw01 unsupported ndarray shape: {a.shape}")

    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).contiguous()
        t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        if t.ndim == 3 and t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return t.clamp(0, 1)

    raise ValueError(f"_to_chw01 unsupported type: {type(x)}")


def _save_chw01_png(x: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = x.detach().float().cpu().clamp(0.0, 1.0)
    if t.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got {tuple(t.shape)}")
    save_image(t, str(path))


SUPPORTED_NAIVE_MODES = (
    "naive_baseline_ctx_target",
    "naive_baseline_query",
)


class NaiveBaselineWrapper:
    """Wrapper supporting the plain naive baselines.

    Supported modes
    ---------------
      - ``"naive_baseline_ctx_target"`` -> copy the selected context's target.
      - ``"naive_baseline_query"``      -> copy the query image itself.

    Predictions are CHW float tensors in [0,1] at whatever resolution the
    dataset produces.
    """

    def __init__(self, mode: str, image_size: int = 224):
        self.mode = mode.lower()
        if self.mode not in SUPPORTED_NAIVE_MODES:
            raise ValueError(
                f"Unsupported naive baseline mode: {mode!r}. "
                f"Expected one of {SUPPORTED_NAIVE_MODES}."
            )
        self.image_size = int(image_size)
        self.target_query = self.mode == "naive_baseline_query"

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
        """Iterate the VICL dataset and evaluate the configured naive baseline.

        Per sample:
          1. Source the prediction (query if ``target_query``, otherwise the
             selected context target).
          2. Hand the resulting CHW [0,1] tensor to ``eval_fn``.
        """
        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(num_workers, os.cpu_count() or 1),
            pin_memory=False,
            collate_fn=_collate_as_list,
        )

        task = getattr(ds, "task", None)
        eval_fn = get_eval_fn(task)

        rng = random.Random(qualitative_seed or 0)
        qual_saved = 0
        global_idx = 0
        batches_done = 0

        print(f"[{self.mode.upper()}] batch_size={batch_size}, max_batches={max_batches or 'ALL'} on {device}")

        for _, batch_samples in enumerate(loader):
            if max_batches is not None and batches_done >= max_batches:
                print(f"[{self.mode.upper()}] Reached max_batches limit.")
                break
            if not batch_samples:
                continue

            for sample in batch_samples:
                idx = int(sample.get("query_index", global_idx))

                multi = bool(use_multi_context and num_support > 1)
                effective_num_support = int(num_support) if multi else 1

                if self.target_query:
                    pred_raw = sample.get("query", None)
                else:
                    ctxs = sample.get("contexts", [])
                    if not isinstance(ctxs, (list, tuple)):
                        ctxs = []

                    if len(ctxs) == 0:
                        pred_raw = None
                    else:
                        if multi:
                            k_ctx = min(len(ctxs), effective_num_support, 7)
                            pick = k_ctx - 1
                        else:
                            pick = min(max(int(context_idx), 0), len(ctxs) - 1)
                        pred_raw = ctxs[pick].get("target", None)

                pred_img = torch.zeros((3, 1, 1), dtype=torch.float32) if pred_raw is None else _to_chw01(pred_raw)

                sample["_vicl_use_multi_context"] = bool(multi)
                sample["_vicl_num_support"] = int(num_support)
                sample["_vicl_context_idx"] = int(context_idx)

                want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

                row, extra = eval_fn(sample, pred_img, return_debug=want_qual)
                if logger is not None:
                    logger.log(row)

                if want_qual:
                    _save_chw01_png(pred_img, out_dir / f"pred_{idx:06d}.png")

                    qual_saved += 1

                global_idx += 1

            batches_done += 1

        print(f"[{self.mode.upper()}] DONE with {task}. Saved to: {out_dir.resolve()}")
