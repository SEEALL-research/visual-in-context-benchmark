"""Prompt-Diffusion inference wrapper for ``pipeline_2``.

The model expects three conditioning streams:
  - ``query``       : ``(B, 3, H, W)`` float in ``[-1, 1]`` — image to edit.
  - ``example_pair``: ``(B, 6, H, W)`` float in ``[-1, 1]`` — channel-concat
                      of (example_query, example_target).
  - text            : a CLIP text prompt (typically empty).

Prompt-Diffusion is 1-shot only (a single support pair per query).

Detector annotators (``apply_hed`` / ``apply_uniformer`` / ``apply_midas``
/ ``apply_canny``) are imported only to support ``process_paths`` (the
notebook flow). VICL inference goes through ``run_sample`` and never
invokes them.
"""
import os
import random
from pathlib import Path
import cv2
from typing import Any, Dict, List, Optional, Tuple, Union
from evaluation.metrics import get_eval_fn

import numpy as np
import torch
import einops
from PIL import Image
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader
import sys
ROOT = Path.cwd()
print(ROOT, Path.cwd().resolve())
VP_ROOT = (ROOT / "models" / "prompt_diffusion" / "Prompt-Diffusion").resolve()
assert VP_ROOT.exists(), f"Prompt-Diffusion folder not found: {VP_ROOT}"
sys.path.insert(0, str(VP_ROOT))

from annotator.util import resize_image, HWC3
from annotator.hed import HEDdetector
from annotator.uniformer import UniformerDetector
from annotator.midas import MidasDetector
from annotator.canny import CannyDetector


apply_hed = HEDdetector()
apply_uniformer = UniformerDetector()
apply_midas = MidasDetector()
apply_canny = CannyDetector()


def _to_hwc_u8(img) -> np.ndarray:
    """Accept torch/numpy in CHW/HWC, float/uint8. Return HWC uint8 RGB."""
    if img is None:
        return None
    if torch.is_tensor(img):
        t = img.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3):
            t = t.permute(1, 2, 0)
        a = t.numpy()
    else:
        a = np.asarray(img)

    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=2)
    if a.shape[-1] > 3:
        a = a[..., :3]

    if a.dtype != np.uint8:
        amin, amax = float(np.min(a)), float(np.max(a))
        if amin < 0.0:  # likely [-1,1]
            a = (a + 1.0) / 2.0
        a = np.clip(a, 0.0, 1.0)
        a = (a * 255.0 + 0.5).astype(np.uint8)

    return a


def _save_any_rgb(path: Path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = _to_hwc_u8(img)
    if a is None:
        return
    Image.fromarray(a).save(path)


def _collate_as_list(batch: List[Dict[str, Any]]):
    return batch


def _to_numpy_rgb_u8(x) -> np.ndarray:
    """Return HWC uint8 RGB from str/Path/PIL/np.ndarray/torch.Tensor."""
    if isinstance(x, (str, Path)):
        return np.array(Image.open(x).convert("RGB"), dtype=np.uint8)
    if isinstance(x, Image.Image):
        return np.array(x.convert("RGB"), dtype=np.uint8)
    if isinstance(x, np.ndarray):
        a = x
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        if a.shape[-1] == 4:
            a = a[..., :3]
        if a.dtype != np.uint8:
            a = (np.clip(a, 0, 255).astype(np.uint8)
                 if a.max() > 1.5 else (np.clip(a, 0, 1) * 255).astype(np.uint8))
        return a
    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (1, 3):
            t = t.permute(1, 2, 0)
        if t.ndim == 2:
            t = t.unsqueeze(-1)
        a = t.numpy()
        if a.ndim == 3 and a.shape[-1] == 1:
            a = np.repeat(a, 3, axis=2)
        if a.dtype != np.uint8:
            mx = float(a.max()) if a.size else 0.0
            a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if mx <= 1.5 else np.clip(a, 0, 255).astype(np.uint8)
        return a[..., :3]
    raise ValueError(f"Unsupported image type: {type(x)}")


def _save_rgb(path: Union[str, Path], img_u8: np.ndarray):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8).save(path)


def _safe_resize_hwc(img: np.ndarray, H: int, W: int) -> np.ndarray:
    """Force an HWC image to exactly (H, W, C) using cv2 (dtype-preserving)."""
    if img is None:
        return img
    if img.shape[0] == H and img.shape[1] == W:
        return img
    interp = cv2.INTER_NEAREST if img.dtype == np.uint8 else cv2.INTER_LINEAR
    out = cv2.resize(img, (W, H), interpolation=interp)
    # cv2 drops the channel dim for single-channel images; restore it.
    if out.ndim == 2:
        out = out[..., None]
    return out


def _concat_pair(ex_q_u8: np.ndarray, ex_t_u8: np.ndarray) -> np.ndarray:
    """Channel-concat example_query and example_target into HWC with 6 channels."""
    ex_q_u8 = ex_q_u8[..., :3]
    ex_t_u8 = ex_t_u8[..., :3]
    return np.concatenate([ex_q_u8, ex_t_u8], axis=2)


def prepair_input(
    input_image,
    example_image,
    task,
    resolution=512,
    input_source=None,
    example_source=None,
):
    """Reproduce the original Prompt-Diffusion notebook input pipeline.

    Used only by ``PromptDiffusionWrapper.process_paths`` (file-path-based
    inference outside the VICL benchmark). VICL evaluation goes through
    ``run_sample``, which receives already-loaded images and skips the
    detector branches.
    """
    input_image = resize_image(HWC3(np.array(Image.open(input_image))), resolution)
    example_image = resize_image(HWC3(np.array(Image.open(example_image))), resolution)
    H, W, C = input_image.shape

    if input_source is not None:
        input_source = HWC3(np.array(Image.open(input_source)))
        detected_map = cv2.resize(input_source, (W, H), interpolation=cv2.INTER_LINEAR)
    elif task == 'inv_hed':
        detected_map = apply_hed(input_image)
    elif task == 'inv_seg':
        detected_map = apply_uniformer(input_image)
    elif task == 'inv_depth':
        detected_map, _ = apply_midas(input_image)
    elif task == 'inv_normal':
        _, detected_map = apply_midas(input_image)
    elif task == 'inv_canny':
        detected_map = apply_canny(input_image, 100, 200)
    elif task in ['hed', 'seg', 'depth', 'normal']:
        detected_map = input_image
    else:
        detected_map = input_image

    query = 2 * torch.from_numpy(HWC3(detected_map.copy())).float().cuda() / 255.0 - 1.0

    if example_source is not None:
        example_source = HWC3(np.array(Image.open(example_source)))
        example_source = cv2.resize(example_source, (W, H), interpolation=cv2.INTER_LINEAR)
        example = np.concatenate([example_source, example_image], axis=2)
    elif task == 'inv_hed':
        example_source = HWC3(apply_hed(example_image))
        example = np.concatenate([example_source, example_image], axis=2)
    elif task == 'inv_seg':
        example_source = HWC3(apply_uniformer(example_image))
        example = np.concatenate([example_source, example_image], axis=2)
    elif task == 'inv_depth':
        example_source, _ = apply_midas(example_image)
        example = np.concatenate([HWC3(example_source), example_image], axis=2)
    elif task == 'inv_normal':
        _, example_source = apply_midas(example_image)
        example = np.concatenate([HWC3(example_source), example_image], axis=2)
    elif task == 'inv_canny':
        example_source = HWC3(apply_canny(example_image, 100, 200))
        example = np.concatenate([example_source, example_image], axis=2)
    elif task == 'hed':
        example_source = HWC3(apply_hed(example_image))
        example = np.concatenate([example_image, example_source], axis=2)
    elif task == 'seg':
        example_source = HWC3(apply_uniformer(example_image))
        example = np.concatenate([example_image, example_source], axis=2)
    elif task == 'depth':
        example_source, _ = apply_midas(example_image)
        example = np.concatenate([example_image, HWC3(example_source)], axis=2)
    elif task == 'normal':
        _, example_source = apply_midas(example_image)
        example = np.concatenate([example_image, HWC3(example_source)], axis=2)
    else:
        example = np.concatenate([example_image, example_image], axis=2)

    example = 2 * torch.from_numpy(example.copy()).float().cuda() / 255.0 - 1.0
    return query, example, input_image, example_image, example_source


class PromptDiffusionWrapper:
    """Prompt-Diffusion VICL wrapper.

    Inference modes
    ---------------
    - ``run_sample(sample, ...)``: the VICL path used by ``run_vicl_batched``.
    - ``process_paths(...)``     : the original file-path notebook path
      (kept for standalone use; not invoked by the pipeline).

    Context handling
    ----------------
    1-shot only (``num_support == 1``): uses ``contexts[context_idx]``.

    Memory toggling
    ---------------
    If ``save_memory=True`` and the cldm model exposes ``low_vram_shift``,
    it is called before/after diffusion to swap modules between CPU and GPU.
    """

    def __init__(
        self,
        model,
        sampler,
        device: str = "cuda",
        image_resolution: int = 384,
        ddim_steps: int = 20,
        eta: float = 0.0,
        strength: float = 1.0,
        guess_mode: bool = False,
        cfg_scale: float = 1.0,
        prompt: str = "",
        a_prompt: str = "",
        n_prompt: str = "",
        save_memory: bool = False,
        task: str = "seg",
    ):
        self.model = model.eval()
        self.sampler = sampler
        self.device = device
        self.image_resolution = int(image_resolution)
        self.ddim_steps = int(ddim_steps)
        self.eta = float(eta)
        self.strength = float(strength)
        self.guess_mode = bool(guess_mode)
        self.cfg_scale = float(cfg_scale)
        self.prompt = prompt
        self.a_prompt = a_prompt
        self.n_prompt = n_prompt
        self.save_memory = bool(save_memory)
        self.task = task

    @torch.no_grad()
    def run_sample(
        self,
        sample: Dict[str, Any],
        context_idx: int = 0,
        num_support: int = 1,
        use_collage: bool = False,
        seed: int = 0,
        num_samples: int = 1,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Run a single-sample diffusion forward.

        Returns ``(pred_u8, debug)`` where ``pred_u8`` is the first sample
        as HWC uint8 RGB and ``debug`` carries the inputs that were
        actually fed to the model (example_query, example_target, query,
        output) for qualitative dumps.
        """
        assert num_support == 1 and not use_collage, (
            f"[PromptDiffusion] num_support={num_support}, use_collage={use_collage} "
            f"is unsupported: PromptDiffusion is 1-shot only."
        )

        ctxs = sample.get("contexts", []) or []
        if not isinstance(ctxs, (list, tuple)) or len(ctxs) == 0:
            raise ValueError("sample has no contexts; need at least one example pair")

        query_rgb = _to_numpy_rgb_u8(sample["query"])

        ctx = ctxs[min(context_idx, len(ctxs) - 1)]
        example_query_rgb = _to_numpy_rgb_u8(ctx.get("image"))
        example_target_rgb = _to_numpy_rgb_u8(ctx.get("target"))

        query_t, example_pair_t, ex_q_u8, ex_t_u8, q_u8 = self._build_query_and_examplepair(
            query_rgb=query_rgb,
            example_query_rgb=example_query_rgb,
            example_target_rgb=example_target_rgb,
        )

        if num_samples > 1:
            query_t = query_t.repeat(num_samples, 1, 1, 1)
            example_pair_t = example_pair_t.repeat(num_samples, 1, 1, 1)

        text = (self.prompt + ", " + self.a_prompt).strip(" ,")
        c = self.model.get_learned_conditioning([text] * num_samples)
        uc = self.model.get_learned_conditioning([self.n_prompt] * num_samples)

        cond = {"c_crossattn": [c], "example_pair": [example_pair_t], "query": [query_t]}
        un_cond = {"c_crossattn": [uc], "example_pair": [example_pair_t], "query": [query_t]}

        if seed is None or seed < 0:
            seed = random.randint(0, 65535)
        seed_everything(seed)

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=False)

        self.model.control_scales = (
            [self.strength * (0.825 ** float(12 - i)) for i in range(13)]
            if self.guess_mode
            else ([self.strength] * 13)
        )

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=True)

        # cldm sampler.sample is positional: (S, batch_size, shape, conditioning, ...).
        _, _, H, W = query_t.shape
        shape = (4, H // 8, W // 8)
        samples_latent, _ = self.sampler.sample(
            self.ddim_steps,
            num_samples,
            shape,
            cond,
            verbose=False,
            eta=self.eta,
            unconditional_guidance_scale=self.cfg_scale,
            unconditional_conditioning=un_cond,
        )

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=False)

        x = self.model.decode_first_stage(samples_latent)

        x = einops.rearrange(x, "b c h w -> b h w c")
        x_u8 = (x * 127.5 + 127.5).clamp(0, 255).byte().detach().cpu().numpy()

        pred_u8 = x_u8[0]

        debug = {
            "example_query": ex_q_u8,
            "example_target": ex_t_u8,
            "query": q_u8,
            "output": pred_u8,
        }
        return pred_u8, debug

    def _build_query_and_examplepair(
        self,
        query_rgb: np.ndarray,
        example_query_rgb: np.ndarray,
        example_target_rgb: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        """Resize all three images to ``image_resolution`` and pack into SD inputs.

        Returns ``(query_t, example_pair_t, ex_q_u8, ex_t_u8, q_u8)``:
        ``query_t`` is ``(1, 3, H, W)`` and ``example_pair_t`` is
        ``(1, 6, H, W)`` — both float in ``[-1, 1]`` on ``self.device``.
        The uint8 arrays are returned for debug saving.
        """
        q_u8 = resize_image(HWC3(query_rgb), self.image_resolution)
        H, W, _ = q_u8.shape

        ex_q_u8 = resize_image(HWC3(example_query_rgb), self.image_resolution)
        ex_q_u8 = _safe_resize_hwc(ex_q_u8, H, W)

        # Use the provided context target verbatim — do NOT regenerate it
        # via uniformer/hed/etc. (that path is only for process_paths).
        ex_t_u8 = resize_image(HWC3(example_target_rgb), self.image_resolution)
        ex_t_u8 = _safe_resize_hwc(ex_t_u8, H, W)

        example_pair_u8 = _concat_pair(ex_q_u8, ex_t_u8)

        query_t = (2.0 * torch.from_numpy(q_u8).float().to(self.device) / 255.0 - 1.0)
        example_pair_t = (2.0 * torch.from_numpy(example_pair_u8).float().to(self.device) / 255.0 - 1.0)

        query_t = einops.rearrange(query_t.unsqueeze(0), "b h w c -> b c h w").contiguous()
        example_pair_t = einops.rearrange(example_pair_t.unsqueeze(0), "b h w c -> b c h w").contiguous()

        return query_t, example_pair_t, ex_q_u8, ex_t_u8, q_u8

    @torch.no_grad()
    def process_paths(
        self,
        input_image_path: str,
        example_target_path: str,
        example_query_path: Optional[str] = None,
        input_source_path: Optional[str] = None,
        seed: int = 1,
        num_samples: int = 1,
        return_debug: bool = True,
        save_debug_dir: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """File-path entry point mirroring the original notebook.

        Maps to: ``input_image`` = query (RGB), ``example_image`` =
        example_target, ``example_source`` = example_query.
        """
        query_t, example_pair_t, q_u8_resized, ex_img_u8_resized, ex_src_u8_resized = prepair_input(
            input_image_path,
            example_target_path,
            task="normal",
            resolution=self.image_resolution,
            input_source=input_source_path,
            example_source=example_query_path,
        )

        query = torch.stack([query_t] * num_samples, dim=0)
        query = einops.rearrange(query, 'b h w c -> b c h w').clone() if query.ndim == 4 else query

        example_pair = torch.stack([example_pair_t] * num_samples, dim=0)
        example_pair = einops.rearrange(example_pair, 'b h w c -> b c h w').clone() if example_pair.ndim == 4 else example_pair

        if seed is None or seed < 0:
            seed = random.randint(0, 65535)
        seed_everything(seed)

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=False)

        text = (self.prompt + ", " + self.a_prompt).strip(" ,")
        cond = {
            "c_crossattn": [self.model.get_learned_conditioning([text] * num_samples)],
            "example_pair": [example_pair],
            "query": [query],
        }
        un_cond = {
            "c_crossattn": [self.model.get_learned_conditioning([self.n_prompt] * num_samples)],
            "example_pair": [example_pair],
            "query": [query],
        }

        _, _, H, W = query.shape
        shape = (4, H // 8, W // 8)

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=True)

        self.model.control_scales = (
            [self.strength * (0.825 ** float(12 - i)) for i in range(13)]
            if self.guess_mode
            else ([self.strength] * 13)
        )

        samples, _ = self.sampler.sample(
            self.ddim_steps,
            num_samples,
            shape,
            cond,
            verbose=False,
            eta=self.eta,
            unconditional_guidance_scale=self.cfg_scale,
            unconditional_conditioning=un_cond,
        )

        if self.save_memory and hasattr(self.model, "low_vram_shift"):
            self.model.low_vram_shift(is_diffusing=False)

        x = self.model.decode_first_stage(samples)
        x = (einops.rearrange(x, 'b c h w -> b h w c') * 127.5 + 127.5).clamp(0, 255).byte()
        out_u8 = x.detach().cpu().numpy()

        output0 = out_u8[0]

        debug = {}
        if return_debug:
            debug = {
                "example_query": HWC3(ex_src_u8_resized) if ex_src_u8_resized is not None else None,
                "example_target": HWC3(ex_img_u8_resized) if ex_img_u8_resized is not None else None,
                "query": HWC3(q_u8_resized),
                "output": HWC3(output0),
            }

        if save_debug_dir is not None and return_debug:
            d = Path(save_debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            if debug.get("example_query") is not None:
                _save_rgb(d / "example_query.png", debug["example_query"])
            if debug.get("example_target") is not None:
                _save_rgb(d / "example_target.png", debug["example_target"])
            _save_rgb(d / "query.png", debug["query"])
            _save_rgb(d / "output.png", debug["output"])

        return output0, debug

    @torch.no_grad()
    def run_vicl_batched(
        self,
        ds,
        output_dir,
        device: str = "cuda",
        batch_size: int = 1,            # unused (PromptDiffusion runs sequentially)
        max_batches: int | None = None, # interpreted as max number of samples
        try_true_batch: bool = False,   # unused
        num_workers: int = 0,           # unused
        context_idx: int = 0,
        num_support: int = 1,
        use_multi_context: bool = False,
        logger=None,
        qualitative_max: int = 20,
        qualitative_prob: float = 0.05,
        qualitative_seed: int | None = 0,
        seed: Optional[int] = None,
        continue_inference: bool = False,
        **kwargs,
    ):
        """Sequential 1-shot VICL inference for Prompt-Diffusion.

        ``batch_size``, ``num_workers`` and ``try_true_batch`` are accepted
        for API parity but ignored. ``max_batches`` is reinterpreted as the
        maximum number of samples to process (no DataLoader is used).
        1-shot only: asserts ``not use_multi_context and num_support == 1``
        and uses ``contexts[context_idx]``. ``seed`` (forwarded by the
        pipeline from runner_cfg) is used for per-sample reproducibility;
        defaults to 0 if None.

        ``continue_inference=True`` resumes a partial run: any query whose id
        is already present in ``logger.query_ids_already_processed`` (populated
        by ``SimpleLogger`` from a prior metrics CSV) is skipped before the
        expensive diffusion forward. The pipeline opens the logger in
        continued-run (append) mode when this is set.
        """
        assert not use_multi_context and num_support == 1, (
            f"[PromptDiffusion] num_support={num_support}, use_multi_context={use_multi_context} "
            f"is unsupported: PromptDiffusion is 1-shot only."
        )

        device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = device

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        max_samples = max_batches

        task = getattr(ds, "task", None)
        eval_fn = get_eval_fn(task)

        rng = random.Random(qualitative_seed or 0)
        qual_saved = 0

        n = len(ds)
        stop = n if max_samples is None else min(n, int(max_samples))

        print(f"[PromptDiffusion] Running {task} with stop={stop}/{n}, num_support=1 on {device} …")

        for i in range(stop):
            sample = ds[i]
            idx = int(sample.get("query_index", i))

            # Resume support: skip queries already logged in a previous run
            # before running the (expensive) diffusion forward.
            if (continue_inference and logger is not None
                    and hasattr(logger, "query_ids_already_processed")
                    and idx in logger.query_ids_already_processed):
                print(f"[PromptDiffusion] Skipping already processed query with id={idx}")
                continue

            sample["_vicl_use_multi_context"] = False
            sample["_vicl_num_support"] = 1
            sample["_vicl_context_idx"] = int(context_idx)

            want_qual = (qual_saved < qualitative_max) and (rng.random() < qualitative_prob)

            effective_seed = seed if seed is not None else 0

            pred_u8, debug = self.run_sample(
                sample,
                context_idx=context_idx,
                num_support=1,
                use_collage=False,
                seed=effective_seed,
                num_samples=1,
            )

            # Hand the prediction to eval_fn in the same CHW [0,1] form as MAE.
            pred_chw = torch.from_numpy(pred_u8).permute(2, 0, 1).float() / 255.0

            row, extra = eval_fn(sample, pred_chw, return_debug=want_qual)

            idx_for_files = row.get("id", None)
            if idx_for_files is None:
                idx_for_files = sample.get("query_index", sample.get("index", idx))
            idx_for_files = int(idx_for_files)

            # Stamp a stable id so SimpleLogger can rebuild
            # ``query_ids_already_processed`` on a continued run.
            row["id"] = idx_for_files
            row["query_index"] = idx_for_files

            if logger is not None:
                logger.log(row)

            if want_qual:
                _save_any_rgb(out_dir / f"pred_{idx_for_files:06d}.png", pred_u8)

                tgt_vis = extra.get("tgt_vis", None) if isinstance(extra, dict) else None
                if tgt_vis is not None:
                    _save_any_rgb(out_dir / f"tgt_{idx_for_files:06d}.png", tgt_vis)

                dbg = extra.get("debug_imgs", None) if isinstance(extra, dict) else None
                if isinstance(dbg, dict):
                    for name, img in dbg.items():
                        _save_any_rgb(out_dir / f"{name}_{idx_for_files:06d}.png", img)

                if isinstance(debug, dict):
                    if debug.get("query") is not None:
                        _save_any_rgb(out_dir / f"query_{idx_for_files:06d}.png", debug["query"])
                    if debug.get("example_query") is not None:
                        _save_any_rgb(out_dir / f"ctx_query_{idx_for_files:06d}.png", debug["example_query"])
                    if debug.get("example_target") is not None:
                        _save_any_rgb(out_dir / f"ctx_target_{idx_for_files:06d}.png", debug["example_target"])

                qual_saved += 1

            if device == "cuda":
                torch.cuda.empty_cache()

        print(f"[PromptDiffusion] DONE with {task}. Saved to: {out_dir.resolve()}")
