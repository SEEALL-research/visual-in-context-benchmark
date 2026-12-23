#!/usr/bin/env python
"""Generate Analogist-style text prompts for VIBE ``image_meta_data.csv`` files.

For every sample and every task a dataset runs, this adds task-suffixed columns
(context size = 1) to that dataset's ``image_meta_data.csv``:

    analogist_prompt_easy_ctx1_<task>   (CLIP-similar / easy-split support pair)
    analogist_prompt_random_ctx1_<task> (randomly sampled support pair)

Why task-suffixed: ``image_meta_data.csv`` is one file per dataset, but the
Analogist grid -- and therefore the caption -- is task-specific (B' for
colorization is the colorized query; for edge-detection it is an edge map). One
column pair per task keeps every task in the single per-dataset CSV. At inference
the Analogist wrapper reads ``ds.prompts[query_index]`` (see
model_utils/analogist_utils/analogist_wrapper.py); a loader picks the column
matching (task, easy/random) and materialises that list.

Grids are built through ``VicLDatasetFromCSV`` -- NOT by resolving files by hand
-- so they are byte-identical to what the models see at inference. This is what
makes the "online" tasks (colorization / denoising / inpainting) correct: their
input (grayscale / noisy / masked) and label (clean) are rendered at load time,
not stored on disk. For each sample the grid is:

    A  = sample["contexts"][0]["image"]    (support input)
    A' = sample["contexts"][0]["target"]   (support label / transformation)
    B  = sample["query"]                    (query input; B' left blank)

Context selection mirrors pipeline_2.py exactly (see ``select_context_csv``
below): easy -> easy_split[_<task>].csv; random -> non_random for
{segmentation, keypoint-detection, object-detection}, random otherwise.

Per-task synth settings and directory indices are hardcoded VIBE defaults
(``VIBE_TASK_DEFAULTS``) matching configs/pipeline_2_config.yaml. Tasks whose
input lives in a non-zero folder (style-transfer, object-removal) or whose GT
folder is not index 1 are dataset-specific -- override with --task-overrides.

Served with Qwen3-VL offline via vLLM. Pre-download weights on a login node
(compute nodes have no internet):

    HF_HOME=/path/to/hf_cache \
        hf download Qwen/Qwen3-VL-8B-Instruct   # `huggingface-cli` is deprecated
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

Standalone (one dataset):

    python prompt_generation/generate_analogist_prompts.py \
        --dataset-dir /path/to/dataset_2 \
        --tasks edge-detection,colorization,inpainting,denoising \
        --splits test --model Qwen/Qwen3-VL-8B-Instruct

pipeline.py integration: build one AnalogistPromptGenerator (loads vLLM once),
then call ``generator.annotate_dataset(dataset_dir, dataset_id, tasks, splits)``
inside the per-dataset loop.
"""
from __future__ import annotations

# --- import bootstrap -------------------------------------------------------
# These scripts live in prompt_generation/ but import siblings by bare name
# (``from generate_analogist_prompts import ...``) AND repo-root packages
# (``dataset_utils``, ``model_utils``). Put both directories on sys.path so
# ``python prompt_generation/generate_<x>_prompts.py`` works from any CWD, and
# so does ``python -m prompt_generation.generate_<x>_prompts``.
import sys as _sys
from pathlib import Path as _Path
for _p in (str(_Path(__file__).resolve().parent),
           str(_Path(__file__).resolve().parents[1])):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# ----------------------------------------------------------------------------

import argparse
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont


def _locked_merge_write(meta_path: Path, new_cols: "dict[str, dict[int, str]]") -> None:
    """Merge freshly generated columns into image_meta_data.csv, race-free.

    Several jobs may target the same dataset CSV concurrently (one per task).
    Reading the frame once at start-up and writing it back at the end loses any
    column a sibling job added in between (last-writer-wins). So at write time we
    take an exclusive lock, RE-READ the CSV from disk, apply only our own columns
    keyed by ``image_index``, and write atomically. Sibling columns survive.

    ``new_cols`` maps column name -> {image_index: caption}.
    """
    import fcntl

    meta_path = Path(meta_path)
    lock_path = meta_path.with_name(meta_path.name + ".lock")
    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            meta = pd.read_csv(meta_path)  # fresh: includes siblings' columns
            row_of = {int(ix): i for i, ix in enumerate(meta["image_index"].tolist())}
            for col, values in new_cols.items():
                if col not in meta.columns:
                    meta[col] = ""
                meta[col] = meta[col].astype("object")
                for image_index, cap in values.items():
                    r = row_of.get(int(image_index))
                    if r is not None:
                        meta.at[r, col] = cap
            _safe_write_meta(meta, meta_path)
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)


def _safe_write_meta(meta: "pd.DataFrame", meta_path: Path) -> None:
    """Write image_meta_data.csv defensively (these live in a shared tree).

    1. One-time backup of the untouched original -> ``<name>.pre_analogist.bak``.
    2. Atomic replace: write a temp file in the same dir, then ``os.replace`` it
       onto the target. A crash mid-write can never leave a truncated CSV — the
       file is always either the old or the new one, never a partial.
    """
    meta_path = Path(meta_path)
    bak = meta_path.with_name(meta_path.name + ".pre_analogist.bak")
    if not bak.exists():
        shutil.copy2(meta_path, bak)
    tmp = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
    meta.to_csv(tmp, index=False)
    os.replace(tmp, meta_path)  # atomic on the same filesystem

from dataset_utils.vicl.vicl_dataset import VicLDatasetFromCSV

# --------------------------------------------------------------------------- #
# Analogist's exact textual-prompting instruction (verbatim from
# models/analogist/Analogist/textual_prompting.py and analogist_wrapper.py).
# Sent as a single user message with the marked grid, no system prompt -- the
# same payload Analogist sends to GPT-4o -- for faithful comparison.
# --------------------------------------------------------------------------- #
ANALOGIST_PROMPT = (
    "Please help me with the image analogy task: take an image A and its "
    "transformation A', and provide any image B to produce an output B' that "
    "is analogous to A'. Or, more succinctly: A : A' :: B : B'. You should "
    "give me the most possible text prompt of image B' with no more than 5 words."
)

# --------------------------------------------------------------------------- #
# Hardcoded VIBE task defaults (match configs/pipeline_2_config.yaml).
# query_dir_idx = input folder; target_dir_idx = GT folder (ignored for online
# tasks whose target is rendered). Online tasks operate on the clean base folder.
# --------------------------------------------------------------------------- #
VIBE_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    # ---- online / synthetic ViCL tasks: input & target rendered from folder 0 ----
    "colorization": dict(query_dir_idx=0, target_dir_idx=0, label_ext=".png"),
    "denoising": dict(
        query_dir_idx=0, target_dir_idx=0, noise_type="gaussian", std=0.15,
        clip=True, same_std_for_context=True, return_noise=False,
    ),
    "inpainting": dict(
        query_dir_idx=0, target_dir_idx=0, inpaint_fill_value=0.0,
        proc_mask_kind="rectangle", same_context_mask=True, label_ext=".png",
    ),
    "flip": dict(query_dir_idx=0, target_dir_idx=0, flip_mode="horizontal"),
    "rotation": dict(query_dir_idx=0, target_dir_idx=0, angle=90),
    "zoom": dict(
        query_dir_idx=0, target_dir_idx=0, box_frac=0.4, marker_color=(255, 0, 0),
        marker_thickness_frac=0.0125, same_context_box=True, ctx_jitter=0.0,
        min_crop_px=32, min_crop_policy="warn",
    ),
    # ---- native dense tasks: GT read from a separate folder (default idx 1) ----
    "segmentation": dict(query_dir_idx=0, target_dir_idx=1, label_ext=".png", target_mode="rgb"),
    "edge-detection": dict(query_dir_idx=0, target_dir_idx=1, label_ext=".png"),
    "depth": dict(query_dir_idx=0, target_dir_idx=1, label_ext=".npy",
                  num_bins=256, depth_min=0.0, depth_max=10.0, invalid_value=-1.0),
    "object-detection": dict(query_dir_idx=0, target_dir_idx=1, label_ext=".png"),
    "keypoint-detection": dict(query_dir_idx=0, target_dir_idx=1, label_ext=".png"),
    # ---- restoration / style: input lives in a NON-zero folder (dataset-specific!) ----
    "style-transfer": dict(query_dir_idx=1, target_dir_idx=0, label_ext=".png"),
    "object-removal": dict(query_dir_idx=1, target_dir_idx=0, label_ext=".png"),
}

# Tasks whose "random"/non-easy context is the curated class-aligned set.
# Mirrors pipeline_2.py::_NON_RANDOM_TASKS.
_NON_RANDOM_TASKS = {"segmentation", "keypoint-detection", "object-detection"}


def _prompt_kind(use_arbitrary_context: bool) -> str:
    """Column kind for one context regime: easy | random."""
    return "easy" if use_arbitrary_context else "random"


# --------------------------------------------------------------------------- #
# Context-CSV selection (mirrors pipeline_2.py::_select_context_csv)
# --------------------------------------------------------------------------- #

def select_context_csv(dataset_root: Path, task: str, kind: str) -> Path | None:
    """Resolve the context CSV for one (task, kind). kind in {"easy", "random"}.

    easy -> easy_split_<task>.csv | easy_split.csv (arbitrary/CLIP-similar).
    random -> non_random_context_set.csv for _NON_RANDOM_TASKS, else
              random_context_set.csv (with the other as fallback).
    Returns None if no suitable CSV exists (caller skips this task/kind).
    """
    if kind == "easy":
        for name in (f"easy_split_{task}.csv", "easy_split.csv"):
            p = dataset_root / name
            if p.exists():
                return p
        return None

    prefer_non_random = task in _NON_RANDOM_TASKS
    preferred = dataset_root / ("non_random_context_set.csv" if prefer_non_random else "random_context_set.csv")
    fallback = dataset_root / ("random_context_set.csv" if prefer_non_random else "non_random_context_set.csv")
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    return None


# --------------------------------------------------------------------------- #
# pipeline_2-style config parsing -> prompt-generation "specs"
#
# Each (dataset, task) in a config becomes one spec that produces ONE column.
# The config's `use_arbitrary_context` decides the kind: True -> easy column,
# False -> random column. Dir indices, synth
# settings, and the style-transfer easy-CSV name are read from the config (NOT
# from VIBE_TASK_DEFAULTS), mirroring pipeline_2.py exactly.
# --------------------------------------------------------------------------- #

_DEPTH_TS_KEY = {"depth": "depth_estimation"}  # task_settings historical key


def _colkey(task: str, transfer_mode: str | None) -> str:
    """Column suffix. style-transfer is disambiguated by corruption so CDD's 11
    per-corruption configs (same root + task) do not collide on one column."""
    if task == "style-transfer" and transfer_mode and transfer_mode != "default":
        corr = transfer_mode.split("_to_")[0] if "_to_" in transfer_mode else transfer_mode
        return f"style-transfer_{corr}"
    return task


def _resolve_ctx_csv(root: Path, task: str, use_arb: bool, arb_csv: str | None) -> Path | None:
    """Mirror pipeline_2.py::_select_context_csv for one (task, mode)."""
    if use_arb:
        names = ([arb_csv] if arb_csv else []) + [f"easy_split_{task}.csv", "easy_split.csv"]
        for name in names:
            p = root / name
            if p.exists():
                return p
        return None
    return select_context_csv(root, task, "random")


def _overrides_from_cfg(task: str, t_cfg: dict, ts: dict) -> dict:
    """Map a config's per-task dir indices + task_settings to build_dataset kwargs."""
    o: dict = {}
    for k in ("query_dir_idx", "target_dir_idx"):
        if t_cfg.get(k) is not None:
            o[k] = t_cfg[k]
    for k in ("label_ext", "noise_type", "std", "clip", "same_std_for_context",
              "return_noise", "inpaint_fill_value", "same_context_mask",
              "num_bins", "depth_min", "depth_max", "invalid_value",
              "target_mode", "angle"):
        if k in ts:
            o[k] = ts[k]
    if task == "flip" and "mode" in ts:
        o["flip_mode"] = ts["mode"]
    pmk = ts.get("proc_mask_kind")
    if isinstance(pmk, (list, tuple)) and pmk:
        o["proc_mask_kind"] = pmk[0]
    elif pmk:
        o["proc_mask_kind"] = pmk
    return o


def specs_from_config(
    config_path: str | Path, column_prefix: str = "analogist_prompt",
) -> list[dict]:
    """Parse one pipeline_2-style YAML into a list of prompt-generation specs.

    ``column_prefix`` selects the family of columns the specs write. It is the
    only model-specific part of a spec -- context selection, dir indices and
    synth settings are identical for every text-conditioned baseline -- so
    ``generate_instamanip_prompts.py`` reuses this parser with
    ``column_prefix="instamanip_prompt"``.
    """
    import yaml
    cfg = yaml.safe_load(open(config_path))
    global_arb = bool((cfg.get("global_settings") or {}).get("use_arbitrary_context", False))
    task_settings = cfg.get("task_settings") or {}
    specs: list[dict] = []
    for dcfg in (cfg.get("datasets") or {}).values():
        root = Path(dcfg["root"])
        try:
            dataset_id = int(root.name.split("_")[-1])
        except ValueError:
            print(f"[{config_path}] cannot parse dataset_id from {root.name} -> skip")
            continue
        ds_splits = dcfg.get("splits")
        for task, t_cfg in (dcfg.get("tasks") or {}).items():
            t_cfg = t_cfg or {}
            ts = task_settings.get(_DEPTH_TS_KEY.get(task, task), {}) or {}
            use_arb = bool(t_cfg.get("use_arbitrary_context",
                                     ts.get("use_arbitrary_context", global_arb)))
            arb_csv = t_cfg.get("arbitrary_context_csv") or ts.get("arbitrary_context_csv")
            kind = _prompt_kind(use_arb)
            transfer_mode = ts.get("transfer_mode", "default")
            if task == "style-transfer" and use_arb and not arb_csv:
                corr = transfer_mode.split("_to_")[0] if "_to_" in transfer_mode else transfer_mode
                arb_csv = f"easy_split_{corr}.csv"
            csv_path = _resolve_ctx_csv(root, task, use_arb, arb_csv)
            if csv_path is None:
                print(f"[{root.name}] {task}/{kind}: no context CSV (arb_csv={arb_csv}) -> skip")
                continue
            splits = (t_cfg["splits"] if isinstance(t_cfg.get("splits"), list)
                      else ds_splits if isinstance(ds_splits, list) else [None])
            specs.append({
                "root": root, "dataset_id": dataset_id, "task": task, "kind": kind,
                "csv_path": csv_path, "splits": splits,
                "overrides": _overrides_from_cfg(task, t_cfg, ts),
                "column": f"{column_prefix}_{kind}_ctx1_{_colkey(task, transfer_mode)}",
                "meta_path": root / "image_meta_data.csv",
                "src": str(config_path),
            })
    return specs


# --------------------------------------------------------------------------- #
# VicLDatasetFromCSV construction from hardcoded defaults (maps to ctor kwargs)
# --------------------------------------------------------------------------- #

def build_dataset(
    dataset_root: Path,
    dataset_id: int,
    task: str,
    csv_path: Path,
    split: str | None,
    image_size: int,
    overrides: dict[str, Any] | None = None,
) -> VicLDatasetFromCSV:
    d = dict(VIBE_TASK_DEFAULTS.get(task, dict(query_dir_idx=0, target_dir_idx=1)))
    d.update(overrides or {})
    return VicLDatasetFromCSV(
        root=dataset_root,
        csv_path=csv_path,
        dataset_id=dataset_id,
        task=task,
        task_idx=str(d.get("target_dir_idx", 1)),
        query_dir_idx=d.get("query_dir_idx", 0),
        target_dir_idx=d.get("target_dir_idx", None),
        k_context=1,
        split_filter=split,
        image_size=image_size,
        inpaint_fill_value=float(d.get("inpaint_fill_value", 0.0)),
        proc_mask_kind=str(d.get("proc_mask_kind", "rectangle")),
        proc_mask_size_range=(0.25, 0.25),
        same_context_mask=bool(d.get("same_context_mask", True)),
        label_ext=str(d.get("label_ext", ".png")),
        class_names_csv=dataset_root / "class_names.csv",
        color_list_csv="./configs/color_list.csv",
        depth_num_bins=int(d.get("num_bins", 256)),
        depth_min=float(d.get("depth_min", 0.0)),
        depth_max=float(d.get("depth_max", 10.0)),
        depth_invalid_value=(None if d.get("invalid_value") is None else float(d["invalid_value"])),
        flip_mode=str(d.get("flip_mode", "horizontal")),
        denoise_noise_type=str(d.get("noise_type", "gaussian")),
        denoise_std=(None if d.get("std") is None else float(d["std"])),
        denoise_clip=bool(d.get("clip", True)),
        denoise_same_std_for_context=bool(d.get("same_std_for_context", True)),
        denoise_return_noise=bool(d.get("return_noise", False)),
        rotation_angle=int(d.get("angle", 90)),
        segmentation_target_mode=str(d.get("target_mode", "rgb")),
    )


# --------------------------------------------------------------------------- #
# Marked-grid construction (self-contained; no cv2 / arialbd.ttf dependency)
# --------------------------------------------------------------------------- #

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _add_mark(draw: ImageDraw.ImageDraw, text: str, xy, size: int) -> None:
    x, y = xy
    draw.rectangle([x, y, x + size, y + size], fill="black")
    draw.text((x + 2, y), text, font=_load_font(size), fill=(255, 255, 255))


def _add_arrow(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, width: int) -> None:
    color = (230, 0, 0)
    draw.line([(x0, y), (x1, y)], fill=color, width=width)
    head = max(4, width * 3)
    draw.polygon([(x1, y), (x1 - head, y - head // 2), (x1 - head, y + head // 2)], fill=color)


def _t2pil(t: torch.Tensor) -> Image.Image:
    """(3,H,W) float [0,1] tensor -> RGB PIL image."""
    arr = (t.detach().clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, "RGB")


def make_marked_grid(
    img_A: Image.Image, img_A_prime: Image.Image, img_B: Image.Image,
    grid_size: int = 256, p: int = 2, mark_size: int = 48,
) -> Image.Image:
    """2x2 marked grid [A|A'] / [B|B'] with B' left blank (black)."""
    proc = int(grid_size - p * 1.5)
    A = img_A.convert("RGB").resize((proc, proc))
    Ap = img_A_prime.convert("RGB").resize((proc, proc))
    B = img_B.convert("RGB").resize((proc, proc))

    canvas = Image.new("RGB", (grid_size * 2, grid_size * 2), (0, 0, 0))
    canvas.paste(A, (0 + p, 0 + p))
    canvas.paste(Ap, (grid_size + p - 1, 0 + p))
    canvas.paste(B, (0 + p, grid_size + p - 1))

    draw = ImageDraw.Draw(canvas)
    _add_mark(draw, "A", (0 + p, 0 + p), mark_size)
    _add_mark(draw, "A'", (grid_size + p - 1, 0 + p), mark_size)
    _add_mark(draw, "B", (0 + p, grid_size + p - 1), mark_size)
    _add_mark(draw, "B'", (grid_size + p - 1, grid_size + p - 1), mark_size)

    hl = int(grid_size / 10)
    w = max(2, int(grid_size / 64))
    _add_arrow(draw, grid_size - hl, grid_size + hl, grid_size // 2, w)              # A -> A'
    _add_arrow(draw, grid_size - hl, grid_size + hl, grid_size + grid_size // 2, w)  # B -> B'
    return canvas


# --------------------------------------------------------------------------- #
# Caption post-processing
# --------------------------------------------------------------------------- #

def clean_caption(text: str | None, max_words: int | None) -> str:
    if not text or not text.strip():
        return ""
    # Qwen3.5 is a reasoning model: strip any <think>...</think> block that slips
    # through even when thinking is disabled, then take the first real line.
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", " ", text, flags=re.IGNORECASE)
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    text = lines[-1].strip(" \t\"'`.,:;!?")  # answer follows any reasoning
    text = re.sub(r"\s+", " ", text).strip()
    if max_words and text:
        text = " ".join(text.split()[:max_words])
    return text


# --------------------------------------------------------------------------- #
# Prompt generator (loads vLLM once; reused across datasets/tasks)
# --------------------------------------------------------------------------- #

VLLM_SEED = 42


class AnalogistPromptGenerator:
    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        *,
        max_model_len: int = 8192,
        max_tokens: int = 64,
        temperature: float = 0.0,
        gpu_mem_util: float = 0.90,
        dtype: str = "bfloat16",
        image_size: int = 224,
        grid_size: int = 256,
        max_words: int = 5,
        enable_thinking: bool = False,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.image_size = image_size
        self.grid_size = grid_size
        self.max_words = max_words or None

        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        # Faithful to Analogist: single user message (text then image), no system
        # prompt -- same content payload it sends to GPT-4o.
        messages = [
            {"role": "user", "content": [{"type": "text", "text": ANALOGIST_PROMPT}, {"type": "image"}]},
        ]
        # Qwen3.5 is a reasoning model; disable thinking so we get a terse caption
        # instead of a <think> monologue (unknown kwargs are ignored by templates
        # that don't support them, so this is safe across model families).
        self.prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        self.llm = LLM(
            model=model, trust_remote_code=True, max_model_len=max_model_len,
            limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=gpu_mem_util, dtype=dtype,
            seed=VLLM_SEED,
        )
        self.sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=VLLM_SEED)

    # -- grid construction across (task, kind, split) --------------------- #
    def _collect_jobs(self, dataset_root: Path, dataset_id: int, tasks, splits, overrides):
        jobs: list[dict] = []  # {task, kind, image_index, grid}
        for task in tasks:
            for kind in ("easy", "random"):
                csv_path = select_context_csv(dataset_root, task, kind)
                if csv_path is None:
                    print(f"[{dataset_root.name}] {task}/{kind}: no context CSV -> skip")
                    continue
                for split in splits:
                    try:
                        ds = build_dataset(
                            dataset_root, dataset_id, task, csv_path, split,
                            self.image_size, overrides.get(task),
                        )
                    except Exception as e:  # misconfigured dir idx, missing GT folder, empty split
                        print(f"[{dataset_root.name}] {task}/{kind}/{split}: cannot build dataset ({e}) -> skip")
                        continue
                    n_ok = 0
                    for i in range(len(ds)):
                        try:
                            s = ds[i]
                        except Exception:
                            continue
                        ctx = s.get("contexts") or []
                        if not ctx:
                            continue
                        grid = make_marked_grid(
                            _t2pil(ctx[0]["image"]), _t2pil(ctx[0]["target"]),
                            _t2pil(s["query"]), grid_size=self.grid_size,
                        )
                        jobs.append({"task": task, "kind": kind,
                                     "image_index": int(s["query_index"]), "grid": grid})
                        n_ok += 1
                    print(f"[{dataset_root.name}] {task}/{kind}/{split or 'ALL'}: {n_ok} grids "
                          f"({csv_path.name})")
        return jobs

    # -- config-driven path (reuses existing pipeline_2-style YAMLs) ------- #
    def run_configs(self, config_paths: list[str], *, overwrite: bool = False) -> None:
        """Generate prompts for every (dataset, task) in the given configs.

        Each config's ``use_arbitrary_context`` selects the column: easy-split
        configs fill ``..._easy_ctx1_<task>``, standard configs fill the random one.
        Grids are batched across ALL configs so Qwen loads once per invocation.
        """
        import pandas as pd

        specs: list[dict] = []
        for cp in config_paths:
            specs.extend(specs_from_config(cp))
        if not specs:
            print("No specs parsed from configs -> nothing to do")
            return

        # Drop specs whose column already exists (unless overwriting).
        active: list[dict] = []
        for s in specs:
            if not overwrite and s["meta_path"].exists():
                cols = pd.read_csv(s["meta_path"], nrows=0).columns
                if s["column"] in cols:
                    print(f"[{s['root'].name}] {s['column']} present -> skip (use --overwrite)")
                    continue
            active.append(s)
        if not active:
            print("All requested columns already present -> nothing to do")
            return

        # Build grids for every active spec.
        jobs: list[tuple[int, int, Any]] = []  # (spec_idx, image_index, grid)
        for si, s in enumerate(active):
            n_ok = 0
            for split in s["splits"]:
                try:
                    ds = build_dataset(s["root"], s["dataset_id"], s["task"],
                                       s["csv_path"], split, self.image_size, s["overrides"])
                except Exception as e:
                    print(f"[{s['root'].name}] {s['task']}/{s['kind']}/{split}: build failed ({e}) -> skip")
                    continue
                for i in range(len(ds)):
                    try:
                        sm = ds[i]
                        ctx = sm.get("contexts") or []
                        if not ctx:
                            continue
                        grid = make_marked_grid(_t2pil(ctx[0]["image"]), _t2pil(ctx[0]["target"]),
                                                _t2pil(sm["query"]), grid_size=self.grid_size)
                    except Exception:
                        continue
                    jobs.append((si, int(sm["query_index"]), grid))
                    n_ok += 1
            print(f"[{s['root'].name}] {s['column']}: {n_ok} grids ({s['csv_path'].name})")

        if not jobs:
            print("No grids built -> nothing written")
            return

        inputs = [{"prompt": self.prompt_text, "multi_modal_data": {"image": g}} for _, _, g in jobs]
        outputs = self.llm.generate(inputs, self.sampling)
        caps = [clean_caption(o.outputs[0].text, self.max_words) for o in outputs]

        # Write, grouped by meta CSV so each file is loaded/saved exactly once.
        by_meta: dict[Path, list[tuple[str, int, str]]] = {}
        for (si, ix, _), cap in zip(jobs, caps):
            by_meta.setdefault(active[si]["meta_path"], []).append((active[si]["column"], ix, cap))
        for meta_path, items in by_meta.items():
            new_cols: "dict[str, dict[int, str]]" = {}
            for col, ix, cap in items:
                new_cols.setdefault(col, {})[int(ix)] = cap
            # Locked re-read + merge: safe against concurrent writers on this CSV.
            _locked_merge_write(meta_path, new_cols)
            print(f"[{meta_path.parent.name}] wrote {sorted({c for c, _, _ in items})} -> {meta_path}")

    def annotate_dataset(
        self,
        dataset_dir: str | Path,
        dataset_id: int,
        tasks: list[str],
        splits: list[str] | None = None,
        *,
        overrides: dict[str, dict] | None = None,
        overwrite: bool = False,
    ) -> Path | None:
        """Add analogist_prompt_{easy,random}_ctx1_<task> columns to this dataset's CSV."""
        dataset_root = Path(dataset_dir)
        meta_path = dataset_root / "image_meta_data.csv"
        if not meta_path.exists():
            print(f"[{dataset_root.name}] image_meta_data.csv missing -> skip")
            return None
        splits = splits or [None]
        overrides = overrides or {}

        meta = pd.read_csv(meta_path)
        if "image_index" not in meta.columns:
            raise ValueError(f"{meta_path} has no 'image_index' column")

        # Skip tasks already fully present unless overwriting.
        todo = []
        for t in tasks:
            cols = (f"analogist_prompt_easy_ctx1_{t}", f"analogist_prompt_random_ctx1_{t}")
            if overwrite or not all(c in meta.columns for c in cols):
                todo.append(t)
        if not todo:
            print(f"[{dataset_root.name}] all requested task columns present -> skip (use overwrite)")
            return meta_path

        jobs = self._collect_jobs(dataset_root, dataset_id, todo, splits, overrides)
        if not jobs:
            print(f"[{dataset_root.name}] no grids built -> nothing written")
            return meta_path

        inputs = [{"prompt": self.prompt_text, "multi_modal_data": {"image": j["grid"]}} for j in jobs]
        outputs = self.llm.generate(inputs, self.sampling)
        captions = [clean_caption(o.outputs[0].text, self.max_words) for o in outputs]

        new_cols: "dict[str, dict[int, str]]" = {}
        for t in todo:
            for kind in ("easy", "random"):
                new_cols.setdefault(f"analogist_prompt_{kind}_ctx1_{t}", {})
        for job, cap in zip(jobs, captions):
            col = f"analogist_prompt_{job['kind']}_ctx1_{job['task']}"
            new_cols.setdefault(col, {})[int(job["image_index"])] = cap

        # Re-reads under an exclusive lock so concurrent per-task jobs on the same
        # dataset CSV cannot clobber each other's columns.
        _locked_merge_write(meta_path, new_cols)
        print(f"[{dataset_root.name}] wrote analogist prompt columns for {todo} -> {meta_path}")
        return meta_path


# --------------------------------------------------------------------------- #
# Standalone CLI
# --------------------------------------------------------------------------- #

def _detect_dataset_id(dataset_dir: Path) -> int:
    ids = {int(m.group(1)) for d in dataset_dir.iterdir()
           if d.is_dir() and (m := re.match(r"^images_(\d+)_\d+$", d.name))}
    if len(ids) != 1:
        raise RuntimeError(f"Cannot detect dataset_id in {dataset_dir} (found {sorted(ids)}); pass --dataset-id")
    return ids.pop()


def _parse_overrides(spec: str | None) -> dict[str, dict]:
    """--task-overrides 'style-transfer:query_dir_idx=1,target_dir_idx=0;depth:target_dir_idx=2'"""
    out: dict[str, dict] = {}
    if not spec:
        return out
    for block in spec.split(";"):
        block = block.strip()
        if not block or ":" not in block:
            continue
        task, kvs = block.split(":", 1)
        d: dict[str, Any] = {}
        for kv in kvs.split(","):
            if "=" not in kv:
                continue
            k, v = (x.strip() for x in kv.split("=", 1))
            d[k] = int(v) if v.lstrip("-").isdigit() else v
        out[task.strip()] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=None,
                    help="one or more pipeline_2-style YAMLs (e.g. configs/01-shot/*.yaml). "
                         "Drives datasets/tasks/context from the config; "
                         "use_arbitrary_context=True fills the easy column, False fills the random one. "
                         "When set, --dataset-dir/--tasks/--splits are ignored.")
    ap.add_argument("--dataset-dir", help="[non-config mode] dataset_N/ root (has image_meta_data.csv + images_*)")
    ap.add_argument("--tasks", help="[non-config mode] comma-separated task names")
    ap.add_argument("--splits", default="test", help="[non-config mode] comma-separated splits, or 'all'")
    ap.add_argument("--dataset-id", type=int, default=None)
    ap.add_argument("--task-overrides", default=None, help="per-task dir-idx overrides; see module docstring")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--grid-size", type=int, default=256)
    ap.add_argument("--max-words", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true")
    # vLLM / model
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="keep Qwen3.5 reasoning on (default off for terse captions)")
    args = ap.parse_args()
    if not args.config and not (args.dataset_dir and args.tasks):
        ap.error("provide either --config <yaml...> or both --dataset-dir and --tasks")

    gen = AnalogistPromptGenerator(
        model=args.model, max_model_len=args.max_model_len, max_tokens=args.max_tokens,
        temperature=args.temperature, gpu_mem_util=args.gpu_mem_util, dtype=args.dtype,
        image_size=args.image_size, grid_size=args.grid_size, max_words=args.max_words,
        enable_thinking=args.enable_thinking,
    )

    if args.config:
        gen.run_configs(args.config, overwrite=args.overwrite)
        return

    dataset_dir = Path(args.dataset_dir)
    dataset_id = args.dataset_id if args.dataset_id is not None else _detect_dataset_id(dataset_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    splits = [None] if args.splits.lower() == "all" else [s.strip() for s in args.splits.split(",") if s.strip()]
    gen.annotate_dataset(
        dataset_dir, dataset_id, tasks, splits,
        overrides=_parse_overrides(args.task_overrides), overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
