#!/usr/bin/env python
"""Generate IMProv-style grid captions for VIBE ``image_meta_data.csv``.

For every sample and every task a dataset runs, this adds task-suffixed columns
(context size = 1) to that dataset's ``image_meta_data.csv``:

    improv_prompt_<kind>_ctx1_<task>     (kind = easy / random)

each holding IMProv's own caption form

    Left - input image, right - <Phrase>.

where ``<Phrase>`` is extracted by Qwen3-VL (offline, vLLM) from the exemplar
before/after pair alone -- the query is never shown. IMProv is text-conditioned
on the GRID's columns, not on one tile, so only the right-hand phrase varies per
sample; this script assembles the sentence around it.

Context-CSV selection, ``VicLDatasetFromCSV`` construction, config parsing and
locked CSV merges are imported directly from ``generate_analogist_prompts.py``
-- so the support pair captioned here is the exact one the Analogist columns and
the inference runs see.

    python prompt_generation/generate_improv_prompts.py --config configs/01-shot/SUIM_*.yaml --kinds easy

pipeline_2 routes IMProv to ``improv_prompt`` by default (overridable via
``models.IMPROV.prompt_column_prefix`` or ``--prompt_column_prefix``).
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
import re
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

from generate_analogist_prompts import (
    VLLM_SEED,
    _add_arrow,
    _add_mark,
    _detect_dataset_id,
    _locked_merge_write,
    _parse_overrides,
    _t2pil,
    build_dataset,
    select_context_csv,
    specs_from_config,
)

IMPROV_COLUMN_PREFIX = "improv_prompt"
PROMPT_KINDS = ("easy", "random")


# --------------------------------------------------------------------------- #
# IMProv caption-completion prompt.
#
# IMProv's text slot is neither Analogist's B'-caption nor an IP2P instruction:
# the model was trained on figure captions, and every prompt in the released
# code is one fixed sentence about the GRID's columns, not about one tile --
#
#   "Left - input image, right - Black and white foreground background
#    segmentation of {class_name}."
#   (models/improv/IMProv/improv/modeling/meta_arch/utils.py, demo/demo.py)
#
# and VIBE's grid is laid out the same way (model_utils/improv_utils/
# improv_wrapper.py): inputs in the left column, outputs in the right. So the
# left half of that sentence is a CONSTANT and only the right-hand noun phrase
# is per-sample. This family therefore asks the VLM for that phrase alone and
# assembles the canonical sentence around it (``build_improv_prompt``), which
# is what keeps the column inside the model's training distribution no matter
# how chatty the generation was.
#
# NO TASK LEAKAGE. The prompt names no task, no technique and no image property
# -- the words colour, texture, blur, sharpness, depth, segmentation, edge and
# style appear nowhere in it, not even as examples. One template runs over every
# VIBE task, so any such word is a hint the VLM pattern-matches instead of
# reading the pair: it has to work the transformation out from the before/after
# images on its own. The only thing it is told is the DIRECTION (which image is
# the input) and the output FORMAT (the caption its phrase completes) -- the
# first is visible in the pair anyway and the second is not information about
# the task.
#
# Upstream's phrase ends in "of {class_name}", i.e. it names the QUERY's class.
# That cannot be reproduced here: the phrase is extracted from the support pair,
# whose content differs from the query's by construction, so naming the
# exemplar's content would push exemplar content into the query's text slot.
# Hence the transferability rule -- the phrase must still read correctly when
# the input is a different picture. The one back-reference allowed is "the
# input image", because the caption's left half already names it.
#
# The one-line, no-period requirement is load-bearing: clean_right_phrase keeps
# only the last non-empty line, and build_improv_prompt supplies the period.
# --------------------------------------------------------------------------- #
IMPROV_CAPTION_PREFIX = "Left - input image, right - "

_IMPROV_PREAMBLE_TWO = (
    "You are shown two images. The first is an input image; the second was "
    "produced from it by one operation. Work out what that operation produces, "
    "then describe what kind of image the second one is."
)

_IMPROV_PREAMBLE_GRID = (
    "This picture places two images side by side. The one marked \"left\" is an "
    "input image; the one marked \"right\" was produced from it by one "
    "operation. Work out what that operation produces, then describe what kind "
    "of image the right one is."
)

_IMPROV_BODY = (
    "\n\nYour answer completes this caption of the pair:\n\n"
    "    Left - input image, right - <your answer>\n\n"
    "So the answer names the produced image the way a caption would: what kind "
    "of image it is, and how it stands to the input.\n\n"
    "Rules for the answer:\n"
    "- A single noun phrase of at most {max_words} words -- not a sentence and "
    "not an instruction.\n"
    "- Plain words. Do not open with \"an image of\" or \"a picture showing\".\n"
    "- It must hold for any pair produced by that same operation, so that it "
    "still reads correctly when the input is a different picture: do not "
    "describe this particular scene and do not name the particular things in "
    "it.\n"
    "- Name kinds of things only as far as the description needs them.\n"
    "- You may call the input \"the input image\" -- the caption already calls "
    "it that. Do not point at the panels you were shown in any other way: no "
    "\"first\", \"second\", \"the other image\", an example, a reference, a rule "
    "or a pattern.\n"
    "- If more than one operation could explain the difference, give the most "
    "evident one.\n\n"
    "Output the phrase only, on one line, with no quotes, no final period and "
    "no explanation."
)

IMPROV_PROMPT_TWO = _IMPROV_PREAMBLE_TWO + _IMPROV_BODY
IMPROV_PROMPT_GRID = _IMPROV_PREAMBLE_GRID + _IMPROV_BODY


# --------------------------------------------------------------------------- #
# Side-by-side pair rendering (``--pair-mode grid``)
# --------------------------------------------------------------------------- #

def make_pair_grid(
    img_before: Image.Image,
    img_after: Image.Image,
    grid_size: int = 256,
    p: int = 2,
    mark_size: int = 48,
    labels: "tuple[str, str]" = ("left", "right"),
) -> Image.Image:
    """1x2 marked strip [left -> right] (``--pair-mode grid``).

    Deliberately NOT Analogist's 2x2 grid: there is no B' quadrant to inpaint
    here, and showing the query would invite the caption to describe it.
    """
    proc = int(grid_size - p * 1.5)
    before = img_before.convert("RGB").resize((proc, proc))
    after = img_after.convert("RGB").resize((proc, proc))

    canvas = Image.new("RGB", (grid_size * 2, grid_size), (0, 0, 0))
    canvas.paste(before, (0 + p, 0 + p))
    canvas.paste(after, (grid_size + p - 1, 0 + p))

    draw = ImageDraw.Draw(canvas)
    _add_mark(draw, labels[0], (0 + p, 0 + p), mark_size)
    _add_mark(draw, labels[1], (grid_size + p - 1, 0 + p), mark_size)

    hl = int(grid_size / 10)
    w = max(2, int(grid_size / 64))
    _add_arrow(draw, grid_size - hl, grid_size + hl, grid_size // 2, w)
    return canvas


# --------------------------------------------------------------------------- #
# IMProv caption assembly & post-processing
# --------------------------------------------------------------------------- #

# Preambles a VLM likes to prepend even when told not to.
_LEAD_RE = re.compile(
    r"^\s*(the\s+)?(image\s+manipulation\s+)?(instruction|answer|edit|prompt)\s*"
    r"(is|would\s+be|:)?\s*[:\-]?\s*",
    flags=re.IGNORECASE,
)

# An echoed caption ("Left - input image, right - X") or a restatement ("The
# right image is X"). Only fires when one of those openers is actually present
# -- the trailing bits are optional, the opener is not -- so a phrase that
# merely starts with a word like "Rightmost" is left alone (\b).
_IMPROV_ECHO_RE = re.compile(
    r"^\s*(left\s*[-–—:]\s*(the\s+)?input\s+image\s*[,;]?\s*)?"
    r"(right|the\s+(right|second|produced|output)\s+image)\b\s*"
    r"(is|would\s+be|shows|contains)?\s*[-–—:,]?\s*",
    flags=re.IGNORECASE,
)


def clean_instruction(text: str | None, max_words: int | None) -> str:
    """Normalise one raw VLM generation (strip <think>, preambles, quotes)."""
    if not text or not text.strip():
        return ""
    # Qwen3-VL/3.5 can emit a reasoning block even with thinking disabled.
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", " ", text, flags=re.IGNORECASE)
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    out = lines[-1].strip()                 # the answer follows any reasoning
    out = _LEAD_RE.sub("", out)
    out = out.strip(" \t\"'`*.,:;!?")       # stray quotes/markdown/punctuation
    out = re.sub(r"\s+", " ", out).strip()
    if max_words and out:
        out = " ".join(out.split()[:max_words])
    return out.strip(" \t\"'`.,:;")


def clean_right_phrase(text: str | None, max_words: int | None) -> str:
    """Normalise one generation into the right-hand half of IMProv's caption.

    ``clean_instruction`` does the family-independent work (strip a ``<think>``
    block, take the answer line, drop quotes/markdown/trailing punctuation,
    collapse whitespace); the word cap is applied here instead, AFTER an echoed
    caption prefix is removed, so "Left - input image, right - ..." does not eat
    the budget the phrase itself needs. The first letter is capitalised to match
    upstream's "right - Black and white foreground ...".
    """
    out = clean_instruction(text, None)
    if not out:
        return ""
    out = _IMPROV_ECHO_RE.sub("", out, count=1)
    out = out.strip(" \t\"'`*.,:;-–—")
    if max_words and out:
        out = " ".join(out.split()[:max_words])
    out = out.strip(" \t\"'`.,:;")
    return (out[0].upper() + out[1:]) if out else ""


def build_improv_prompt(phrase: str) -> str:
    """Assemble ``Left - input image, right - <phrase>.`` (IMProv's own form).

    Empty phrase -> empty cell, which ``_load_analogist_prompts`` turns into
    ``None`` and the wrapper treats as "no prompt" (its own default) rather than
    feeding the model a bare, content-free caption stub.
    """
    if not phrase:
        return ""
    return f"{IMPROV_CAPTION_PREFIX}{phrase}."


# --------------------------------------------------------------------------- #
# Prompt generator
# --------------------------------------------------------------------------- #

class ImprovPromptGenerator:
    """Qwen3-VL caption-phrase extractor for the ``improv_prompt_*`` columns."""

    FAMILY_COLUMN_PREFIX: "dict[str, str]" = {"improv": IMPROV_COLUMN_PREFIX}
    GRID_LABELS: "tuple[str, str]" = ("left", "right")

    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        *,
        max_model_len: int = 8192,
        max_tokens: int = 64,
        temperature: float = 0.0,
        gpu_mem_util: float = 0.90,
        dtype: str = "bfloat16",
        image_size: int = 112,
        grid_size: int = 256,
        max_words: int = 15,
        pair_mode: str = "two",
        enable_thinking: bool = False,
        prompt_family: str = "improv",
        kinds: "tuple[str, ...] | None" = None,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        families = tuple(self.FAMILY_COLUMN_PREFIX)
        if prompt_family not in families:
            raise ValueError(f"prompt_family must be one of {families}, "
                             f"got {prompt_family!r}")
        self.prompt_family = prompt_family
        self.column_prefix = self.FAMILY_COLUMN_PREFIX[prompt_family]
        if pair_mode not in ("two", "grid"):
            raise ValueError(f"pair_mode must be 'two' or 'grid', got {pair_mode!r}")
        if kinds is not None:
            bad = [k for k in kinds if k not in PROMPT_KINDS]
            if bad:
                raise ValueError(f"unknown kind(s) {bad}; valid: {PROMPT_KINDS}")
            if not kinds:
                raise ValueError("kinds must be non-empty when given")
        self.kinds = tuple(kinds) if kinds else None
        if max_words and max_tokens < 2 * int(max_words):
            raise ValueError(
                f"max_tokens={max_tokens} is too small for max_words={max_words}: "
                f"generation would truncate mid-phrase. Use max_tokens >= {2 * int(max_words)}.")
        self.image_size = image_size
        self.grid_size = grid_size
        self.max_words = max_words or None
        self.pair_mode = pair_mode
        self.n_images = 1 if pair_mode == "grid" else 2

        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        instruction_text = self._template().format(max_words=max_words)
        content: list[dict] = [{"type": "text", "text": instruction_text}]
        content += [{"type": "image"} for _ in range(self.n_images)]
        self.prompt_text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        self.llm = LLM(
            model=model, trust_remote_code=True, max_model_len=max_model_len,
            limit_mm_per_prompt={"image": self.n_images},
            gpu_memory_utilization=gpu_mem_util, dtype=dtype,
            seed=VLLM_SEED,
        )
        self.sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=VLLM_SEED)

    def _template(self) -> str:
        return IMPROV_PROMPT_GRID if self.pair_mode == "grid" else IMPROV_PROMPT_TWO

    def _payload(self, sample: dict) -> Any:
        ctx = sample["contexts"][0]
        before, after = _t2pil(ctx["image"]), _t2pil(ctx["target"])
        g = self.grid_size
        if self.pair_mode == "grid":
            return make_pair_grid(before, after, grid_size=g, labels=self.GRID_LABELS)
        return [before.resize((g, g)), after.resize((g, g))]

    def _kinds_to_run(self) -> "tuple[str, ...]":
        return self.kinds if self.kinds is not None else PROMPT_KINDS

    def _llm_input(self, payload: Any) -> dict:
        return {"prompt": self.prompt_text, "multi_modal_data": {"image": payload}}

    def _postprocess(self, raw: str) -> str:
        """Store the assembled caption: the left half is a constant
        (IMPROV_CAPTION_PREFIX), only the phrase comes from the VLM."""
        return build_improv_prompt(clean_right_phrase(raw, self.max_words))

    def _generate(self, payloads: list[Any]) -> list[str]:
        outputs = self.llm.generate([self._llm_input(p) for p in payloads], self.sampling)
        return [self._postprocess(o.outputs[0].text) for o in outputs]

    # -- config-driven path (reuses existing pipeline_2-style YAMLs) ------ #
    def run_configs(self, config_paths: list[str], *, overwrite: bool = False) -> None:
        """Generate IMProv captions for every (dataset, task) in the given configs."""
        specs: list[dict] = []
        for cp in config_paths:
            specs.extend(specs_from_config(cp, column_prefix=self.column_prefix))
        if self.kinds is not None:
            n_all = len(specs)
            specs = [sp for sp in specs if sp["kind"] in self.kinds]
            print(f"kinds={list(self.kinds)}: kept {len(specs)}/{n_all} specs")
        if not specs:
            print("No specs parsed from configs -> nothing to do")
            return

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

        jobs: list[tuple[int, int, Any]] = []  # (spec_idx, image_index, payload)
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
                        if not (sm.get("contexts") or []):
                            continue
                        payload = self._payload(sm)
                    except Exception:
                        continue
                    jobs.append((si, int(sm["query_index"]), payload))
                    n_ok += 1
            print(f"[{s['root'].name}] {s['column']}: {n_ok} pairs ({s['csv_path'].name})")

        if not jobs:
            print("No pairs built -> nothing written")
            return

        captions = self._generate([p for _, _, p in jobs])

        by_meta: dict[Path, list[tuple[str, int, str]]] = {}
        for (si, ix, _), txt in zip(jobs, captions):
            by_meta.setdefault(active[si]["meta_path"], []).append((active[si]["column"], ix, txt))
        for meta_path, items in by_meta.items():
            new_cols: "dict[str, dict[int, str]]" = {}
            for col, ix, txt in items:
                new_cols.setdefault(col, {})[int(ix)] = txt
            _locked_merge_write(meta_path, new_cols)
            print(f"[{meta_path.parent.name}] wrote {sorted({c for c, _, _ in items})} -> {meta_path}")

    # -- non-config path (VIBE_TASK_DEFAULTS) ----------------------------- #
    def _collect_jobs(self, dataset_root: Path, dataset_id: int, tasks, splits, overrides):
        jobs: list[dict] = []  # {task, kind, image_index, payload}
        for task in tasks:
            for kind in self._kinds_to_run():
                csv_path = select_context_csv(dataset_root, task, kind)
                if csv_path is None:
                    print(f"[{dataset_root.name}] {task}/{kind}: no context CSV -> skip")
                    continue
                for split in splits:
                    try:
                        ds = build_dataset(dataset_root, dataset_id, task, csv_path, split,
                                           self.image_size, overrides.get(task))
                    except Exception as e:
                        print(f"[{dataset_root.name}] {task}/{kind}/{split}: cannot build dataset ({e}) -> skip")
                        continue
                    n_ok = 0
                    for i in range(len(ds)):
                        try:
                            s = ds[i]
                            if not (s.get("contexts") or []):
                                continue
                            payload = self._payload(s)
                        except Exception:
                            continue
                        jobs.append({"task": task, "kind": kind,
                                     "image_index": int(s["query_index"]), "payload": payload})
                        n_ok += 1
                    print(f"[{dataset_root.name}] {task}/{kind}/{split or 'ALL'}: {n_ok} pairs "
                          f"({csv_path.name})")
        return jobs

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
        """Add ``improv_prompt_<kind>_ctx1_<task>`` columns to this CSV."""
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

        todo = []
        for t in tasks:
            cols = tuple(f"{self.column_prefix}_{k}_ctx1_{t}"
                         for k in self._kinds_to_run())
            if overwrite or not cols or not all(c in meta.columns for c in cols):
                todo.append(t)
        if not todo:
            print(f"[{dataset_root.name}] all requested task columns present -> skip (use overwrite)")
            return meta_path

        jobs = self._collect_jobs(dataset_root, dataset_id, todo, splits, overrides)
        if not jobs:
            print(f"[{dataset_root.name}] no pairs built -> nothing written")
            return meta_path

        captions = self._generate([j["payload"] for j in jobs])

        new_cols: "dict[str, dict[int, str]]" = {}
        for t in todo:
            for kind in self._kinds_to_run():
                new_cols.setdefault(f"{self.column_prefix}_{kind}_ctx1_{t}", {})
        for job, txt in zip(jobs, captions):
            col = f"{self.column_prefix}_{job['kind']}_ctx1_{job['task']}"
            new_cols.setdefault(col, {})[int(job["image_index"])] = txt

        _locked_merge_write(meta_path, new_cols)
        print(f"[{dataset_root.name}] wrote {self.column_prefix} columns for {todo} "
              f"-> {meta_path}")
        return meta_path


# --------------------------------------------------------------------------- #
# Standalone CLI
# --------------------------------------------------------------------------- #

# IMProv renders the 2x2 grid at 224 px, i.e. 111 px per tile
# (model_utils/improv_utils/improv_wrapper.py::TILE_SIDE), so 112 is the
# detail ceiling the model actually gets -- captioning a 512 px pair would
# describe detail IMProv is never given. grid_size only upscales for the
# VLM's own viewing. 15 words is upstream's register ("Black and white
# foreground background segmentation of airplane" is 8).
IMPROV_DEFAULTS = dict(image_size=112, grid_size=256, max_words=15,
                       max_tokens=64, pair_mode="two")


def add_generation_args(
    ap: argparse.ArgumentParser,
    *,
    max_words_help: str,
    pair_modes: "tuple[str, ...]",
    pair_mode_help: str,
) -> None:
    ap.add_argument("--config", nargs="+", default=None,
                    help="one or more pipeline_2-style YAMLs (e.g. configs/01-shot/*.yaml). "
                         "Drives datasets/tasks/context from the config; "
                         "each config fills the column matching its own use_arbitrary_context. "
                         "When set, --dataset-dir/--tasks/--splits are ignored.")
    ap.add_argument("--dataset-dir", help="[non-config mode] dataset_N/ root (has image_meta_data.csv + images_*)")
    ap.add_argument("--tasks", help="[non-config mode] comma-separated task names")
    ap.add_argument("--splits", default="test", help="[non-config mode] comma-separated splits, or 'all'")
    ap.add_argument("--dataset-id", type=int, default=None)
    ap.add_argument("--task-overrides", default=None,
                    help="per-task dir-idx overrides, e.g. "
                         "'style-transfer:query_dir_idx=1,target_dir_idx=0'")
    ap.add_argument("--kinds", default=None,
                    help="comma-separated context regimes to fill "
                         f"({'/'.join(PROMPT_KINDS)}); default: all. Use "
                         "'easy' to fill only the easy-split column.")
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--grid-size", type=int, default=None)
    ap.add_argument("--max-words", type=int, default=None, help=max_words_help)
    ap.add_argument("--pair-mode", choices=pair_modes, default=None, help=pair_mode_help)
    ap.add_argument("--overwrite", action="store_true")
    # vLLM / model
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="keep Qwen reasoning on (default off for terse captions)")


def resolve_family_defaults(args: argparse.Namespace, fam: dict, label: str) -> dict:
    """Generator kwargs from the CLI, unset size/length flags taken from ``fam``."""
    pick = lambda k: getattr(args, k) if getattr(args, k) is not None else fam[k]  # noqa: E731
    kinds = (tuple(k.strip() for k in args.kinds.split(",") if k.strip())
             if args.kinds else None)
    kw = dict(
        model=args.model, max_model_len=args.max_model_len,
        max_tokens=pick("max_tokens"), temperature=args.temperature,
        gpu_mem_util=args.gpu_mem_util, dtype=args.dtype,
        image_size=pick("image_size"), grid_size=pick("grid_size"),
        max_words=pick("max_words"), pair_mode=pick("pair_mode"),
        enable_thinking=args.enable_thinking, kinds=kinds,
    )
    print(f"[{label}] pair_mode={kw['pair_mode']} image_size={kw['image_size']} "
          f"grid_size={kw['grid_size']} max_words={kw['max_words']} "
          f"max_tokens={kw['max_tokens']} kinds={list(kinds) if kinds else 'all'}")
    return kw


def run_generator(gen: ImprovPromptGenerator, args: argparse.Namespace) -> None:
    """Dispatch to the config-driven or the single-dataset path."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_generation_args(
        ap,
        max_words_help="word cap on the caption phrase (default 15; upstream's is 8)",
        pair_modes=("two", "grid"),
        pair_mode_help="'two': input/output as two images; 'grid': one "
                       "side-by-side canvas marked left/right",
    )
    args = ap.parse_args()
    if not args.config and not (args.dataset_dir and args.tasks):
        ap.error("provide either --config <yaml...> or both --dataset-dir and --tasks")

    gen = ImprovPromptGenerator(**resolve_family_defaults(args, IMPROV_DEFAULTS, "improv"))
    run_generator(gen, args)


if __name__ == "__main__":
    main()
