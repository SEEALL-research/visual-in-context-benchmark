"""
run_clip_similarity.py
======================
Compute pairwise CLIP-embedding cosine similarity across all dataset-task
combinations found under the processed VICLBench root.

Required packages (use the LVM conda environment, which ships all of these):
  - torch >= 2.0
  - transformers >= 4.31  (for CLIP via HuggingFace)
  - numpy
  - Pillow (PIL)
  - tqdm
  - matplotlib  (optional – only needed for the heatmap)

Input / output convention
-------------------------
pipeline.py creates one ``dataset_{D}/`` folder per dataset and one
``images_{D}_{T}/`` sub-folder per task.  The convention used here is:

  * T = 0  →  always the QUERY / INPUT image folder
                files: image_{D}_0_{S}.png
  * T ≥ 1  →  TASK OUTPUT folder for the T-th task
                files: image_{D}_{T}_{S}.png   (PNG/JPG/WebP for most tasks)
                       image_{D}_{T}_{S}.npy   (depth maps)
                       image_{D}_{T}_{S}_valid.npy  (validity masks, excluded)

A (D, T) pair with T ≥ 1 is the unit of comparison.  The CLIP embedding for
sample S is:

    embed[S] = L2_normalize( concat( clip(input_{D,0,S}), clip(output_{D,T,S}) ) )

where clip(·) is the 512-dim CLIP ViT-B/32 image encoder.

Online tasks
------------
If a dataset's only image folder is T = 0 (no T ≥ 1 with image files), it is
an *online task*: input and output must be rendered programmatically via
VicLDatasetFromCSV.  The task type is inferred from image_meta_data.csv
column names:
  "present_classes"  → segmentation  (needs T ≥ 1, will be skipped)
  "present_keypoints"→ keypoint-detection (needs T ≥ 1, skipped)
  "max_overlap"      → object-detection  (needs T ≥ 1, skipped)
  otherwise          → colorization  (self-supervised; can render from T = 0)

Rendered online samples are cached under:
  <dataset_dir>/images_{D}_0_online_<task>/rendered/

Run
---
  python scripts/run_clip_similarity.py [--root_dir DIR] [--batch_size N] ...

See --help for full CLI.
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import os
import sys
import csv
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch
from PIL import Image
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

try:
    from transformers import CLIPProcessor, CLIPModel
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# ---------------------------------------------------------------------------
# Project – VicLDatasetFromCSV (for online task rendering)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from dataset_utils.vicl.vicl_dataset import VicLDatasetFromCSV
    from dataset_utils.vicl.tasks.labels import mask_to_rgb
    from dataset_utils.vicl.tasks.palettes import hash_palette, load_color_list_csv, select_spread_colors
    from dataset_utils.vicl.tasks.depth import (
        get_turbo_lut,
        depth_raw_to_bins,
        bins_to_turbo_rgb,
    )
    HAS_VICL = True
except ImportError:
    HAS_VICL = False
    warnings.warn(
        "dataset_utils.vicl.vicl_dataset could not be imported. "
        "Online task rendering and vicl_segmentation/vicl_depth rendering will be disabled."
    )

# ---------------------------------------------------------------------------
# Image extensions considered as "image files" (not depth data)
# ---------------------------------------------------------------------------
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
DEPTH_EXTS = {".npy", ".npz"}

# ---------------------------------------------------------------------------
# Human-readable dataset names (used in heatmap labels)
# ---------------------------------------------------------------------------
DATASET_NAMES: Dict[int, str] = {
    0:  "NYU_DEPTH_V2",
    1:  "ATLANTIS",
    2:  "DME_DUKE_SEG",
    3:  "DME_DUKE_EDGE",
    4:  "CDD",
    5:  "SUIM",
    6:  "CALTECH_BIRDS",
    7:  "IXI_AXIAL",
    8:  "IXI_SAGITTAL",
    9:  "IXI_CORONAL",
    10: "LLVIP",
    11: "DRAM_LABELED",
    12: "DRAM_UNLABELED",
    13: "RORD_MINI_SEG",
    14: "RORD_MINI_OBJ_REMOVAL",
    15: "DEEP_CRACK",
    16: "SQUID",
    17: "AP_10K",
    18: "OPEN_THERMAL_POSE",
    19: "SEA_THRU",
}

# ---------------------------------------------------------------------------
# Combos that contain image files but must NOT be treated as vicl_segmentation,
# even if the dataset's image_meta_data.csv has a 'present_classes' column.
# Keys: (dataset_idx, target_dir_idx)
# ---------------------------------------------------------------------------
NON_SEG_COMBOS: set = {
    (3, 1),   # DME_DUKE_EDGE: edge detection output, not a segmentation label
    (15, 1),  # DEEP_CRACK: edge detection output
}

# ---------------------------------------------------------------------------
# Human-readable labels for offline dataset-task combos (heatmap axis labels)
# ---------------------------------------------------------------------------
# Keys: (dataset_idx, query_dir_idx, target_dir_idx)
# Both query→target and target→query directions are listed for CDD / RORD Mini
# so the label is correct regardless of which direction --run_combos specifies.
COMBO_LABEL_MAP: Dict[Tuple[int, int, int], str] = {
    # dataset_0: nyu_depth_v2  [rgb(0), segmentation(1), depth(2)]
    (0, 0, 1): "NYU_DEPTH_V2_segmentation",
    (0, 0, 2): "NYU_DEPTH_V2_depth",
    # dataset_1: atlantis  [rgb(0), segmentation(1)]
    (1, 0, 1): "ATLANTIS_segmentation",
    # dataset_2: dme_duke_seg  [grayscale(0), segmentation(1)]
    (2, 0, 1): "DME_DUKE_SEG_segmentation",
    # dataset_3: dme_duke_edge  [grayscale(0), edge-detection(1)]
    (3, 0, 1): "DME_DUKE_EDGE_edge_detection",
    # dataset_4: cdd  [clear(0), haze(1), haze_rain(2), haze_snow(3), low(4),
    #                  low_haze(5), low_haze_rain(6), low_haze_snow(7),
    #                  low_rain(8), low_snow(9), rain(10), snow(11)]
    (4, 0,  1): "CDD_haze",         (4,  1, 0): "CDD_haze",
    (4, 0,  2): "CDD_haze_rain",    (4,  2, 0): "CDD_haze_rain",
    (4, 0,  3): "CDD_haze_snow",    (4,  3, 0): "CDD_haze_snow",
    (4, 0,  4): "CDD_low",          (4,  4, 0): "CDD_low",
    (4, 0,  5): "CDD_low_haze",     (4,  5, 0): "CDD_low_haze",
    (4, 0,  6): "CDD_low_haze_rain",(4,  6, 0): "CDD_low_haze_rain",
    (4, 0,  7): "CDD_low_haze_snow",(4,  7, 0): "CDD_low_haze_snow",
    (4, 0,  8): "CDD_low_rain",     (4,  8, 0): "CDD_low_rain",
    (4, 0,  9): "CDD_low_snow",     (4,  9, 0): "CDD_low_snow",
    (4, 0, 10): "CDD_rain",         (4, 10, 0): "CDD_rain",
    (4, 0, 11): "CDD_snow",         (4, 11, 0): "CDD_snow",
    # dataset_5: suim  [rgb(0), segmentation(1)]
    (5, 0, 1): "SUIM_segmentation",
    # dataset_6: caltech_birds  [rgb(0), object-detection(1), keypoint-detection(2)]
    (6, 0, 1): "CALTECH_BIRDS_object_detection",
    (6, 0, 2): "CALTECH_BIRDS_keypoint_detection",
    # dataset_7: ixi_axial  [T2(0), PD(1)]
    (7, 0, 1): "IXI_AXIAL_PD",
    # dataset_8: ixi_sagittal  [T2(0), PD(1)]
    (8, 0, 1): "IXI_SAGITTAL_PD",
    # dataset_9: ixi_coronal  [T2(0), PD(1)]
    (9, 0, 1): "IXI_CORONAL_PD",
    # dataset_10: llvip  [rgb(0), infrared(1), object-detection(2)]
    (10, 0, 1): "LLVIP_infrared",
    (10, 0, 2): "LLVIP_object_detection",
    # dataset_11: dram_labeled  [rgb(0), segmentation(1)]
    (11, 0, 1): "DRAM_LABELED_segmentation",
    # dataset_13: rord_mini_seg  [rgb(0), red-bbox-approach(1)]
    (13, 0, 1): "RORD_MINI_SEG_red_bbox",
    # dataset_14: rord_mini_obj_removal  [red-bbox(1) → gray-inpainting(2)]
    (14, 1, 2): "RORD_MINI_OBJ_REMOVAL",
    (14, 0, 2): "RORD_MINI_OBJ_REMOVAL",
    # dataset_15: deep_crack  [rgb(0), edge-detection(1)]
    (15, 0, 1): "DEEP_CRACK_edge_detection",
    # dataset_17: ap_10k  [rgb(0), object-detection(1), keypoint-detection(2)]
    (17, 0, 1): "AP_10K_object_detection",
    (17, 0, 2): "AP_10K_keypoint_detection",
    # dataset_18: open_thermal_pose  [rgb(0), keypoint-detection(1)]
    (18, 0, 1): "OPEN_THERMAL_POSE_keypoint_detection",
    # dataset_19: sea_thru  [rgb(0), depth(1)]
    (19, 0, 1): "SEA_THRU_depth",
}

# ---------------------------------------------------------------------------
# Per-dataset depth rendering ranges for vicl_depth combos
# ---------------------------------------------------------------------------
# Keys are dataset_idx integers.
# Values are (depth_min, depth_max, depth_num_bins).
# Datasets not listed here fall back to --depth_min / --depth_max / --depth_num_bins.
#
# NOTE: for cross-dataset similarity numbers to be meaningful, all depth datasets
# should use the same scale — either align ranges here or use a single global range
# that covers every dataset's actual values.
DATASET_DEPTH_RANGES: Dict[int, Tuple[float, float, int]] = {
    # NYU Depth V2 — indoor, metric range 0–10 m
    0:  (0.0, 10.0,  256),
    # SeaThru — underwater, metric range 0–26.1 m
    19: (0.0, 26.1, 256),
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute pairwise CLIP cosine similarity for VICLBench task combinations."
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/path/to/processed_datasets",
        help="Processed benchmark root containing dataset_<D>/ folders (default: /path/to/processed_datasets)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="CLIP inference batch size (default: 32)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="HuggingFace CLIP model name (default: openai/clip-vit-base-patch32)",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Number of most/least similar pairs to print (default: 10)",
    )
    parser.add_argument(
        "--force_recompute",
        action="store_true",
        help="Recompute embeddings even if clip_embeddings.npy already exists",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Image size for online task rendering via VicLDatasetFromCSV (default: 224)",
    )
    parser.add_argument(
        "--run_combos",
        type=str,
        default=None,
        help=(
            "Comma-separated offline combos to include. Three forms are supported:\n"
            "  D:T        query=folder-0, target=folder-T (backward-compat)\n"
            "  D:IN:OUT   explicit query folder IN and target folder OUT\n"
            "  D:*        query=0, discover all T≥1 as targets (wildcard)\n"
            "  D:*:OUT    discover all T≠OUT as query inputs, target=OUT\n"
            "  D:IN:*     query=IN, discover all T≠IN as targets\n"
            "Examples: '1:1,6:1,4:*:0,14:1:0,14:2:0'"
        ),
    )
    parser.add_argument(
        "--online_combos",
        type=str,
        default=None,
        help=(
            "Comma-separated online tasks to add, as D:taskname "
            "(e.g. '11:colorization,3:inpainting,18:denoising'). "
            "Each is rendered via VicLDatasetFromCSV from the dataset's T=0 folder."
        ),
    )
    parser.add_argument(
        "--denoise_std",
        type=float,
        default=0.15,
        help="Noise std used when rendering online denoising tasks (default: 0.15)",
    )
    parser.add_argument(
        "--inpaint_fill_value",
        type=float,
        default=0.0,
        help="Fill value for masked pixels in online inpainting tasks (default: 0.0 = black)",
    )
    parser.add_argument(
        "--proc_mask_kind",
        type=str,
        default="rectangle",
        choices=["rectangle", "ellipse"],
        help="Shape of the procedural inpainting mask (default: rectangle)",
    )
    parser.add_argument(
        "--proc_mask_size_range",
        type=str,
        default="0.25,0.5",
        help="Comma-separated min,max fraction of image covered by inpainting mask (default: 0.25,0.5)",
    )
    parser.add_argument(
        "--color_list_csv",
        type=str,
        default=None,
        help=(
            "Path to color_list.csv used to build spread-sampled segmentation palettes "
            "(mirrors VicLDatasetFromCSV color_list_csv). "
            "Defaults to <repo_root>/configs/color_list.csv if that file exists."
        ),
    )
    parser.add_argument(
        "--depth_min",
        type=float,
        default=0.0,
        help="Global depth range minimum for vicl_depth Turbo colormap (default: 0.0)",
    )
    parser.add_argument(
        "--depth_max",
        type=float,
        default=10.0,
        help="Global depth range maximum for vicl_depth Turbo colormap (default: 10.0)",
    )
    parser.add_argument(
        "--depth_num_bins",
        type=int,
        default=256,
        help="Number of Turbo bins for vicl_depth rendering (default: 256)",
    )
    parser.add_argument(
        "--embed_dir",
        type=str,
        default=None,
        help=(
            "Flat output directory for all embeddings and similarity files. "
            "Defaults to <root_dir>/clip_embeddings/. "
            "Files are named clip_embeddings_{D}_{T}.npy, clip_mean_{D}_{T}.npy, etc."
        ),
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of random (input, output) image pairs to save before CLIP encoding (default: 5)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Utility: flat filename stem for a combo
# ---------------------------------------------------------------------------

def combo_stem(combo: Dict) -> str:
    """
    Return a short, filesystem-safe stem for a combo's flat output files.

    query=0, target=T  →  "{D}_{T}"            (backward-compat with old cached files)
    query=Q, target=T  →  "{D}_q{Q}_t{T}"      (explicit non-default query folder)
    online task        →  "{D}_{task_name}"
    """
    D = combo["dataset_idx"]
    Q = combo.get("query_dir_idx", 0)
    T = combo.get("target_dir_idx", combo.get("task_idx"))
    task_override = combo.get("task_name_override")

    if task_override is not None:
        return f"{D}_{task_override}"
    if Q == 0:
        return f"{D}_{T}"
    return f"{D}_q{Q}_t{T}"


# ---------------------------------------------------------------------------
# Utility: parse sample index from filename
# ---------------------------------------------------------------------------

def _parse_sample_index(stem: str) -> Optional[int]:
    """
    Extract the trailing integer sample index from a file stem.

    Example: "image_3_1_42" → 42,  "image_3_1_42_valid" → None (validity mask)
    """
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    return None


# ---------------------------------------------------------------------------
# Discovery: enumerate all (D, T) task combinations
# ---------------------------------------------------------------------------

def parse_run_combos(spec: str) -> Dict[int, List[Tuple[Optional[int], Optional[int]]]]:
    """
    Parse --run_combos string into {D: [(query_T, target_T), ...]}.

    Token forms:
      D:T        → query=0,    target=T    (backward-compat)
      D:*        → query=0,    target=None (discover all T≠0 as targets)
      D:IN:OUT   → query=IN,   target=OUT  (explicit; either may be "*" for wildcard)
      D:*:OUT    → query=None, target=OUT  (discover all T≠OUT as query inputs)
      D:IN:*     → query=IN,   target=None (discover all T≠IN as targets)

    None in a position means "wildcard — discover at runtime".
    """
    result: Dict[int, List[Tuple[Optional[int], Optional[int]]]] = {}
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) == 2:
            D = int(parts[0])
            t_str = parts[1].strip()
            target_T = None if t_str == "*" else int(t_str)
            result.setdefault(D, []).append((0, target_T))
        elif len(parts) == 3:
            D = int(parts[0])
            in_str, out_str = parts[1].strip(), parts[2].strip()
            query_T = None if in_str == "*" else int(in_str)
            target_T = None if out_str == "*" else int(out_str)
            result.setdefault(D, []).append((query_T, target_T))
        else:
            raise ValueError(
                f"Invalid combo spec '{token}' — expected D:T, D:*, D:IN:OUT, or D:*:OUT"
            )
    return result


def _make_offline_combo(
    D: int,
    query_T: int,
    target_T: int,
    ds_dir: Path,
    in_dir: Path,
    out_dir: Path,
) -> Optional[Dict]:
    """Build a combo dict for one offline (query_T → target_T) pair, or None if unusable."""
    files = list(out_dir.iterdir())
    img_files = [f for f in files if f.suffix.lower() in IMAGE_EXTS]
    depth_files = [
        f for f in files
        if f.suffix.lower() in DEPTH_EXTS and not f.stem.endswith("_valid")
    ]

    if img_files:
        is_seg = (D, target_T) not in NON_SEG_COMBOS and _detect_seg_from_metadata(ds_dir)
        kind = "vicl_segmentation" if is_seg else "offline_image"
    elif depth_files:
        kind = "vicl_depth"
    else:
        log(f"[WARN] dataset_{D} target_{target_T}: no image/depth files in {out_dir} – skipping")
        return None

    label = COMBO_LABEL_MAP.get(
        (D, query_T, target_T),
        f"dataset_{D}__task_{target_T}" if query_T == 0 else f"dataset_{D}__q{query_T}_t{target_T}",
    )
    return {
        "dataset_idx": D,
        "task_idx": target_T,
        "query_dir_idx": query_T,
        "target_dir_idx": target_T,
        "task_name_override": None,
        "dataset_dir": ds_dir,
        "input_dir": in_dir,
        "output_dir": out_dir,
        "kind": kind,
        "label": label,
    }


def parse_online_combos(spec: str, root: Path) -> List[Dict]:
    """
    Parse --online_combos string into combo dicts.

    Format: "D:taskname,D:taskname,..."
    The output_dir is created as dataset_{D}/images_{D}_0_{taskname}/
    so that each online task gets its own folder for embeddings.
    """
    combos: List[Dict] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":", 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid online combo spec '{token}' – expected D:taskname")
        D = int(parts[0])
        task_name = parts[1].strip()
        ds_dir = root / f"dataset_{D}"
        input_dir = ds_dir / f"images_{D}_0"
        # unique output dir per online task
        online_out_dir = ds_dir / f"images_{D}_0_{task_name}"
        combos.append({
            "dataset_idx": D,
            "task_idx": 0,
            "query_dir_idx": 0,
            "target_dir_idx": 0,
            "task_name_override": task_name,
            "dataset_dir": ds_dir,
            "input_dir": input_dir,
            "output_dir": online_out_dir,
            "kind": "online",
            "label": f"{DATASET_NAMES.get(D, f'dataset_{D}')}_{task_name}",
        })
    return combos


def discover_combinations(
    root: Path,
    run_combos_filter: Optional[Dict[int, List[Tuple[Optional[int], Optional[int]]]]] = None,
) -> List[Dict]:
    """
    Walk the processed root and return combo dicts for every (query_T → target_T) pair.

    Each dict has:
      dataset_idx   : int
      task_idx      : int   (= target_dir_idx; kept for backward compat)
      query_dir_idx : int   (folder used as input image)
      target_dir_idx: int   (folder used as output/GT image)
      dataset_dir   : Path
      input_dir     : Path  (images_{D}_{query_dir_idx})
      output_dir    : Path  (images_{D}_{target_dir_idx})
      kind          : "offline_image" | "vicl_segmentation" | "vicl_depth" | "online"
      label         : str

    When run_combos_filter is None, auto-discovers all datasets using query=0 and
    every T≥1 folder as the target (original behaviour).
    """
    combos: List[Dict] = []

    for ds_dir in sorted(root.iterdir()):
        if not ds_dir.is_dir() or not ds_dir.name.startswith("dataset_"):
            continue
        try:
            D = int(ds_dir.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue

        if run_combos_filter is not None and D not in run_combos_filter:
            continue

        # Build list of (query_T, target_T) specs for this dataset.
        # filter=None → auto-discovery: query=0, target=None (find all T≥1)
        specs: List[Tuple[Optional[int], Optional[int]]] = (
            run_combos_filter[D] if run_combos_filter is not None else [(0, None)]
        )

        for query_T, target_T in specs:
            _q = 0 if query_T is None else query_T   # resolved query index

            if target_T is None:
                # ---- Wildcard target: discover all folders T ≠ query_T ----
                in_dir = ds_dir / f"images_{D}_{_q}"
                if not in_dir.is_dir():
                    log(f"[WARN] dataset_{D}: query folder {in_dir} missing – skipping")
                    continue

                found: List[Tuple[int, Path]] = []
                for sub in sorted(ds_dir.iterdir()):
                    if not sub.is_dir():
                        continue
                    prefix = f"images_{D}_"
                    if not sub.name.startswith(prefix):
                        continue
                    t_str = sub.name[len(prefix):]
                    if not t_str.isdigit():
                        continue
                    T = int(t_str)
                    if T == _q:
                        continue
                    found.append((T, sub))

                if not found:
                    if run_combos_filter is None:
                        # Auto-discovery with no task folders → online placeholder
                        combos.append({
                            "dataset_idx": D,
                            "task_idx": 0,
                            "query_dir_idx": 0,
                            "target_dir_idx": 0,
                            "task_name_override": None,
                            "dataset_dir": ds_dir,
                            "input_dir": in_dir,
                            "output_dir": in_dir,
                            "kind": "online",
                            "label": f"{DATASET_NAMES.get(D, f'dataset_{D}')}_online",
                        })
                        log(f"[INFO] dataset_{D}: no task folders found → marked as online task")
                    continue

                for T, out_dir in found:
                    c = _make_offline_combo(D, _q, T, ds_dir, in_dir, out_dir)
                    if c:
                        combos.append(c)

            elif query_T is None:
                # ---- Wildcard query: discover all folders T ≠ target_T as inputs ----
                out_dir = ds_dir / f"images_{D}_{target_T}"
                if not out_dir.is_dir():
                    log(f"[WARN] dataset_{D}: target folder {out_dir} missing – skipping")
                    continue

                for sub in sorted(ds_dir.iterdir()):
                    if not sub.is_dir():
                        continue
                    prefix = f"images_{D}_"
                    if not sub.name.startswith(prefix):
                        continue
                    t_str = sub.name[len(prefix):]
                    if not t_str.isdigit():
                        continue
                    Q = int(t_str)
                    if Q == target_T:
                        continue
                    c = _make_offline_combo(D, Q, target_T, ds_dir, sub, out_dir)
                    if c:
                        combos.append(c)

            else:
                # ---- Explicit (query_T, target_T) ----
                in_dir = ds_dir / f"images_{D}_{query_T}"
                out_dir = ds_dir / f"images_{D}_{target_T}"
                if not in_dir.is_dir():
                    log(f"[WARN] dataset_{D}: query folder {in_dir} missing – skipping")
                    continue
                if not out_dir.is_dir():
                    log(f"[WARN] dataset_{D}: target folder {out_dir} missing – skipping")
                    continue
                c = _make_offline_combo(D, query_T, target_T, ds_dir, in_dir, out_dir)
                if c:
                    combos.append(c)

    return combos


# ---------------------------------------------------------------------------
# Sample index discovery for a (D, T) combination
# ---------------------------------------------------------------------------

def get_sample_indices(combo: Dict) -> List[int]:
    """
    Return the sorted list of sample indices S that have BOTH an input file
    in images_{D}_0 AND an output file in images_{D}_{T}.

    For online tasks we use all indices from the input dir.
    For depth tasks we also check that a matching .npy exists.
    """
    D = combo["dataset_idx"]
    T = combo["task_idx"]
    in_dir: Path = combo["input_dir"]
    out_dir: Path = combo["output_dir"]
    kind: str = combo["kind"]

    # Collect input indices
    in_indices: set = set()
    for f in in_dir.iterdir():
        if f.suffix.lower() not in IMAGE_EXTS:
            continue
        idx = _parse_sample_index(f.stem)
        if idx is not None:
            in_indices.add(idx)

    if kind == "online":
        return sorted(in_indices)

    # Collect output indices
    out_indices: set = set()
    if kind in ("offline_image", "vicl_segmentation"):
        for f in out_dir.iterdir():
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            idx = _parse_sample_index(f.stem)
            if idx is not None:
                out_indices.add(idx)
    elif kind in ("offline_depth", "vicl_depth"):
        for f in out_dir.iterdir():
            if f.suffix.lower() not in DEPTH_EXTS:
                continue
            if f.stem.endswith("_valid"):
                continue
            idx = _parse_sample_index(f.stem)
            if idx is not None:
                out_indices.add(idx)

    return sorted(in_indices & out_indices)


# ---------------------------------------------------------------------------
# Image / depth loaders
# ---------------------------------------------------------------------------

def _load_image_as_pil(path: Path) -> Optional[Image.Image]:
    """Load an RGB PIL image, return None on failure."""
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:
        log(f"[WARN] Could not load image {path}: {exc}")
        return None


def _depth_npy_to_rgb(path: Path, valid_path: Optional[Path] = None) -> Optional[Image.Image]:
    """
    Load a raw metric depth .npy and convert to an 8-bit Turbo-colormap RGB image
    suitable for CLIP.  Invalid pixels (NaN / Inf / validity-mask zeros) are set black.
    """
    try:
        arr = np.load(path)
    except Exception as exc:
        log(f"[WARN] Could not load depth {path}: {exc}")
        return None

    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        log(f"[WARN] Unexpected depth shape {arr.shape} in {path} – skipping")
        return None

    arr = arr.astype(np.float32)

    # Optionally mask out invalid pixels
    valid_mask = np.isfinite(arr)
    if valid_path is not None and valid_path.exists():
        try:
            vm = np.load(valid_path).astype(bool)
            if vm.shape == arr.shape:
                valid_mask &= vm
        except Exception:
            pass

    if not valid_mask.any():
        log(f"[WARN] No valid depth pixels in {path} – skipping")
        return None

    # Normalize valid pixels to [0, 1]
    d_min = float(arr[valid_mask].min())
    d_max = float(arr[valid_mask].max())
    if abs(d_max - d_min) < 1e-8:
        norm = np.zeros_like(arr)
    else:
        norm = (arr - d_min) / (d_max - d_min)
    norm = np.clip(norm, 0.0, 1.0)

    # Turbo colormap via matplotlib if available, else grayscale fallback
    if HAS_MATPLOTLIB:
        cmap = plt.get_cmap("turbo")
        rgb_f = cmap(norm)[..., :3]  # (H, W, 3) float
    else:
        rgb_f = np.stack([norm, norm, norm], axis=-1)

    # Invalid pixels → black
    rgb_f[~valid_mask] = 0.0

    rgb_u8 = (rgb_f * 255).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def _load_seg_output_as_pil(combo: Dict, sample_idx: int) -> Optional[Image.Image]:
    """Load a segmentation label PNG and render it as palette-colorized RGB.

    Mirrors VicLDatasetFromCSV._load_target_raw + mask_to_rgb so the CLIP
    embedding sees the same color encoding the pipeline uses at train time.
    Falls back to loading the raw PNG as-is when HAS_VICL is False.
    """
    D = combo["dataset_idx"]
    T = combo.get("target_dir_idx", combo["task_idx"])
    out_dir = combo["output_dir"]
    p = out_dir / f"image_{D}_{T}_{sample_idx}.png"
    if not p.exists():
        log(f"[WARN] Segmentation label not found: {p}")
        return None

    if not HAS_VICL:
        return _load_image_as_pil(p)

    try:
        with Image.open(p) as lab:
            arr = np.array(lab.convert("L"), dtype=np.int64)
        # binary mask convention used by VicLDatasetFromCSV: 0/255 → 0/1
        if set(np.unique(arr).tolist()).issubset({0, 255}):
            arr = (arr == 255).astype(np.int64)
        lbl = torch.from_numpy(arr)
        rgb = mask_to_rgb(lbl, palette=combo.get("seg_palette"), num_classes=combo.get("seg_num_classes"))
        rgb_u8 = (rgb.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(rgb_u8, "RGB")
    except Exception as exc:
        log(f"[WARN] Could not render segmentation label {p}: {exc}")
        return None


def _load_depth_output_vicl(combo: Dict, sample_idx: int) -> Optional[Image.Image]:
    """Load a depth .npy and render it via the vicl Turbo-bin pipeline.

    Replicates VicLDatasetFromCSV's build_depth_sample colorization (global
    depth_min/depth_max range, fixed bin count) so embeddings are consistent
    with what the pipeline produces at train time.
    Falls back to _depth_npy_to_rgb when HAS_VICL is False.
    """
    D = combo["dataset_idx"]
    T = combo.get("target_dir_idx", combo["task_idx"])
    out_dir = combo["output_dir"]
    depth_min: float = combo.get("depth_min", 0.0)
    depth_max: float = combo.get("depth_max", 10.0)
    depth_num_bins: int = combo.get("depth_num_bins", 256)

    p = out_dir / f"image_{D}_{T}_{sample_idx}.npy"
    if not p.exists():
        p = out_dir / f"image_{D}_{T}_{sample_idx}.npz"
    if not p.exists():
        log(f"[WARN] Depth file not found for sample {sample_idx} in {out_dir}")
        return None

    if not HAS_VICL:
        valid_p = out_dir / f"image_{D}_{T}_{sample_idx}_valid.npy"
        return _depth_npy_to_rgb(p, valid_path=valid_p if valid_p.exists() else None)

    try:
        arr = np.load(p)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            log(f"[WARN] Unexpected depth shape {arr.shape} in {p} – skipping")
            return None
        depth_t = torch.from_numpy(arr.astype(np.float32))
        turbo_lut = get_turbo_lut(depth_num_bins)
        bin_ids = depth_raw_to_bins(
            depth_t,
            num_bins=depth_num_bins,
            depth_min=depth_min,
            depth_max=depth_max,
        )
        rgb = bins_to_turbo_rgb(bin_ids, turbo_lut)  # (3,H,W) float [0,1]
        rgb_u8 = (rgb.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(rgb_u8, "RGB")
    except Exception as exc:
        log(f"[WARN] Could not render depth {p}: {exc}")
        return None


def load_input_image(combo: Dict, sample_idx: int) -> Optional[Image.Image]:
    """Load the query/input image for a given sample index, trying common extensions."""
    D = combo["dataset_idx"]
    Q = combo.get("query_dir_idx", 0)
    in_dir = combo["input_dir"]
    p = in_dir / f"image_{D}_{Q}_{sample_idx}.png"
    if not p.exists():
        for ext in (".jpg", ".jpeg", ".webp", ".bmp"):
            q = in_dir / f"image_{D}_{Q}_{sample_idx}{ext}"
            if q.exists():
                p = q
                break
    return _load_image_as_pil(p)


def load_output_image(combo: Dict, sample_idx: int) -> Optional[Image.Image]:
    """Load the target/output image for a given sample, dispatching on combo kind.

    offline_image      → plain image file (PNG/JPG/WebP)
    offline_depth      → raw depth .npy converted to Turbo-colormap RGB
    vicl_segmentation  → label PNG rendered as palette-colorized RGB
    vicl_depth         → depth .npy rendered via the vicl Turbo-bin pipeline
    online             → not handled here; caller uses render_online_task instead
    """
    D = combo["dataset_idx"]
    T = combo.get("target_dir_idx", combo["task_idx"])
    kind = combo["kind"]
    out_dir = combo["output_dir"]

    if kind == "offline_image":
        p = out_dir / f"image_{D}_{T}_{sample_idx}.png"
        if not p.exists():
            for ext in (".jpg", ".jpeg", ".webp", ".bmp"):
                q = out_dir / f"image_{D}_{T}_{sample_idx}{ext}"
                if q.exists():
                    p = q
                    break
        return _load_image_as_pil(p)

    elif kind == "offline_depth":
        p = out_dir / f"image_{D}_{T}_{sample_idx}.npy"
        if not p.exists():
            p = out_dir / f"image_{D}_{T}_{sample_idx}.npz"
        valid_p = out_dir / f"image_{D}_{T}_{sample_idx}_valid.npy"
        return _depth_npy_to_rgb(p, valid_path=valid_p if valid_p.exists() else None)

    elif kind == "vicl_segmentation":
        return _load_seg_output_as_pil(combo, sample_idx)

    elif kind == "vicl_depth":
        return _load_depth_output_vicl(combo, sample_idx)

    # Online: handled separately
    return None


# ---------------------------------------------------------------------------
# Online task support
# ---------------------------------------------------------------------------

def _build_seg_palette(
    color_list_csv_path: Optional[Path] = None,
) -> Tuple[Optional["torch.Tensor"], int]:
    """Build a segmentation color palette, mirroring VicLDatasetFromCSV._init_base_palette.

    Resolution order (highest priority first):
      1. color_list_csv_path if provided and exists → spread-sampled from that list
      2. configs/color_list.csv next to the script   → same
      3. hash_palette(256) fallback                  → no external file needed
    Returns (palette_tensor | None, num_classes).
    """
    if not HAS_VICL:
        return None, 256

    paths_to_try: List[Optional[Path]] = [
        color_list_csv_path,
        _REPO_ROOT / "configs" / "color_list.csv",
    ]
    for p in paths_to_try:
        if p is None or not Path(p).exists():
            continue
        try:
            full = load_color_list_csv(Path(p))   # (N,3) float [0,1]
            num_classes = int(full.shape[0])
            idxs = select_spread_colors(full, num_classes)
            log(f"[INFO] Segmentation palette: {num_classes} spread-sampled colors from {p}")
            return full[idxs], num_classes
        except Exception as exc:
            log(f"[WARN] Could not load color_list_csv {p}: {exc} – falling back to hash palette")

    return hash_palette(256), 256


def _detect_seg_from_metadata(dataset_dir: Path) -> bool:
    """Return True if image_meta_data.csv has a 'present_classes' column (segmentation dataset)."""
    meta_csv = dataset_dir / "image_meta_data.csv"
    if not meta_csv.exists():
        return False
    try:
        with open(meta_csv, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        return "present_classes" in {h.strip() for h in header}
    except Exception:
        return False


def _infer_task_type(dataset_dir: Path) -> Optional[str]:
    """
    Guess the online task type from image_meta_data.csv column names.
    Returns None if the task requires a pre-computed target folder (T ≥ 1).
    """
    meta_csv = dataset_dir / "image_meta_data.csv"
    if not meta_csv.exists():
        return "colorization"

    with open(meta_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])

    header_set = set(h.strip() for h in header)

    # Tasks that need a separate target folder – cannot render online without T≥1
    if "present_classes" in header_set:
        return None  # segmentation
    if "present_keypoints" in header_set:
        return None  # keypoint-detection
    if "max_overlap" in header_set:
        return None  # object-detection

    # Safe default for self-supervised tasks (colorization works with T=0)
    return "colorization"


def _select_context_csv(dataset_dir: Path, task_name: str) -> Optional[Path]:
    """Pick the best available context CSV for VicLDatasetFromCSV instantiation."""
    _NON_RANDOM = {"segmentation", "keypoint-detection", "object-detection"}
    prefer_non_random = task_name in _NON_RANDOM

    preferred = dataset_dir / ("non_random_context_set.csv" if prefer_non_random else "random_context_set.csv")
    fallback = dataset_dir / ("random_context_set.csv" if prefer_non_random else "non_random_context_set.csv")

    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    return None


def render_online_task(
    combo: Dict,
    image_size: int = 224,
    denoise_std: float = 0.15,
    inpaint_fill_value: float = 0.0,
    proc_mask_kind: str = "rectangle",
    proc_mask_size_range: Tuple[float, float] = (0.25, 0.5),
) -> Optional[Dict[int, Tuple[Image.Image, Image.Image]]]:
    """
    Render (input, output) PIL image pairs for an online task combination via
    VicLDatasetFromCSV.

    Uses ``combo["task_name_override"]`` when set; otherwise infers from metadata.
    Returns: dict mapping sample_index → (input_pil, output_pil),
             or None if rendering is not possible.
    """
    if not HAS_VICL:
        log("[WARN] VicLDatasetFromCSV not available – cannot render online task")
        return None

    D = combo["dataset_idx"]
    dataset_dir = combo["dataset_dir"]

    # Prefer the explicitly specified task name over auto-inference
    task_name = combo.get("task_name_override") or _infer_task_type(dataset_dir)
    if task_name is None:
        log(
            f"[WARN] dataset_{D}: inferred task requires a pre-computed target "
            "folder (T≥1) – skipping online rendering"
        )
        return None

    csv_path = _select_context_csv(dataset_dir, task_name)
    if csv_path is None:
        log(f"[WARN] dataset_{D}: no context CSV found – cannot render online task")
        return None

    log(f"[INFO] dataset_{D}: rendering online task='{task_name}' via VicLDatasetFromCSV")

    # Task-specific VicLDatasetFromCSV kwargs
    init_kwargs = dict(
        root=dataset_dir,
        csv_path=csv_path,
        dataset_id=D,
        task=task_name,
        task_idx=str(0),
        query_dir_idx=0,
        target_dir_idx=0,
        image_size=image_size,
        k_context=None,
        split_filter=None,
    )
    if task_name == "denoising":
        init_kwargs["denoise_std"] = denoise_std
        init_kwargs["denoise_noise_type"] = "gaussian"
        init_kwargs["denoise_clip"] = True
        init_kwargs["denoise_return_noise"] = False
    elif task_name == "inpainting":
        init_kwargs["inpaint_fill_value"] = inpaint_fill_value
        init_kwargs["proc_mask_kind"] = proc_mask_kind
        init_kwargs["proc_mask_size_range"] = proc_mask_size_range
        init_kwargs["same_context_mask"] = True

    try:
        ds = VicLDatasetFromCSV(**init_kwargs)
    except Exception as exc:
        log(f"[WARN] dataset_{D}: VicLDatasetFromCSV init failed: {exc}")
        return None

    results: Dict[int, Tuple[Image.Image, Image.Image]] = {}

    for i in range(len(ds)):
        try:
            sample = ds[i]
        except Exception as exc:
            log(f"[WARN] dataset_{D} online sample {i}: {exc}")
            continue

        q_idx = sample.get("query_index", i)

        # Extract input and output tensors
        q_tensor = sample.get("query")    # (3,H,W) float in [0,1]
        t_tensor = sample.get("target")   # (3,H,W) float or (H,W) long/float

        if q_tensor is None:
            continue

        # Convert query tensor → PIL
        try:
            q_np = (q_tensor.cpu().float().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            q_pil = Image.fromarray(q_np, "RGB")
        except Exception:
            continue

        # Convert target tensor → PIL
        if t_tensor is None:
            t_pil = q_pil  # fallback: use query as target
        elif t_tensor.dtype in (torch.long, torch.int32, torch.int64):
            # Segmentation class map – render as grayscale placeholder for CLIP
            t_np = t_tensor.cpu().numpy().astype(np.uint8)
            t_pil = Image.fromarray(t_np, "L").convert("RGB")
        elif t_tensor.ndim == 2:
            # Depth or 2D float target
            t_np = t_tensor.cpu().float().numpy()
            d_min, d_max = t_np.min(), t_np.max()
            if abs(d_max - d_min) > 1e-8:
                t_np = (t_np - d_min) / (d_max - d_min)
            t_np = (t_np * 255).clip(0, 255).astype(np.uint8)
            t_pil = Image.fromarray(t_np, "L").convert("RGB")
        else:
            # (3,H,W) RGB float
            t_np = (t_tensor.cpu().float().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            t_pil = Image.fromarray(t_np, "RGB")

        results[q_idx] = (q_pil, t_pil)

    return results if results else None


def cache_online_renders(
    combo: Dict,
    renders: Dict[int, Tuple[Image.Image, Image.Image]],
) -> None:
    """
    Save rendered online (input, output) pairs to disk under
    <output_dir>/rendered/ so downstream steps can treat them like offline files.
    """
    out_dir: Path = combo["output_dir"]
    D = combo["dataset_idx"]
    cache_dir = out_dir / "rendered"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, (inp_pil, out_pil) in renders.items():
        inp_pil.save(cache_dir / f"input_{D}_{s_idx}.png")
        out_pil.save(cache_dir / f"output_{D}_{s_idx}.png")


# ---------------------------------------------------------------------------
# CLIP model loading
# ---------------------------------------------------------------------------

def load_clip_model(model_name: str, device: torch.device):
    """Load the CLIP model and processor from HuggingFace."""
    if not HAS_TRANSFORMERS:
        raise ImportError(
            "The 'transformers' package is required. "
            "Install it or activate the LVM conda environment."
        )
    log(f"Loading CLIP model: {model_name} on {device}")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()
    log("CLIP model loaded.")
    return processor, model


# ---------------------------------------------------------------------------
# CLIP embedding computation
# ---------------------------------------------------------------------------

def encode_images_clip(
    images: List[Image.Image],
    processor: CLIPProcessor,
    model: CLIPModel,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """
    Encode a list of PIL images with the CLIP image encoder.

    Returns: float32 numpy array of shape (N, embed_dim).
    """
    embeddings = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            feats = model.get_image_features(pixel_values=pixel_values)

        embeddings.append(feats.cpu().float().numpy())

    return np.concatenate(embeddings, axis=0) if embeddings else np.empty((0, 512), dtype=np.float32)


# ---------------------------------------------------------------------------
# Sample image saving
# ---------------------------------------------------------------------------

def save_sample_images(
    combo: Dict,
    input_pils: List[Image.Image],
    output_pils: List[Image.Image],
    sample_indices: List[int],
    embed_dir: Path,
    num_samples: int,
) -> None:
    """Save up to num_samples random (input, output) pairs under <embed_dir>/sample_images/<stem>/."""
    if num_samples <= 0 or not input_pils:
        return

    stem = combo_stem(combo)
    out_dir = embed_dir / "sample_images" / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng()
    n = min(num_samples, len(input_pils))
    chosen = sorted(rng.choice(len(input_pils), size=n, replace=False).tolist())

    for pos in chosen:
        idx = sample_indices[pos] if pos < len(sample_indices) else pos
        input_pils[pos].save(out_dir / f"input_{idx}.png")
        output_pils[pos].save(out_dir / f"output_{idx}.png")

    log(f"[SAMPLE] {combo['label']}: saved {n} image pair(s) → {out_dir}")


# ---------------------------------------------------------------------------
# Per-combination embedding pipeline
# ---------------------------------------------------------------------------

def compute_combination_embeddings(
    combo: Dict,
    processor: CLIPProcessor,
    model: CLIPModel,
    device: torch.device,
    batch_size: int,
    force_recompute: bool,
    image_size: int,
    denoise_std: float = 0.15,
    inpaint_fill_value: float = 0.0,
    proc_mask_kind: str = "rectangle",
    proc_mask_size_range: Tuple[float, float] = (0.25, 0.5),
    embed_dir: Optional[Path] = None,
    num_samples: int = 5,
) -> Optional[np.ndarray]:
    """
    Compute per-sample CLIP embeddings for one (D, T) combination.

    Returns the [N, 1024] embedding array, or None if there are no valid samples.
    Saves to <embed_dir>/clip_embeddings_{D}_{T}.npy  (flat layout).
    """
    label = combo["label"]
    kind = combo["kind"]
    stem = combo_stem(combo)

    # Flat embed_dir layout
    save_dir = embed_dir if embed_dir is not None else combo["output_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    embed_path = save_dir / f"clip_embeddings_{stem}.npy"

    if embed_path.exists() and not force_recompute:
        log(f"[SKIP] {label}: clip_embeddings_{stem}.npy exists (use --force_recompute to overwrite)")
        return np.load(embed_path)

    # ---- Collect (input_pil, output_pil) pairs ----
    if kind == "online":
        renders = render_online_task(
            combo,
            image_size=image_size,
            denoise_std=denoise_std,
            inpaint_fill_value=inpaint_fill_value,
            proc_mask_kind=proc_mask_kind,
            proc_mask_size_range=proc_mask_size_range,
        )
        if not renders:
            log(f"[SKIP] {label}: online rendering produced no samples")
            return None

        # Cache renders to disk
        cache_online_renders(combo, renders)

        sample_indices = sorted(renders.keys())
        input_pils = [renders[s][0] for s in sample_indices]
        output_pils = [renders[s][1] for s in sample_indices]

    else:
        sample_indices = get_sample_indices(combo)
        if not sample_indices:
            log(f"[SKIP] {label}: no matching sample indices found")
            return None

        input_pils: List[Optional[Image.Image]] = []
        output_pils: List[Optional[Image.Image]] = []
        valid_indices: List[int] = []

        for s in sample_indices:
            inp = load_input_image(combo, s)
            out = load_output_image(combo, s)
            if inp is None or out is None:
                log(f"[WARN] {label} sample {s}: could not load input or output – skipping")
                continue
            input_pils.append(inp)
            output_pils.append(out)
            valid_indices.append(s)

        sample_indices = valid_indices

    if not input_pils:
        log(f"[SKIP] {label}: no valid sample pairs loaded")
        return None

    N = len(input_pils)
    log(f"[EMBED] {label}: encoding {N} samples ({kind})")

    # ---- Save random sample images before CLIP encoding ----
    _sample_dir = embed_dir if embed_dir is not None else combo["output_dir"]
    save_sample_images(combo, input_pils, output_pils, sample_indices, _sample_dir, num_samples)

    # ---- CLIP encode inputs and outputs ----
    input_embeds = encode_images_clip(input_pils, processor, model, device, batch_size)
    output_embeds = encode_images_clip(output_pils, processor, model, device, batch_size)

    # ---- Concatenate and L2-normalise ----
    # Shape: (N, 1024) = concat( (N,512), (N,512) )
    combined = np.concatenate([input_embeds, output_embeds], axis=1)
    combined = normalize(combined, norm='l2')

    # ---- Save ----
    np.save(embed_path, combined)
    log(f"[SAVE] {label}: clip_embeddings_{stem}.npy shape={combined.shape} → {embed_path}")

    return combined


# ---------------------------------------------------------------------------
# Mean embedding per combination
# ---------------------------------------------------------------------------

def compute_mean_embedding(
    combo: Dict,
    embeddings: np.ndarray,
    embed_dir: Optional[Path] = None,
) -> np.ndarray:
    """
    Average over samples, L2-normalise, save clip_mean_{D}_{T}.npy.

    Returns shape [1024].
    """
    label = combo["label"]
    stem = combo_stem(combo)
    save_dir = embed_dir if embed_dir is not None else combo["output_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    mean_path = save_dir / f"clip_mean_{stem}.npy"

    mean_emb = embeddings.mean(axis=0)  # (1024,)
    mean_emb = normalize(mean_emb.reshape(1, -1), norm='l2').ravel()

    np.save(mean_path, mean_emb)
    log(f"[SAVE] {label}: clip_mean_{stem}.npy → {mean_path}")
    return mean_emb


# ---------------------------------------------------------------------------
# Pairwise cosine similarity
# ---------------------------------------------------------------------------

def compute_similarity_matrix(
    mean_embeddings: np.ndarray,  # (K, 1024)
) -> np.ndarray:
    """Compute the K×K cosine similarity matrix."""
    return cosine_similarity(mean_embeddings)


# ---------------------------------------------------------------------------
# Output summary and visualisation
# ---------------------------------------------------------------------------

def print_top_pairs(sim_matrix: np.ndarray, labels: List[str], top_n: int) -> None:
    """Print the top_n most- and least-similar dataset-task pairs to stdout."""
    K = sim_matrix.shape[0]
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            pairs.append((sim_matrix[i, j], labels[i], labels[j]))

    pairs.sort(key=lambda x: -x[0])

    print("\n" + "=" * 70)
    print(f"TOP-{top_n} MOST SIMILAR PAIRS")
    print("=" * 70)
    for rank, (sim, la, lb) in enumerate(pairs[:top_n], 1):
        print(f"  {rank:>3}. {sim:.4f}  {la}  ↔  {lb}")

    print("\n" + "=" * 70)
    print(f"TOP-{top_n} LEAST SIMILAR PAIRS")
    print("=" * 70)
    for rank, (sim, la, lb) in enumerate(reversed(pairs[-top_n:]), 1):
        print(f"  {rank:>3}. {sim:.4f}  {la}  ↔  {lb}")
    print("=" * 70 + "\n")


def save_heatmap(sim_matrix: np.ndarray, labels: List[str], out_path: Path) -> None:
    if not HAS_MATPLOTLIB:
        log("[WARN] matplotlib not available – heatmap skipped")
        return

    K = sim_matrix.shape[0]
    fig_size = max(12, K * 0.6)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))

    im = ax.imshow(sim_matrix, vmin=0.0, vmax=1.0, cmap="coolwarm", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_fs = max(8, int(300 / K))
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=tick_fs)
    ax.set_yticklabels(labels, fontsize=tick_fs)
    ax.set_title("Pairwise CLIP Cosine Similarity (dataset-task combinations)")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"[SAVE] Heatmap → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Entry point.

    Phase 1 — per-combination embeddings:
      For each (dataset, task) combo, load image pairs, CLIP-encode them,
      concatenate input+output embeddings, L2-normalise, and save to disk.

    Phase 2 — pairwise similarity:
      Stack per-combo mean embeddings into a matrix, re-normalise (guards
      against numeric drift after averaging), compute K×K cosine similarity,
      rescale to [0, 1], and write similarity_matrix.npy/.csv + heatmap.
    """
    args = parse_args()
    root = Path(args.root_dir).resolve()

    if not root.is_dir():
        print(f"[ERROR] Processed root not found: {root}")
        sys.exit(1)

    # ---- Resolve flat embedding output directory ----
    embed_dir = Path(args.embed_dir).resolve() if args.embed_dir else root / "clip_embeddings"
    embed_dir.mkdir(parents=True, exist_ok=True)

    log(f"Processed root: {root}")
    log(f"Embedding output dir: {embed_dir}")
    log(f"CLIP model: {args.model_name}  batch_size={args.batch_size}")

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # ---- Parse combo filters ----
    run_combos_filter = None
    if args.run_combos:
        run_combos_filter = parse_run_combos(args.run_combos)
        log(f"Offline combo filter: {run_combos_filter}")

    # ---- Discover offline dataset-task combinations ----
    log("Discovering dataset-task combinations …")
    combos = discover_combinations(root, run_combos_filter=run_combos_filter)

    # ---- Attach segmentation palette to vicl_segmentation combos ----
    seg_combos = [c for c in combos if c["kind"] == "vicl_segmentation"]
    if seg_combos:
        color_list_path = Path(args.color_list_csv) if args.color_list_csv else None
        seg_palette, seg_num_classes = _build_seg_palette(color_list_path)
        for combo in seg_combos:
            combo["seg_palette"] = seg_palette
            combo["seg_num_classes"] = seg_num_classes

    # ---- Attach depth rendering params to vicl_depth combos ----
    for combo in combos:
        if combo["kind"] == "vicl_depth":
            D = combo["dataset_idx"]
            if D in DATASET_DEPTH_RANGES:
                dmin, dmax, dbins = DATASET_DEPTH_RANGES[D]
                log(f"[INFO] dataset_{D}: using hardcoded depth range [{dmin}, {dmax}] bins={dbins}")
            else:
                dmin, dmax, dbins = args.depth_min, args.depth_max, args.depth_num_bins
            combo["depth_min"] = dmin
            combo["depth_max"] = dmax
            combo["depth_num_bins"] = dbins

    # ---- Append explicit online combos ----
    if args.online_combos:
        online = parse_online_combos(args.online_combos, root)
        combos.extend(online)
        log(f"Added {len(online)} explicit online combo(s)")

    log(f"Total combinations to process: {len(combos)}")
    for c in combos:
        log(f"  {c['label']}  kind={c['kind']}  output={c['output_dir']}")

    # ---- Load CLIP ----
    processor, model = load_clip_model(args.model_name, device)

    # ---- Compute per-combination embeddings ----
    log("\n--- Phase 1: Per-combination CLIP embeddings ---")
    all_mean_embeds: List[np.ndarray] = []
    all_labels: List[str] = []

    for combo in combos:
        label = combo["label"]
        stem = combo_stem(combo)
        embed_path = embed_dir / f"clip_embeddings_{stem}.npy"
        mean_path  = embed_dir / f"clip_mean_{stem}.npy"

        # Load or compute sample embeddings
        if embed_path.exists() and not args.force_recompute:
            embeddings = np.load(embed_path)
            log(f"[LOAD] {label}: clip_embeddings_{stem}.npy  shape={embeddings.shape}")
        else:
            embeddings = compute_combination_embeddings(
                combo,
                processor=processor,
                model=model,
                device=device,
                batch_size=args.batch_size,
                force_recompute=args.force_recompute,
                image_size=args.image_size,
                denoise_std=args.denoise_std,
                inpaint_fill_value=args.inpaint_fill_value,
                proc_mask_kind=args.proc_mask_kind,
                proc_mask_size_range=tuple(
                    float(v) for v in args.proc_mask_size_range.split(",")
                ),
                embed_dir=embed_dir,
                num_samples=args.num_samples,
            )

        if embeddings is None or embeddings.shape[0] == 0:
            log(f"[SKIP] {label}: no embeddings produced")
            continue

        # Compute mean embedding
        if mean_path.exists() and not args.force_recompute:
            mean_emb = np.load(mean_path)
            log(f"[LOAD] {label}: clip_mean_{stem}.npy")
        else:
            mean_emb = compute_mean_embedding(combo, embeddings, embed_dir=embed_dir)

        all_mean_embeds.append(mean_emb)
        all_labels.append(label)

    if not all_mean_embeds:
        log("[ERROR] No embeddings computed – nothing to compare.")
        sys.exit(1)

    # ---- Phase 2: Pairwise cosine similarity ----
    log(f"\n--- Phase 2: Pairwise similarity across {len(all_labels)} combinations ---")
    M = np.stack(all_mean_embeds, axis=0)   # (K, 1024)

    M = normalize(M, norm='l2')

    sim_matrix = compute_similarity_matrix(M)

    # Normalize cosine similarities from [-1, 1] to [0, 1]
    sim_matrix = (sim_matrix + 1.0) / 2.0

    # ---- Save outputs ----
    log("Saving similarity outputs …")

    npy_path = embed_dir / "similarity_matrix.npy"
    np.save(npy_path, sim_matrix)
    log(f"[SAVE] {npy_path}  shape={sim_matrix.shape}")

    json_path = embed_dir / "similarity_labels.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_labels, f, indent=2)
    log(f"[SAVE] {json_path}  ({len(all_labels)} labels)")

    csv_path = embed_dir / "similarity_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([""] + all_labels)
        for i, row_label in enumerate(all_labels):
            writer.writerow([row_label] + [f"{v:.6f}" for v in sim_matrix[i]])
    log(f"[SAVE] {csv_path}")

    # ---- Heatmap ----
    heatmap_path = embed_dir / "similarity_heatmap.png"
    save_heatmap(sim_matrix, all_labels, heatmap_path)

    # ---- Print top/bottom pairs ----
    print_top_pairs(sim_matrix, all_labels, top_n=args.top_n)

    log("Done.")


if __name__ == "__main__":
    main()
