import csv
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .base import Dataset
from .registry import register_dataset

_TIFF_SUFFIXES = {".tif", ".tiff", ".TIF", ".TIFF"}
_RGB_SUFFIXES  = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}


@register_dataset("sea_thru")
class SeaThru(Dataset):
    """
    SeaThru -> underwater depth estimation task:

    Task 0: underwater RGB image.
    Task 1: raw depth map stored as NumPy array.

    Expected source layout:
      source_path/
        <scene>/<scene>/
          linearPNG/
            *.png / *.jpg
          depth/ or depth_resized/
            *.tif / *.tiff

    Notes:
    - One sample corresponds to one aligned RGB image and depth map.
    - Scene folders are discovered automatically from the nested layout.
    - RGB and depth files are paired by filename stem, with numeric suffix matching as fallback.
    - RGB images are saved as PNGs.
    - Depth TIFF files are converted to float32 `.npy` arrays.
    - Invalid depth values, including NaN and non-positive values, are stored as `-1.0`.
    - Depth maps are encoded dynamically later by the task builder.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png/.npy
    - Metadata stores scene name, RGB stem, image size, valid depth count, total pixel count, and depth range.
    - Splits are stratified by scene name where possible; rare scenes are kept in train.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata: list[dict] | None = None

    def download(self, dest_dir: str | Path) -> Path:
        """
        SeaThru must be downloaded manually from Kaggle (requires login).

        Steps:
          1. Download the dataset zip from:
               https://www.kaggle.com/datasets/colorlabeilat/seathru-dataset
          2. Place the zip file inside `dest_dir` as  seathru-dataset.zip
          3. Run the pipeline — this method will extract it and delete the archive.
        """
        import tarfile
        import zipfile

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        zip_path = dest_dir / "seathru-dataset.zip"

        print(f"[SeaThru] Looking for archive at: {zip_path}")
        if not zip_path.exists():
            raise FileNotFoundError(
                f"[SeaThru] Archive not found at '{zip_path}'.\n"
                f"Please download the dataset manually from:\n"
                f"  https://www.kaggle.com/datasets/colorlabeilat/seathru-dataset\n"
                f"and place it in: {dest_dir}"
            )

        try:
            if zipfile.is_zipfile(zip_path):
                print(f"[SeaThru] Extracting zip → {dest_dir}")
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(path=dest_dir)
            elif tarfile.is_tarfile(zip_path):
                print(f"[SeaThru] Extracting tar → {dest_dir}")
                with tarfile.open(zip_path, "r:*") as tf:
                    tf.extractall(path=dest_dir)
            else:
                raise RuntimeError(
                    f"[SeaThru] '{zip_path.name}' is not a recognised zip or tar archive."
                )
        except Exception as e:
            print(f"[SeaThru] Extraction failed: {e}")
            raise

        zip_path.unlink()
        print(f"[SeaThru] Extraction complete. Removed '{zip_path.name}'.")
        return dest_dir

    @staticmethod
    def _discover_scenes(source_path: Path) -> dict[str, Path]:
        scenes: dict[str, Path] = {}
        # Discover scene folders from the nested <scene>/<scene>/ layout.
        for outer in sorted(source_path.iterdir()):
            if not outer.is_dir():
                continue
            for inner in outer.iterdir():
                if not inner.is_dir():
                    continue
                rgb_dir = inner / "linearPNG"
                depth_dir = inner / "depth"
                if not depth_dir.is_dir():
                    depth_dir = inner / "depth_resized"
                if rgb_dir.is_dir() and depth_dir.is_dir():
                    scenes[outer.name] = inner
                    break
        if not scenes:
            raise RuntimeError(
                f"[SeaThru] No scene folders found under {source_path}.\n"
                f"Expected layout: <scene>/<scene>/linearPNG/  and  <scene>/<scene>/depth_resized/"
            )
        return scenes

    @staticmethod
    def _paired_files(scene_root: Path) -> list[tuple[Path, Path]]:
        rgb_dir   = scene_root / "linearPNG"
        depth_dir = scene_root / "depth"
        if not depth_dir.is_dir():
            depth_dir = scene_root / "depth_resized"

        rgb_by_stem   = {p.stem: p for p in rgb_dir.iterdir() if p.suffix in _RGB_SUFFIXES}
        depth_by_stem = {
            p.stem.replace("depth", "", 1): p
            for p in depth_dir.iterdir()
            if p.suffix in _TIFF_SUFFIXES
        }

        # Pair files by filename stem, with numeric suffix as fallback.
        stems = sorted(set(rgb_by_stem) & set(depth_by_stem))
        if not stems:
            rgb_by_num   = {p.stem.split("_")[-1]: p for p in rgb_dir.iterdir() if p.suffix in _RGB_SUFFIXES}
            depth_by_num = {p.stem.split("_")[-1]: p for p in depth_dir.iterdir() if p.suffix in _TIFF_SUFFIXES}
            nums = sorted(set(rgb_by_num) & set(depth_by_num))
            return [(rgb_by_num[n], depth_by_num[n]) for n in nums]

        return [(rgb_by_stem[s], depth_by_stem[s]) for s in stems]

    def preprocess(self, base_dir: str | Path, source_path: str | Path) -> None:
        base_dir    = Path(base_dir)
        source_path = Path(source_path)

        image_dirs = sorted(
            d for d in os.listdir(base_dir)
            if d.startswith("images_") and (base_dir / d).is_dir()
        )
        if len(image_dirs) != 2:
            raise RuntimeError(f"[SeaThru] Expected 2 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split("_")[-2]
        out_rgb_dir   = base_dir / image_dirs[0]
        out_depth_dir = base_dir / image_dirs[1]
        out_rgb_dir.mkdir(parents=True, exist_ok=True)
        out_depth_dir.mkdir(parents=True, exist_ok=True)

        scenes = self._discover_scenes(source_path)
        print(f"[SeaThru] Using source path: {source_path}")
        print("[SeaThru] Processing dataset...")
        print(f"[SeaThru] Found {len(scenes)} scene(s): {sorted(scenes)}")

        global_index     = 0
        metadata_records: list[dict] = []
        MAX_WORKERS = min(8, os.cpu_count() or 4)

        # Process scenes with threaded pair processing.
        for scene_name, scene_root in tqdm(scenes.items(), desc="[SeaThru] Processing scenes", unit="scene"):
            pairs = self._paired_files(scene_root)
            if not pairs:
                print(f"[SeaThru]   Scene '{scene_name}': no paired files — skipping.")
                continue

            indexed_pairs = [(global_index + i, rgb, depth)
                             for i, (rgb, depth) in enumerate(pairs)]
            global_index += len(pairs)

            scene_results: dict[int, dict] = {}
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = {
                    pool.submit(
                        self._process_pair,
                        rgb, depth,
                        out_rgb_dir, out_depth_dir,
                        dataset_counter, idx, scene_name,
                    ): idx
                    for idx, rgb, depth in indexed_pairs
                }
                for fut in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f"  {scene_name}",
                    leave=False,
                ):
                    idx = futures[fut]
                    scene_results[idx] = fut.result()

            for idx in sorted(scene_results):
                metadata_records.append(scene_results[idx])

            # per-scene logging
            scene_mins = [
                r["depth_min"] for r in scene_results.values()
                if r["depth_min"] != ""
            ]
            scene_maxs = [
                r["depth_max"] for r in scene_results.values()
                if r["depth_max"] != ""
            ]
            if scene_mins and scene_maxs:
                print(
                    f"[SeaThru]   Scene '{scene_name}': "
                    f"depth min={min(scene_mins):.4f}, max={max(scene_maxs):.4f}"
                )
            else:
                print(f"[SeaThru]   Scene '{scene_name}': no valid depth pixels")

        self.cached_metadata = metadata_records

        # global logging
        all_mins = [r["depth_min"] for r in metadata_records if r["depth_min"] != ""]
        all_maxs = [r["depth_max"] for r in metadata_records if r["depth_max"] != ""]
        if all_mins and all_maxs:
            print(
                f"[SeaThru] Global depth range across valid pixels: "
                f"min={min(all_mins):.4f}, max={max(all_maxs):.4f}"
            )

        print(f"[SeaThru] Preprocessing complete.")

    @staticmethod
    def _process_pair(
        rgb_path: Path,
        depth_path: Path,
        out_rgb_dir: Path,
        out_depth_dir: Path,
        dataset_counter: str,
        idx: int,
        scene_name: str,
    ) -> dict:
        """Process a single (rgb, depth) pair. Thread-safe — no shared state."""
        rgb_img = Image.open(rgb_path).convert("RGB")
        rgb_out = out_rgb_dir / f"image_{dataset_counter}_0_{idx}.png"
        rgb_img.save(rgb_out)

        arr = tifffile.imread(str(depth_path)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]

        # Handle invalid depth values (NaN, non-positive) by storing as -1.0.
        valid = np.isfinite(arr) & (arr > 0)
        arr[~valid] = -1.0

        npy_out = out_depth_dir / f"image_{dataset_counter}_1_{idx}.npy"
        np.save(npy_out, arr)

        valid = arr >= 0
        if np.any(valid):
            depth_min = float(arr[valid].min())
            depth_max = float(arr[valid].max())
        else:
            depth_min = ""
            depth_max = ""

        w, h = rgb_img.size
        return {
            "image_index": idx,
            "split":       "",
            "scene_name":  scene_name,
            "rgb_stem":    rgb_path.stem,
            "width":       w,
            "height":      h,
            "depth_valid": int(np.sum(valid)),
            "depth_total": arr.size,
            "depth_min":   depth_min,
            "depth_max":   depth_max,
        }

    def write_class_names_csv(self, base_dir: str | Path, source_path: str | Path) -> None:
        print("[SeaThru] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(
        self,
        base_dir: str | Path,
        source_path: str | Path,
        train_val_test_split: str,
    ) -> None:
        md = self.cached_metadata
        if md is None:
            raise RuntimeError("[SeaThru] Metadata cache not found.  Run preprocess() first.")

        print("[SeaThru] Using cached metadata to generate image meta data CSV...")
        base_dir = Path(base_dir)

        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[SeaThru] Invalid split '{train_val_test_split}', using 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        indices     = list(range(len(md)))
        scene_names = [r["scene_name"] for r in md]

        scene_counts = Counter(scene_names)
        # Keep rare scenes (those with fewer than 2 samples) in the training set to avoid stratify errors.
        rare_indices   = [i for i in indices if scene_counts[scene_names[i]] < 2]
        common_indices = [i for i in indices if scene_counts[scene_names[i]] >= 2]
        common_labels  = [scene_names[i] for i in common_indices]

        test_ratio = test_p / 100.0
        if test_p > 0 and len(set(common_labels)) > 1:
            common_trainval, test_indices = train_test_split(
                common_indices,
                test_size=test_ratio,
                random_state=42,
                stratify=common_labels,
            )
            trainval_labels = [scene_names[i] for i in common_trainval]
        else:
            common_trainval = common_indices
            test_indices    = []
            trainval_labels = common_labels

        val_ratio = val_p / (train_p + val_p) if (train_p + val_p) > 0 else 0.0
        tv_counts = Counter(trainval_labels)
        rare_tv   = [i for i in common_trainval if tv_counts[scene_names[i]] < 2]
        common_tv = [i for i in common_trainval if tv_counts[scene_names[i]] >= 2]
        common_tv_labels = [scene_names[i] for i in common_tv]

        if val_p > 0 and len(set(common_tv_labels)) > 1:
            train_indices_common, val_indices = train_test_split(
                common_tv,
                test_size=val_ratio,
                random_state=42,
                stratify=common_tv_labels,
            )
        else:
            train_indices_common = common_tv
            val_indices          = []

        train_indices = train_indices_common + rare_tv + rare_indices

        split_map: dict[int, str] = {}
        split_map.update({i: "train" for i in train_indices})
        split_map.update({i: "val"   for i in val_indices})
        split_map.update({i: "test"  for i in test_indices})

        rows = []
        split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
        for rec in tqdm(md, desc="[SeaThru] Writing metadata", unit="record"):
            r = dict(rec)
            r["split"] = split_map.get(rec["image_index"], "train")
            rows.append(r)
            split_counts[r["split"]] += 1

        csv_path   = base_dir / "image_meta_data.csv"
        fieldnames = [
            "image_index",
            "split",
            "scene_name",
            "rgb_stem",
            "width",
            "height",
            "depth_valid",
            "depth_total",
            "depth_min",
            "depth_max",
        ]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"[SeaThru] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} -> {csv_path}")