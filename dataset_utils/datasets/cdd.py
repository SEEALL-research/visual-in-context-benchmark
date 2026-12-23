import tqdm
from pathlib import Path
import shutil
import os
import urllib
from zipfile import ZipFile
import re
import csv
import numpy as np
from sklearn.model_selection import train_test_split

from .base import Dataset
from .registry import register_dataset

@register_dataset("cdd")
class CDD(Dataset):
    """
    CDD (Composite Degradation Dataset) -> converted into 11 restoration tasks
    for the benchmark, one per weather/lighting condition.

    Task 0:  clear
    Task 1:  haze
    Task 2:  haze_rain
    Task 3:  haze_snow
    Task 4:  low
    Task 5:  low_haze
    Task 6:  low_haze_rain
    Task 7:  low_haze_snow
    Task 8:  low_rain
    Task 9:  low_snow
    Task 10: rain
    Task 11: snow

    Expected source layout (after extraction):
      source_path/
        CDD-11_test/
          clear/   *.png
          haze/    *.png
          ... (one folder per condition)

    Notes:
    - Each condition folder contains the same set of scene images under
      different weather/lighting conditions. One sample index refers to the
      same scene across all 12 conditions.
    - Output filenames: image_<dataset_counter>_<condition_index>_<per_condition_index>.png
    - self.cached_metadata stores one record per condition-image pair after
      preprocess() and is required before calling write_image_meta_data_csv().
    - Train/val/test split is random (no stratification); indices are shared
      across all condition folders.
    - Default split: 25:25:50.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None
    def download(self, dest_dir: str | Path):
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        zip_path = out_dir / Path(self.url).name
        print(f"[CDD] Downloading from {self.url} → {zip_path}")

        try:
            with urllib.request.urlopen(self.url) as response, open(zip_path, 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
            print("[CDD] Download complete.")

            print(f"[CDD] Extracting {zip_path} → {out_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=out_dir)
            print("[CDD] Extraction complete.")

        finally:
            if zip_path.exists():
                print(f"[CDD] Cleaning up by removing {zip_path}")
                zip_path.unlink()

        return out_dir
    
    def preprocess(self, base_dir, source_path):
        base_dir = Path(base_dir)
        # source_path = Path(source_path) / "CDD-11_test"
        source_path = Path(source_path) / "test"

        # Fixed condition order → indices 0..11
        conditions = [
            "clear", "haze", "haze_rain", "haze_snow",
            "low", "low_haze", "low_haze_rain", "low_haze_snow",
            "low_rain", "low_snow", "rain", "snow",
        ]
        condition_to_index = {name: i for i, name in enumerate(conditions)}
        index_to_condition = {i: name for name, i in condition_to_index.items()}

        # Destination folders are named images_<dataset_counter>_<condition_index>; extract counter from first.
        destination_folder_names = sorted(
            name for name in os.listdir(base_dir)
            if name.startswith("images_") and (base_dir / name).is_dir()
        )
        if not destination_folder_names:
            raise RuntimeError(f"[CDD] No 'images_*' folders found in {base_dir}")

        dataset_counter = destination_folder_names[0].split('_')[1]

        # Match each destination folder to a condition name through its task index.
        destination_by_condition = {}
        for folder_name in destination_folder_names:
            parts = folder_name.split('_')
            if len(parts) < 3:
                continue
            index_str = parts[2]
            if index_str.isdigit():
                idx = int(index_str)
                if idx in index_to_condition:
                    condition_name = index_to_condition[idx]
                    dest_path = base_dir / folder_name
                    dest_path.mkdir(parents=True, exist_ok=True)
                    destination_by_condition[condition_name] = dest_path
            else:
                print(f"[CDD] Warning: unexpected folder name '{folder_name}', skipping.")

        print(f"[CDD] Using source path: {source_path}")
        print("[CDD] Processing dataset...")

        processed_conditions = 0

        for condition_name in tqdm.tqdm(conditions, desc="[CDD] Preprocessing each image condition folder", unit="folder"):
            condition_index = condition_to_index[condition_name]
            source_dir = source_path / condition_name
            dest_dir = destination_by_condition.get(condition_name)

            if not source_dir.is_dir() or dest_dir is None:
                continue

            processed_conditions += 1
            png_files = sorted(source_dir.glob("*.png"))
            for per_condition_index, src_path in enumerate(
                tqdm.tqdm(png_files, desc=f"[CDD] Processing images with condition {condition_name}", leave=False, unit="image")
            ):
                # per_condition_index keeps image indices aligned across all condition folders.
                new_name = f"image_{dataset_counter}_{condition_index}_{per_condition_index}.png"
                shutil.copy(src_path, dest_dir / new_name)

        # One shared index per scene; write_image_meta_data_csv re-derives the
        # common set from actual files, so this is used only as a presence check.
        self.cached_metadata = [{"image_index": i} for i in range(len(list(
            (source_path / conditions[0]).glob("*.png")
        )) if (source_path / conditions[0]).is_dir() else 0)]
        print(f"[CDD] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path):
        # CDD has no segmentation classes.
        print("[CDD] Skipping class_names.csv (no segmentation available).")
        return None
    
    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split):
        """
        Creates image_meta_data.csv with shared random train/val/test splits
        over the intersection of scene indices present across all condition folders,
        ensuring every split sample exists for every task.
        """
        if self.cached_metadata is not None:
            print("[CDD] Using cached metadata to generate image meta data CSV...")
        else:
            raise RuntimeError(
                "[CDD] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )
        base_dir = Path(base_dir)
        task_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("images_")])
        if not task_dirs:
            raise RuntimeError(f"[CDD] No 'images_*' folders found in {base_dir}")
        try:
            dataset_counter = task_dirs[0].name.split("_")[1]
        except Exception:
            dataset_counter = None
        
        IMG_RE = re.compile(r"^image_\d+_\d+_(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)
        def indices_in_dir(d: Path) -> set[int]:
            s = set()
            for f in d.iterdir():
                if f.is_file():
                    m = IMG_RE.match(f.name)
                    if m:
                        s.add(int(m.group(1)))
            return s

        # Use the intersection so every split sample exists in every condition folder.
        common = None
        for d in task_dirs:
            s = indices_in_dir(d)
            common = s if common is None else (common & s)
        
        indices = sorted(common) if common is not None else []
        if not indices:
            raise RuntimeError("[CDD] No common indices found across task folders.")

        try:
            train_p, val_p, test_p = [int(x) for x in str(train_val_test_split).split(":")]
            if train_p + val_p + test_p != 100:
                raise ValueError
        except Exception:
            print(f"[CDD] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50
        
        test_size = test_p / 100.0
        val_size_of_trainval = val_p / (train_p + val_p)

        # Random splits, shared across all conditions (no stratification).
        trainval, test = train_test_split(
            indices,
            test_size=test_size,
            random_state=42,
            shuffle=True,
            stratify=None,
        )
        train, val = train_test_split(
            trainval,
            test_size=val_size_of_trainval,
            random_state=42,
            shuffle=True,
            stratify=None,
        )
        
        train_set, val_set, test_set = set(train), set(val), set(test)

        rows = []
        for idx in indices:
            if idx in train_set:
                split = "train"
            elif idx in val_set:
                split = "val"
            else:
                split = "test"
            rows.append({"image_index": int(idx), "split": split})

        out_path = base_dir / "image_meta_data.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image_index", "split"])
            w.writeheader()
            w.writerows(rows)
        
        print(f"[CDD] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} → {out_path}")