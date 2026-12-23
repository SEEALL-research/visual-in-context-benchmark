from pathlib import Path
import csv
import shutil
from zipfile import ZipFile
import urllib.request
import tqdm
import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
from PIL import Image

from .base import Dataset
from .registry import register_dataset

@register_dataset("atlantis")
class Atlantis(Dataset):
    """
    ATLANTIS -> semantic segmentation task of different aquatic environments

    Task 0: RGB image (source JPEG copied as PNG).
    Task 1: 16-bit semantic segmentation mask (class IDs, I;16 PNG).

    Expected source layout (after extraction):
      source_path/
        atlantis-master/
          atlantis/
            images/
              <split>/
                <scene>/
                  *.jpg
            masks/
              <split>/
                <scene>/
                  *.png  (8-bit palette, class IDs)
          utils/
            labels_info.json

    Notes:
    - One sample corresponds to one image/mask pair.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Per-sample metadata (image_index, scene_type, present_classes) is cached
      in self.cached_metadata after preprocess().
    - Raises FileNotFoundError if any mask is missing (expects a complete dataset).
    - Train/val/test split is stratified by scene_type; rare scenes (<2 samples)
      are forced into train to avoid stratification failures.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir : str | Path):
        
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        extracted_dir = out_dir / "atlantis-master"

        if extracted_dir.exists():
            print(f"[ATLANTIS] Already exists: {extracted_dir}")
            return extracted_dir

        zip_path = out_dir / "master.zip"
        print(f"[ATLANTIS] Downloading from {self.url} → {zip_path}")

        try:
            with urllib.request.urlopen(self.url) as response, open(zip_path, 'wb') as out_file:
                shutil.copyfileobj(response, out_file)
            print("[ATLANTIS] Download complete.")

            print(f"[ATLANTIS] Extracting {zip_path} → {out_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=out_dir)
            print("[ATLANTIS] Extraction complete.")

        finally:
            if zip_path.exists():
                print(f"[ATLANTIS] Cleaning up by removing {zip_path}")
                zip_path.unlink()
        
        return out_dir
    
    def preprocess(self, base_dir: str | Path, source_path: str | Path)-> None:
        
        source_path = Path(source_path) / "atlantis-master"
        base_dir = Path(base_dir)
        
        image_dirs = sorted(
                [d for d in os.listdir(base_dir) if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
            )
        if not len(image_dirs)==2:
            raise RuntimeError(f"[ATLANTIS] Expected at least 2 task folders under {base_dir}, found {image_dirs}")
        
        dataset_counter = image_dirs[0].split('_')[-2]

        output_rgb_dir = base_dir / image_dirs[0]
        output_segmentation_dir = base_dir / image_dirs[1]

        print(f"[ATLANTIS] Using source path: {source_path}")
        print("[ATLANTIS] Processing dataset...")

        all_image_paths = sorted(list(source_path.glob('atlantis/images/*/*/*.jpg')))

        metadata_records = []
        
        for i, img_path in enumerate(tqdm.tqdm(all_image_paths, desc=f"[ATLANTIS] Processing images", unit="image")):
            scene = img_path.parent.name
            original_stem = img_path.stem
            original_split_folder = img_path.parent.parent.name
            mask_path = source_path / "atlantis" / "masks" / original_split_folder / scene / f"{original_stem}.png"
            
            if not mask_path.exists():
                raise FileNotFoundError(
                    f"\n[ATLANTIS] Mask not found for image {img_path}."
                    )

            rgb_processed_filename = f"image_{dataset_counter}_0_{i}.png"
            img_rgb = Image.open(img_path).convert("RGB")
            img_rgb.save(output_rgb_dir / rgb_processed_filename)

            mask_processed_filename = f"image_{dataset_counter}_1_{i}.png"
            
            mask_img_8bit = Image.open(mask_path)
            mask_np = np.array(mask_img_8bit)

            unique_classes = np.unique(mask_np)
            present_classes_str = ', '.join(map(str, unique_classes))

            mask_np_16bit = mask_np.astype(np.uint16)
            mask_img_16bit = Image.fromarray(mask_np_16bit, mode="I;16")
            mask_img_16bit.save(output_segmentation_dir / mask_processed_filename)
            
            metadata_records.append({
                "image_index": i,
                "scene_type": scene,
                "present_classes": present_classes_str
            })
            
        self.cached_metadata = metadata_records
        print(f"[ATLANTIS] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path)-> None:

        json_source_path = Path(source_path) / "atlantis-master" / "utils" / "labels_info.json"
        class_names_csv_path = Path(base_dir) / "class_names.csv"

        print(f"\n[ATLANTIS] Writing class names to '{class_names_csv_path}'...")

        if not json_source_path.exists():
                raise FileNotFoundError(
                    f"[ATLANTIS] Class info file not found at expected location: {json_source_path}"
                )
        
        with open(json_source_path, 'r') as f:
            class_data= json.load(f)
        
        class_names_records = [
            {"class_id": 0, "class_name": "background"}
        ]
        for item in class_data:
            class_names_records.append({
                "class_id": item["id"] + 1,
                "class_name": item["name"]
            })
        if not class_names_records:
                raise ValueError(
                    f"[ATLANTIS] No class data found in JSON file. CSV will not be created."
                    )

        fieldnames = ["class_id", "class_name"]
        with open(class_names_csv_path, 'w', newline='', encoding='utf-8') as csvfile:

            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(class_names_records)
            
            print(f"[ATLANTIS] Created 'class_names.csv' with {len(class_names_records)} classes → {class_names_csv_path}")
    
    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split)->None:

        if self.cached_metadata is not None:
            print(f"[ATLANTIS] Using cached metadata to generate image meta data CSV...")
        else: 
            raise RuntimeError(
                "[ATLANTIS] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )
        
        raw_metadata = self.cached_metadata
        all_scenes = [rec['scene_type'] for rec in raw_metadata]
        indices = np.arange(len(raw_metadata))

        try:
            parts = [int(p) for p in train_val_test_split.split(':')]
            if len(parts) != 3 or sum(parts) != 100: raise ValueError()
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[ATLANTIS] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50
        test_ratio = test_p / 100.0
        train_val_indices, test_indices = train_test_split(indices, test_size=test_ratio, random_state=42, stratify=all_scenes)
        train_val_labels = [all_scenes[i] for i in train_val_indices]
        label_counts = Counter(train_val_labels)
        rare_indices, common_indices = [], []
        for idx, label in zip(train_val_indices, train_val_labels):
            (rare_indices if label_counts[label] < 2 else common_indices).append(idx)
        
        common_labels = [all_scenes[i] for i in common_indices]
        if len(common_indices) > 0 and len(set(common_labels)) > 1:
            val_ratio_adjusted = val_p / (train_p + val_p)
            common_train_indices, val_indices = train_test_split(common_indices, test_size=val_ratio_adjusted, random_state=42, stratify=common_labels)
        else:
            common_train_indices, val_indices = common_indices, []
        
        train_indices = common_train_indices + rare_indices
        
        split_map = {i: "train" for i in train_indices}
        split_map.update({i: "val" for i in val_indices})
        split_map.update({i: "test" for i in test_indices})

        final_metadata_records = []
        for i, record in enumerate(raw_metadata):
            record['split'] = split_map.get(i, 'unused') # Assign split
            final_metadata_records.append(record)

        fieldnames = ["image_index", "split", "scene_type", "present_classes"]
        metadata_csv_path = Path(base_dir) / "image_meta_data.csv"
        
        try:
            with open(metadata_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(final_metadata_records)
            print(f"[ATLANTIS] Created 'image_meta_data.csv' with split {train_p}:{val_p}:{test_p} → {metadata_csv_path}")
        except Exception as e:
            print(f"[ATLANTIS] An error occurred while writing the CSV file: {e}")