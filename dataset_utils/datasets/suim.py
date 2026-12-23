from .base import Dataset
from .registry import register_dataset

from pathlib import Path
import numpy as np
from PIL import Image
import tqdm
import os
from zipfile import ZipFile
import re, html, requests
import csv
from collections import Counter
from sklearn.model_selection import train_test_split

@register_dataset("suim")
class Suim(Dataset):
    """
    SUIM -> underwater semantic segmentation task:

    Task 0: underwater RGB image.
    Task 1: semantic segmentation mask with SUIM class IDs.

    Expected source layout:
      source_path/
        <split>/
          images/
            *.jpg
          masks/
            *.bmp

    Notes:
    - One sample corresponds to one RGB image and its matching color-coded mask.
    - Masks are matched by image stem and loaded from the corresponding `masks/` folder.
    - SUIM color-coded masks are converted to integer class-ID masks with 8 classes.
    - Converted masks are saved as PNGs.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Metadata stores image index and classes present in the mask.
    - class_names.csv is written for the 8 SUIM classes.
    - Train/val/test splitting is based on processed sample indices and attempts to stratify by present-class combinations.
    - Default split: 70:15:15.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir):
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        extracted_dir = out_dir / "SUIM"
        if extracted_dir.exists():
            print(f"[SUIM] Already exists: {extracted_dir}")
            return extracted_dir

        zip_path = out_dir / "SUIM.zip"
        print(f"[SUIM] Downloading from {self.url} → {zip_path}")

        try:
            # Google Drive download handling with confirmation bypass
            file_id = re.search(r"/d/([a-zA-Z0-9_-]+)", self.url).group(1)
            session = requests.Session()
            base = "https://drive.google.com/uc?export=download"
            resp = session.get(base, params={"id": file_id}, stream=True)
            text = resp.text

            action_url = html.unescape(
                re.search(r'<form[^>]+action="([^"]+drive\.usercontent\.google\.com/download[^"]*)"', text).group(1)
            )
            params = dict(re.findall(r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]+value="([^"]*)"', text))
            params.setdefault("id", file_id)
            params.setdefault("export", "download")

            with session.get(action_url, params=params, stream=True, allow_redirects=True) as r:
                r.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            print("[SUIM] Download complete.")

            print(f"[SUIM] Extracting {zip_path} → {out_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=out_dir)
            print("[SUIM] Extraction complete.")

        finally:
            if zip_path.exists():
                print(f"[SUIM] Cleaning up by removing {zip_path}")
                zip_path.unlink()

        return extracted_dir
    
    def preprocess(self, base_dir, source_path):
        source_path = Path(source_path)
        base_dir = Path(base_dir)
        
        image_dirs = sorted(
                [d for d in os.listdir(base_dir) if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
            )
        if not len(image_dirs) == 2:
            raise RuntimeError(f"[SUIM] Expected 2 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split('_')[-2]
        output_rgb_dir = base_dir / image_dirs[0]
        output_segmentation_dir = base_dir / image_dirs[1]

        output_rgb_dir.mkdir(parents=True, exist_ok=True)
        output_segmentation_dir.mkdir(parents=True, exist_ok=True)

        print(f"[SUIM] Using source path: {source_path}")
        print("[SUIM] Processing dataset...")

        all_image_paths = sorted(source_path.glob("*/images/*.jpg"))
        metadata_records = []

        for i, img_path in enumerate(tqdm.tqdm(all_image_paths, desc="[SUIM] Processing images", unit="image")):
            img_rgb = Image.open(img_path).convert("RGB")
            rgb_processed_filename = f"image_{dataset_counter}_0_{i}.png"
            img_rgb.save(output_rgb_dir / rgb_processed_filename)

            mask_processed_filename = f"image_{dataset_counter}_1_{i}.png"
            # RGB-to-class-ID conversion for SUIM masks
            color_to_id = {
                (0,   0,   0): 0,
                (0,   0, 255): 1,
                (255, 0,   0): 2,
                (255, 0, 255): 3,
                (0, 255,   0): 4,
                (0, 255, 255): 5,
                (255, 255, 0): 6,
                (255, 255, 255): 7,
            }

            mask_path = img_path.parent.parent / "masks" / (img_path.stem + ".bmp")
            arr = np.array(Image.open(mask_path))[..., :3]
            h, w, _ = arr.shape
            flat = arr.reshape(-1, 3)
            ids = np.zeros(flat.shape[0], dtype=np.uint16)

            for rgb, cid in color_to_id.items():
                mask = np.all(flat == rgb, axis=1)
                ids[mask] = cid

            ids = ids.reshape(h, w)
            Image.fromarray(ids).save(output_segmentation_dir / mask_processed_filename)
            
            unique_classes = np.unique(ids)
            present_classes_str = ', '.join(map(str, unique_classes))
            metadata_records.append({
                "image_index": i,
                "present_classes": present_classes_str
            })
        self.cached_metadata = metadata_records
        print("[SUIM] Preprocessing complete.")


    def write_class_names_csv(self, base_dir, source_path) -> None:
        base_dir = Path(base_dir)
        class_names_csv_path = base_dir / "class_names.csv"

        print(f"\n[SUIM] Writing class names to '{class_names_csv_path}'...")

        class_names_records = [
            {"class_id": 0, "class_name": "Background"},
            {"class_id": 1, "class_name": "Human divers"},
            {"class_id": 2, "class_name": "Plant/sea-grass"},
            {"class_id": 3, "class_name": "Wrecks/ruins"},
            {"class_id": 4, "class_name": "Robots"},
            {"class_id": 5, "class_name": "Reefs/invertebrates"},
            {"class_id": 6, "class_name": "Fish/vertebrates"},
            {"class_id": 7, "class_name": "Sea-floor/Rocks"},
        ]

        fieldnames = ["class_id", "class_name"]
        class_names_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(class_names_csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(class_names_records)

        print(f"[SUIM] Created 'class_names.csv' with {len(class_names_records)} classes → {class_names_csv_path}")

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split="70:15:15") -> None:
        if self.cached_metadata is not None:
            print("[SUIM] Using cached metadata to generate image meta data CSV...")
        else:
            raise RuntimeError(
                "[SUIM] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )

        base_dir = Path(base_dir)

        image_dirs = sorted(
            [d for d in os.listdir(base_dir) if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
        )
        if len(image_dirs) != 2:
            raise RuntimeError(f"[SUIM] Expected 2 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split('_')[-2]

        rgb_dir = base_dir / image_dirs[0]
        mask_dir = base_dir / image_dirs[1]
        metadata_csv_path = base_dir / "image_meta_data.csv"

        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError()
            train_p, val_p, test_p = parts
        except Exception:
            train_p, val_p, test_p = 70, 15, 15

        rx = re.compile(r"^image_(.+)_1_(\d+)\.png$")

        indices = []
        mask_paths = list(mask_dir.glob("*.png"))

        def idx_from_name(p: Path) -> int:
            m = rx.match(p.name)
            return int(m.group(2)) if m else 10**18

        for mp in sorted(mask_paths, key=idx_from_name):
            m = rx.match(mp.name)
            if not m:
                continue
            i = int(m.group(2))

            # Metadata uses only paired RGB/mask samples
            rgb_path = rgb_dir / mp.name.replace("_1_", "_0_")
            if rgb_path.exists():
                indices.append(i)

        if not indices:
            raise RuntimeError(f"[SUIM] No paired samples found in {rgb_dir} and {mask_dir}")

        records = []
        for i in indices:
            ids = np.array(Image.open(mask_dir / f"image_{dataset_counter}_1_{i}.png"))
            unique = np.unique(ids).astype(int).tolist()
            records.append({
                "image_index": i,
                "present_classes": ",".join(map(str, unique))
            })

        indices = np.arange(len(records))
        labels = [r["present_classes"] for r in records]

        test_ratio = test_p / 100.0
        # Stratification falls back to random splitting if present-class combinations are too rare
        try:
            train_val_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, random_state=42, stratify=labels
            )
        except Exception:
            train_val_idx, test_idx = train_test_split(
                indices, test_size=test_ratio, random_state=42, shuffle=True
            )

        val_ratio_adjusted = val_p / (train_p + val_p) if (train_p + val_p) > 0 else 0.0

        train_val_labels = [labels[i] for i in train_val_idx]
        try:
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=val_ratio_adjusted, random_state=42, stratify=train_val_labels
            )
        except Exception:
            train_idx, val_idx = train_test_split(
                train_val_idx, test_size=val_ratio_adjusted, random_state=42, shuffle=True
            )

        split_map = {int(i): "train" for i in train_idx}
        split_map.update({int(i): "val" for i in val_idx})
        split_map.update({int(i): "test" for i in test_idx})

        for j in range(len(records)):
            records[j]["split"] = split_map.get(j, "unused")

        fieldnames = ["image_index", "split", "present_classes"]
        with open(metadata_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(records)

        print(f"[SUIM] Created 'image_meta_data.csv' with split {train_p}:{val_p}:{test_p} → {metadata_csv_path}")