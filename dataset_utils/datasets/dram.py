from .base import Dataset
from .registry import register_dataset

from pathlib import Path
import os
import csv
import subprocess
from zipfile import ZipFile
from collections import Counter

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm as pbar


@register_dataset("dram")
class DRAM_Labeled(Dataset):
    """
    DRAM Labeled -> art-domain semantic segmentation task:

    Task 0: RGB artwork image.
    Task 1: semantic segmentation mask with remapped class IDs.

    Expected source layout:
    source_path/
        DRAM_processed/
        train/<art_style>/<artist>/*.jpg
        test/<art_style>/<artist>/*.jpg
        labels/<art_style>/<artist>/*.png

    Notes:
    - Only images with an existing label mask are processed.
    - One sample corresponds to one artwork image/mask pair.
    - Pascal/VOC-style class IDs are remapped to contiguous benchmark IDs;
    unknown or irrelevant classes are mapped to background.
    - Background-only masks are dropped after remapping.
    - Masks are saved as 16-bit PNGs to preserve integer class IDs.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Metadata stores art style, artist, present classes and a dominant foreground
    class used only for stratified splitting.
    - Original train/test folders are merged; the benchmark creates its own split.
    - Splits are stratified by dominant foreground class where possible, with rare
    classes kept in train.
    - class_names.csv is written for the remapped class IDs.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

        # Pascal/VOC full map (original IDs)
        self.PASCAL_CLASS_MAP = {
            0: "background", 1: "aeroplane", 2: "bicycle", 3: "bird", 4: "boat",
            5: "bottle", 6: "bus", 7: "car", 8: "cat", 9: "chair", 10: "cow",
            11: "diningtable", 12: "dog", 13: "horse", 14: "motorbike", 15: "person",
            16: "pottedplant", 17: "sheep", 18: "sofa", 19: "train", 20: "tvmonitor",
        }

        # Original IDs you want to keep
        self.RELEVANT_CLASS_IDS = [0, 3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17]

        # Build contiguous mapping old_id -> new_id (0..K-1)
        self.OLD_TO_NEW = {old_id: new_id for new_id, old_id in enumerate(self.RELEVANT_CLASS_IDS)}
        self.NEW_CLASS_NAMES = [self.PASCAL_CLASS_MAP[old_id] for old_id in self.RELEVANT_CLASS_IDS]

    def download(self, dest_dir) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        zip_path = dest_dir / "DRAM_processed.zip"
        rar_path = dest_dir / "DRAM_processed.rar"

        try:
            # Step 1: ZIP -> extract RAR
            if not rar_path.exists():
                print(f"[DRAM Labeled] Downloading from {self.url} -> {zip_path}")
                if not zip_path.exists():
                    raise FileNotFoundError(
                        f"[DRAM Labeled] File not found. Please manually download 'DRAM_processed.zip' from "
                        f"{self.url}\n"
                        f"and place it inside the '{dest_dir}' directory."
                    )

                print("[DRAM Labeled] Download complete.")
                print(f"[DRAM Labeled] Extracting {zip_path} -> {dest_dir}")
                with ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(dest_dir)

                zip_path.unlink()
                print("[DRAM Labeled] Zip Extraction complete.")

            # Step 2: RAR -> extract data
            print(f"[DRAM Labeled] Extracting {rar_path} -> {dest_dir}")
            if not rar_path.exists():
                raise FileNotFoundError(
                    f"[DRAM Labeled] Could not find '{rar_path.name}'. Please ensure it was extracted from the zip archive."
                )

            print("[DRAM Labeled] Found rar file. Extracting contents with 'unrar'...")
            try:
                unrar_cmd = ["unrar", "x", "-o+", str(rar_path), str(dest_dir)]
                subprocess.run(unrar_cmd, check=True, capture_output=True, text=True)
            except FileNotFoundError:
                raise FileNotFoundError(
                    "[DRAM Labeled] Command 'unrar' not found. Please install it (e.g., 'sudo apt install unrar' or 'brew install unrar') "
                    "and ensure it's in your system's PATH."
                )
            except subprocess.CalledProcessError as e:
                raise IOError(
                    f"[DRAM Labeled] Unrar failed to extract the archive. It may be password-protected or corrupted. Details: {e.stderr.strip()}"
                )

            rar_path.unlink()
            print("[DRAM Labeled] RAR Extraction complete.")

            extracted_data_path = dest_dir / "DRAM_processed"
            if not extracted_data_path.is_dir():
                raise NotADirectoryError(
                    f"[DRAM Labeled] Extraction finished, but expected data directory '{extracted_data_path}' was not found."
                )

            return extracted_data_path

        except (FileNotFoundError, IOError, Exception) as e:
            print(f"[DRAM Labeled] Error during download/extraction: {e}")
            raise

    def preprocess(self, base_dir, source_path) -> None:
        base_dir = Path(base_dir)
        source_path = Path(source_path)

        # DRAM_processed may already be the source root, so avoid double-appending it.
        if source_path.name != "DRAM_processed" and (source_path / "DRAM_processed").is_dir():
            source_path = source_path / "DRAM_processed"

        image_dirs = sorted(
            [d for d in os.listdir(base_dir) if d.startswith("images_") and (base_dir / d).is_dir()]
        )
        if len(image_dirs) != 2:
            raise RuntimeError(f"[DRAM Labeled] Expected 2 task folders under {base_dir}, found {image_dirs}")

        dir0 = [d for d in image_dirs if d.split("_")[-1] == "0"]
        dir1 = [d for d in image_dirs if d.split("_")[-1] == "1"]
        if len(dir0) != 1 or len(dir1) != 1:
            raise RuntimeError(f"[DRAM Labeled] Expected one ..._0 and one ..._1 folder, found {image_dirs}")

        dataset_id = dir0[0].split("_")[-2]
        output_rgb_dir = base_dir / dir0[0]
        output_seg_dir = base_dir / dir1[0]
        output_rgb_dir.mkdir(parents=True, exist_ok=True)
        output_seg_dir.mkdir(parents=True, exist_ok=True)

        # the LUT remaps original Pascal/VOC IDs to contiguous benchmark IDs.
        lut = np.zeros(256, dtype=np.uint8)
        for old_id, new_id in self.OLD_TO_NEW.items():
            if 0 <= old_id < 256:
                lut[old_id] = np.uint8(new_id)

        # labels are discovered by matching image paths under `labels/`.
        labeled = []
        for split in ("train", "test"):
            split_dir = source_path / split
            if not split_dir.is_dir():
                continue

            for img_path in split_dir.rglob("*.jpg"):
                rel = img_path.relative_to(split_dir)  # style/artist/file.jpg
                mask_path = (source_path / "labels" / rel).with_suffix(".png")
                if mask_path.exists():
                    art_style = rel.parts[0] if len(rel.parts) > 0 else ""
                    artist = rel.parts[1] if len(rel.parts) > 1 else ""
                    labeled.append((split, img_path, mask_path, art_style, artist))

        if not labeled:
            raise RuntimeError(f"[DRAM Labeled] No labeled images found under {source_path}.")

        print(f"[DRAM Labeled] Using source path: {source_path}")
        print("[DRAM Labeled] Processing dataset...")

        DROP_BACKGROUND_ONLY = True

        metadata_records = []
        new_idx = 0

        for split, img_path, mask_path, art_style, artist in pbar(
            labeled, desc="[DRAM Labeled] Processing images", unit="image"
        ):
            mask_np = np.array(Image.open(mask_path))

            if mask_np.dtype != np.uint8:
                mask_np = mask_np.astype(np.int32)

            if mask_np.max() < 256:
                remapped = lut[mask_np.astype(np.uint8)]
            else:
                remapped = np.zeros_like(mask_np, dtype=np.uint8)
                for old_id, new_id in self.OLD_TO_NEW.items():
                    remapped[mask_np == old_id] = np.uint8(new_id)

            # background-only masks are dropped.
            if DROP_BACKGROUND_ONLY and not np.any(remapped != 0):
                continue

            rgb_out = output_rgb_dir / f"image_{dataset_id}_0_{new_idx}.png"
            mask_out = output_seg_dir / f"image_{dataset_id}_1_{new_idx}.png"

            Image.open(img_path).convert("RGB").save(rgb_out)
            Image.fromarray(remapped.astype(np.uint16), mode="I;16").save(mask_out)

            uniq = np.unique(remapped).astype(int).tolist()
            present_classes_str = ", ".join(map(str, uniq))

            # dominant foreground class for stratification (exclude 0)
            vals, cnts = np.unique(remapped, return_counts=True)
            fg = vals != 0
            if np.any(fg):
                fg_vals = vals[fg]
                fg_cnts = cnts[fg]
                dominant_fg = int(fg_vals[int(np.argmax(fg_cnts))])
            else:
                dominant_fg = 0

            metadata_records.append(
                {
                    "image_index": new_idx,
                    "art_style": art_style,
                    "artist": artist,
                    "has_mask": True,
                    "present_classes": present_classes_str,
                    "dominant_class": dominant_fg,  # used only for splitting
                }
            )
            new_idx += 1

        self.cached_metadata = metadata_records
        print("[DRAM Labeled] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path) -> None:
        base_dir = Path(base_dir)
        output_csv_path = base_dir / "class_names.csv"

        fieldnames = ["class_id", "class_name"]
        rows = [{"class_id": i, "class_name": name} for i, name in enumerate(self.NEW_CLASS_NAMES)]

        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        print(f"[DRAM Labeled] Created class_names.csv with {len(rows)} classes → {output_csv_path}")

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        if not self.cached_metadata:
            raise RuntimeError("[DRAM Labeled] Metadata cache not found. Run preprocess() first.")
        print("[DRAM Labeled] Using cached metadata to generate image meta data CSV...")

        raw_metadata = self.cached_metadata
        indices = np.arange(len(raw_metadata))
        stratify_labels = [rec["dominant_class"] for rec in raw_metadata]

        # Parse split
        try:
            parts = [int(p) for p in train_val_test_split.split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError()
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[DRAM Labeled] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        # 1) test split
        test_ratio = test_p / 100.0
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=42,
            stratify=stratify_labels,
        )

        # rare dominant classes are kept in train to avoid stratification errors.
        train_val_labels = [stratify_labels[i] for i in train_val_indices]
        label_counts = Counter(train_val_labels)

        rare_indices, common_indices = [], []
        for idx, label in zip(train_val_indices, train_val_labels):
            (rare_indices if label_counts[label] < 2 else common_indices).append(idx)

        common_labels = [stratify_labels[i] for i in common_indices]
        if len(common_indices) > 0 and len(set(common_labels)) > 1:
            val_ratio_adjusted = val_p / (train_p + val_p)
            common_train_indices, val_indices = train_test_split(
                common_indices,
                test_size=val_ratio_adjusted,
                random_state=42,
                stratify=common_labels,
            )
        else:
            common_train_indices, val_indices = common_indices, []

        train_indices = list(common_train_indices) + list(rare_indices)

        split_map = {i: "train" for i in train_indices}
        split_map.update({i: "val" for i in val_indices})
        split_map.update({i: "test" for i in test_indices})

        final_records = []
        for i, rec in enumerate(raw_metadata):
            rec2 = dict(rec)
            rec2["split"] = split_map.get(i, "unused")
            rec2.pop("dominant_class", None)  # dominant foreground class is used only for splitting and not written to metadata.
            final_records.append(rec2)

        fieldnames = ["image_index", "split", "art_style", "artist", "has_mask", "present_classes"]
        metadata_csv_path = Path(base_dir) / "image_meta_data.csv"

        with open(metadata_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(final_records)

        print(f"[DRAM Labeled] Created 'image_meta_data.csv' with split {train_p}:{val_p}:{test_p} → {metadata_csv_path}")
