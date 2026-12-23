from pathlib import Path
import csv
import os
import shutil
from zipfile import ZipFile
import urllib.request
import tqdm
import numpy as np
from sklearn.model_selection import train_test_split
from PIL import Image

from .base import Dataset
from .registry import register_dataset


@register_dataset("deep_crack")
class DeepCrack(Dataset):
    """
    DeepCrack (crack segmentation) -> edge detection task:

    Task 0: RGB image (copied as PNG).
    Task 1: Binary crack label (grayscale PNG; crack pixels = 255, background = 0).

    Expected source layout (after extraction):
      source_path/
        DeepCrack-master/
          dataset/
            DeepCrack.zip  (extracted in-place to produce)
              train_img/   *.jpg
              test_img/    *.jpg
              train_lab/   *.png
              test_lab/    *.png

    Notes:
    - One sample corresponds to one paired image and crack-label file.
    - Both the original train and test splits are merged, then re-split.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Train/val/test split is random (no stratification).
    - Default split: 25:25:50.
    - The task is evaluated as a binary edge/crack prediction task, not as semantic segmentation.
    - class_names.csv is skipped because no semantic class palette is needed.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def download(self, dest_dir: str | Path) -> Path:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        repo_root = out_dir / "DeepCrack-master"

        if not repo_root.exists():
            zip_path = out_dir / "Deep_Crack_Repo.zip"
            print(f"[DeepCrack] Downloading from {self.url} → {zip_path}")

            try:
                with urllib.request.urlopen(self.url) as response, open(zip_path, "wb") as out_file:
                    shutil.copyfileobj(response, out_file)
                print("[DeepCrack] Download complete.")

                print(f"[DeepCrack] Extracting {zip_path} → {out_dir}")
                with ZipFile(zip_path, "r") as zf:
                    zf.extractall(path=out_dir)
                print("[DeepCrack] Repository extraction complete.")

                if repo_root.exists():
                    print(f"[DeepCrack] Found expected repository folder: {repo_root}")
                else:
                    extracted_dirs = [
                        p for p in out_dir.iterdir()
                        if p.is_dir() and p.name != "deep_crack"
                    ]

                    if not extracted_dirs:
                        raise RuntimeError(
                            f"[DeepCrack] No extracted repository directory found in {out_dir}. "
                            f"Contents: {[p.name for p in out_dir.iterdir()]}"
                        )

                    extracted_root = max(extracted_dirs, key=lambda p: p.stat().st_mtime)

                    if repo_root.exists():
                        shutil.rmtree(repo_root)

                    extracted_root.rename(repo_root)
                    print(f"[DeepCrack] Renamed {extracted_root} → {repo_root}")

            finally:
                if zip_path.exists():
                    print(f"[DeepCrack] Cleaning up by removing {zip_path}")
                    zip_path.unlink()
        else:
            print(f"[DeepCrack] Repository already exists: {repo_root}")

        deepcrack_zip = repo_root / "dataset" / "DeepCrack.zip"
        if not deepcrack_zip.exists():
            raise FileNotFoundError(
                f"[DeepCrack] Expected DeepCrack.zip at {deepcrack_zip} but not found."
            )

        expected_dirs = [
            repo_root / "dataset" / "train_img",
            repo_root / "dataset" / "test_img",
            repo_root / "dataset" / "train_lab",
            repo_root / "dataset" / "test_lab",
        ]

        if all(p.exists() for p in expected_dirs):
            print("[DeepCrack] Internal dataset already extracted.")
            return repo_root

        print(f"[DeepCrack] Extracting {deepcrack_zip} → {deepcrack_zip.parent}")
        with ZipFile(deepcrack_zip, "r") as zf:
            zf.extractall(path=deepcrack_zip.parent)

        print("[DeepCrack] Extraction complete.")
        return repo_root

    def _find_split_dirs(self, deepcrack_extract_dir: Path) -> dict[str, Path]:
        # Locate train_img, test_img, train_lab, and test_lab after extraction.
        wanted = {"train_img", "test_img", "train_lab", "test_lab"}
        found: dict[str, Path] = {}

        for root, dirs, _files in os.walk(deepcrack_extract_dir):
            for d in dirs:
                if d in wanted and d not in found:
                    found[d] = Path(root) / d
            if len(found) == len(wanted):
                break

        missing = wanted - set(found.keys())
        if missing:
            raise FileNotFoundError(
                f"[DeepCrack] Missing folders {sorted(missing)} under {deepcrack_extract_dir}"
            )
        return found

    def _index_files_by_stem(self, folder: Path) -> dict[str, Path]:
        # Pair images and labels by filename stem.
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        out = {}
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                out[p.stem] = p
        return out

    def preprocess(self, base_dir, source_path) -> None:
        base_dir = Path(base_dir)

        image_dirs = sorted(
            [d for d in os.listdir(base_dir)
             if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
        )
        if len(image_dirs) < 2:
            raise RuntimeError(
                f"[DeepCrack] Expected at least 2 task folders under {base_dir}, found {image_dirs}"
            )

        dataset_counter = image_dirs[0].split("_")[-2]
        output_rgb_dir = base_dir / image_dirs[0]
        output_label_dir = base_dir / image_dirs[1]

        repo_root = Path(source_path)
        deepcrack_extract_dir = repo_root / "DeepCrack-master" / "dataset"

        split_dirs = self._find_split_dirs(deepcrack_extract_dir)
        train_img_dir = split_dirs["train_img"]
        test_img_dir  = split_dirs["test_img"]
        train_lab_dir = split_dirs["train_lab"]
        test_lab_dir  = split_dirs["test_lab"]

        print(f"[DeepCrack] Using source path: {deepcrack_extract_dir}")
        print("[DeepCrack] Processing dataset...")

        train_imgs = self._index_files_by_stem(train_img_dir)
        train_labs = self._index_files_by_stem(train_lab_dir)
        test_imgs  = self._index_files_by_stem(test_img_dir)
        test_labs  = self._index_files_by_stem(test_lab_dir)

        # Merge original train and test pairs before re-splitting at the benchmark level.
        pairs: list[dict] = []
        def add_pairs(img_map: dict[str, Path], lab_map: dict[str, Path], source_split: str):
            common = sorted(set(img_map.keys()) & set(lab_map.keys()))
            missing_lab = sorted(set(img_map.keys()) - set(lab_map.keys()))
            missing_img = sorted(set(lab_map.keys()) - set(img_map.keys()))
            if missing_lab:
                raise FileNotFoundError(
                    f"[DeepCrack] Missing labels for {len(missing_lab)} {source_split} image(s). "
                    f"Example: {missing_lab[0]}"
                )
            if missing_img:
                raise FileNotFoundError(
                    f"[DeepCrack] Missing images for {len(missing_img)} {source_split} label(s). "
                    f"Example: {missing_img[0]}"
                )
            for stem in common:
                pairs.append({
                    "stem": stem,
                    "img_path": img_map[stem],
                    "lab_path": lab_map[stem],
                    "source_split": source_split,
                })

        add_pairs(train_imgs, train_labs, "train")
        add_pairs(test_imgs, test_labs, "test")

        if not pairs:
            raise RuntimeError("[DeepCrack] No image/label pairs found.")

        print(f"[DeepCrack] Found {len(pairs)} paired samples. Copying + normalizing filenames...")

        for i, rec in enumerate(tqdm.tqdm(pairs, desc="[DeepCrack] Processing images", unit="image")):
            img_path = rec["img_path"]
            lab_path = rec["lab_path"]

            rgb_out_name = f"image_{dataset_counter}_0_{i}.png"
            lab_out_name = f"image_{dataset_counter}_1_{i}.png"

            Image.open(img_path).convert("RGB").save(output_rgb_dir / rgb_out_name)
            # Preserve the original binary label without mode conversion.
            Image.open(lab_path).save(output_label_dir / lab_out_name)

        print("[DeepCrack] Preprocessing complete.")
        
    
    def write_class_names_csv(self, base_dir, source_path):
        print("[DeepCrack] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        print("[DeepCrack] Generating image meta data CSV...")

        base_dir = Path(base_dir)

        image_dirs = sorted(
            [d for d in os.listdir(base_dir)
            if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
        )
        if len(image_dirs) < 1:
            raise RuntimeError(f"[DeepCrack] Expected at least 2 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split("_")[-2]
        rgb_dir = base_dir / f"images_{dataset_counter}_0"
        rgb_files = sorted(rgb_dir.glob(f"image_{dataset_counter}_0_*.png"))
        n = len(rgb_files)
        if n == 0:
            raise RuntimeError(f"[DeepCrack] No processed RGB images found in {rgb_dir}")

        indices = np.arange(n)


        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError
            train_p, val_p, test_p = parts
        except Exception:
            print(f"[DeepCrack] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        train_ratio = train_p / 100.0
        val_ratio = val_p / 100.0
        test_ratio = test_p / 100.0

        if test_ratio > 0:
            tmp_idx, test_idx = train_test_split(
                indices,
                test_size=test_ratio,
                random_state=42,
                shuffle=True,
            )
        else:
            tmp_idx, test_idx = indices, np.array([], dtype=int)

        # val fraction is computed relative to the train+val remainder, not the full dataset.
        if val_ratio == 0:
            train_idx, val_idx = tmp_idx, np.array([], dtype=int)
        elif train_ratio == 0:
            train_idx, val_idx = np.array([], dtype=int), tmp_idx
        else:
            denom = (train_ratio + val_ratio)
            if denom <= 0:
                train_idx, val_idx = tmp_idx, np.array([], dtype=int)
            else:
                val_size_rel = val_ratio / denom
                train_idx, val_idx = train_test_split(
                    tmp_idx,
                    test_size=val_size_rel,
                    random_state=42,
                    shuffle=True,
                )

        split_map = {int(i): "train" for i in train_idx}
        split_map.update({int(i): "val" for i in val_idx})
        split_map.update({int(i): "test" for i in test_idx})

        rows = [{"image_index": i, "split": split_map[i]} for i in range(n)]

        metadata_csv_path = Path(base_dir) / "image_meta_data.csv"
        fieldnames = ["image_index", "split"]

        with open(metadata_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        print(
            f"[DeepCrack] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} -> {metadata_csv_path}"
        )