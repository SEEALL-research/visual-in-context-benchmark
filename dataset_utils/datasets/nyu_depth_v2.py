import numpy as np
import os, csv, urllib.request
import h5py
from PIL import Image
from tqdm import tqdm
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import zipfile
import shutil
from scipy.io import loadmat

from .base import Dataset
from .registry import register_dataset

def download_and_extract(dest_dir: str | Path, url: str) -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    zip_url = url.rstrip("/") + "/archive/refs/heads/master.zip"

    tmp_zip = dest_dir / "tmp_repo.zip"
    urllib.request.urlretrieve(zip_url, tmp_zip)

    with zipfile.ZipFile(tmp_zip) as zf:
        zf.extractall(dest_dir)
        top = zf.namelist()[0].split("/")[0]  # e.g. nyuv2-python-toolkit-master

    tmp_zip.unlink(missing_ok=True)
    return (dest_dir / top)

TOOLKIT_DEFAULT_URL = "https://github.com/VainF/nyuv2-python-toolkit"

@register_dataset("nyu_depth_v2")
class NYU_Depth_V2(Dataset):
    """
    NYU Depth V2 -> semantic segmentation and depth estimation tasks:

    Task 0: RGB indoor scene image.
    Task 1: semantic segmentation mask with NYU40 class IDs.
    Task 2: raw depth map stored as NumPy array.

    Expected source layout:
      source_path/
        nyuv2-python-toolkit-master/
        nyu_depth_v2_labeled.mat
        labels40.mat
        classMapping40.mat

    Notes:
    - Source data contains aligned RGB images, metric depth maps, scene types,
      and NYU40 semantic labels.
    - RGB images are extracted from the official HDF5 `.mat` file and saved as PNGs.
    - Semantic masks are loaded from `labels40.mat` and saved as 16-bit PNGs to
      preserve integer class IDs.
    - Depth maps are saved as raw `.npy` arrays and encoded later by the task builder.
    - One sample corresponds to one aligned RGB, segmentation, and depth frame.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png/.npy
    - Metadata stores image index, split, scene type, and classes present in the
      segmentation mask.
    - Splits are stratified by scene type where possible; rare scene types in the
      train/val remainder are kept in train to avoid stratification failures.
    - class_names.csv is written from the NYU40 class mapping, with background as class 0.
    - Default split: 25:25:50.
    """

    def __init__(self, **kwargs):
        self.toolkit_url = kwargs.pop("toolkit_url", TOOLKIT_DEFAULT_URL)
        super().__init__(**kwargs)
        self.present_classes_per_image = None

    def download(self, dest_dir: str | Path) -> Path:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- main official mat ---
        main_mat = out_dir / "nyu_depth_v2_labeled.mat"
        if not main_mat.exists():
            print(f"[NYU Depth V2] Downloading from {self.url} -> {main_mat}")
            urllib.request.urlretrieve(self.url, main_mat)

        # --- toolkit mats (labels40 + mapping) ---
        labels40_path = out_dir / "labels40.mat"
        classmap_path = out_dir / "classMapping40.mat"

        if not (labels40_path.exists() and classmap_path.exists()):
            print(f"[NYU Depth V2] Downloading from {self.toolkit_url} -> {out_dir}")
            toolkit_root = download_and_extract(out_dir, self.toolkit_url)

            src_labels40 = next(Path(toolkit_root).rglob("labels40.mat"))
            src_classmap = next(Path(toolkit_root).rglob("classMapping40.mat"))

            shutil.copy2(src_labels40, labels40_path)
            shutil.copy2(src_classmap, classmap_path)

        print("[NYU Depth V2] Download complete.")
        return out_dir
    
    def add_to_dataset_info(self, csv_dir: str | Path, source_path: str | Path) -> None:
        super().add_to_dataset_info(csv_dir, source_path)
    
    def _source_root(self, source_path: str | Path) -> Path:
        p = Path(source_path)
        return p if p.is_dir() else p.parent

    def _find_required(self, source_path: str | Path, filename: str) -> Path:
        root = self._source_root(source_path)
        matches = list(root.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"Missing {filename} under {root}")
        return matches[0]
    
    def _read_h5_string(self, ref, h5_file):
        return ''.join(chr(c[0]) for c in h5_file[ref])

    def preprocess(self, base_dir, source_path):
        source_path = Path(source_path)
        main_mat = source_path / "nyu_depth_v2_labeled.mat"
        labels40_mat = source_path / "nyuv2-python-toolkit-master" / "labels40.mat"

        # labels40.mat provides the NYU40 segmentation masks.
        labels40 = loadmat(labels40_mat)["labels40"]

        image_dirs = sorted(
            [d for d in os.listdir(base_dir) if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
        )
        if len(image_dirs) != 3:
            raise RuntimeError(f"[NYU Depth V2] Expected 3 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split('_')[-2]

        output_rgb_dir = base_dir / image_dirs[0]
        output_segmentation_dir = base_dir / image_dirs[1]
        output_depth_dir = base_dir / image_dirs[2]

        # present_classes_per_image is filled during preprocessing and reused for metadata.
        present_classes_cache = []

        with h5py.File(main_mat, "r") as f:
            images_ds, depths_ds = f["images"], f["depths"]
            num_images = images_ds.shape[0]

            if labels40.shape[2] != num_images:
                raise RuntimeError(f"labels40 has {labels40.shape[2]} frames, but main mat has {num_images}")

            print(f"[NYU Depth V2] Using source path: {source_path}")
            print("[NYU Depth V2] Processing dataset...")
            for i in tqdm(range(num_images), desc="[NYU Depth V2] Processing images", unit="image"):
                img_rgb_raw = np.transpose(images_ds[i], (2, 1, 0))
                Image.fromarray(img_rgb_raw.astype(np.uint8)).save(
                    os.path.join(output_rgb_dir, f"image_{dataset_counter}_0_{i}.png")
                )

                mask40 = labels40[:, :, i]
                if mask40.shape == (640, 480):  # just in case
                    mask40 = mask40.T

                # masks are saved as I;16 to preserve integer class IDs.
                Image.fromarray(mask40.astype(np.uint16), mode="I;16").save(
                    os.path.join(output_segmentation_dir, f"image_{dataset_counter}_1_{i}.png")
                )

                depth_raw = depths_ds[i].T
                # depth maps are saved as .npy because depth is encoded dynamically later.
                np.save(os.path.join(output_depth_dir, f"image_{dataset_counter}_2_{i}.npy"), depth_raw)

                # present classes now for 0..40
                unique_classes = np.unique(mask40)
                present_classes_cache.append(", ".join(map(str, unique_classes)))

        self.present_classes_per_image = present_classes_cache
        print("[NYU Depth V2] Preprocessing complete.")

    
    def _mat_str(self, x) -> str:
        if isinstance(x, str):
            return x
        if isinstance(x, bytes):
            return x.decode("utf-8", errors="ignore")
        if isinstance(x, np.ndarray):
            if x.dtype.kind in ("U", "S"):
                return "".join(x.flatten().tolist()).strip()
            if x.dtype == np.object_ and x.size == 1:
                return self._mat_str(x.item())
            if np.issubdtype(x.dtype, np.integer):
                try:
                    return "".join(chr(int(c)) for c in x.flatten()).strip()
                except Exception:
                    return str(x)
        return str(x)
    
    def write_class_names_csv(self, base_dir: Path, source_path: Path) -> None:
        source_path = Path(source_path)
        classmap_mat = source_path / "nyuv2-python-toolkit-master" / "classMapping40.mat"

        cm = loadmat(classmap_mat)
        className = cm["className"]  # (1,40) object

        names_40 = [str(x[0]) if isinstance(x, np.ndarray) else str(x) for x in className.ravel()]

        class_names = ["background"] + names_40  # ids 0..40

        df_classes = pd.DataFrame({
            "class_id": range(len(class_names)),
            "class_name": class_names
        })

        out_csv = os.path.join(base_dir, "class_names.csv")
        df_classes.to_csv(out_csv, index=False)
        print(f"[NYU Depth V2] Created class_names.csv with {len(df_classes)} classes -> {out_csv}")

    def write_image_meta_data_csv(self, base_dir: str | Path, source_path: str | Path, train_val_test_split: str) -> None:
        mat_file_path = Path(source_path) / "nyu_depth_v2_labeled.mat"
        print("[NYU Depth V2] Using cached metadata to generate image meta data CSV...")
        with h5py.File(mat_file_path, 'r') as f:
            num_images = f['images'].shape[0]
            indices = np.arange(num_images)
            scene_types = [self._read_h5_string(f['sceneTypes'][0, i], f) for i in range(num_images)]

            try:
                parts = [int(p) for p in train_val_test_split.split(':')]
                if len(parts) != 3 or sum(parts) != 100: raise ValueError()
                train_p, val_p, test_p = parts
            except ValueError:
                print(f"[NYU Depth V2] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
                train_p, val_p, test_p = 25, 25, 50

            # 1. First split (stratified): This is safe and remains unchanged
            test_ratio = test_p / 100.0
            train_val_indices, test_indices = train_test_split(
                indices, test_size=test_ratio, random_state=42, stratify=scene_types
            )
            
        
            train_val_labels = [scene_types[i] for i in train_val_indices]
            label_counts = Counter(train_val_labels)

            # rare scene types are kept in train to avoid stratification failures.
            rare_indices = []
            common_indices = []
            for idx, label in zip(train_val_indices, train_val_labels):
                if label_counts[label] < 2:
                    rare_indices.append(idx)
                else:
                    common_indices.append(idx)
            
            # Perform the second split ONLY on the common classes, which is now safe
            common_labels = [scene_types[i] for i in common_indices]
            if len(common_indices) > 0 and len(set(common_labels)) > 1:
                val_ratio_adjusted = val_p / (train_p + val_p)
                common_train_indices, val_indices = train_test_split(
                    common_indices, test_size=val_ratio_adjusted, random_state=42, stratify=common_labels
                )
            else: # Handle edge case where no common classes are left to split
                common_train_indices = common_indices
                val_indices = []

            # The final training set is the stratified part + all the rare samples
            train_indices = common_train_indices + rare_indices

            # Create the final split mapping
            split_map = {i: "train" for i in train_indices}
            split_map.update({i: "val" for i in val_indices})
            split_map.update({i: "test" for i in test_indices})
            
            metadata = [{
                "image_index": i,
                "scene_type": scene_types[i],
                "split": split_map.get(i),
                "present_classes": self.present_classes_per_image[i]
            } for i in indices]

        df_meta = pd.DataFrame(metadata)[["image_index", "split", "scene_type", "present_classes"]]
        out_csv = os.path.join(base_dir, "image_meta_data.csv")
        df_meta.to_csv(out_csv, index=False)
        print(f"[NYU Depth V2] Created image_meta_data.csv with stratified split {train_p}:{val_p}:{test_p} -> {out_csv}")