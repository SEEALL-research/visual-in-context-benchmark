from .base import Dataset
from .registry import register_dataset

import os
import tqdm
import urllib.request
from zipfile import ZipFile
from pathlib import Path
from scipy.io import loadmat

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


@register_dataset("dme_duke_seg")
class DMEDukeSeg(Dataset):
    """
    DME Duke (Seg) -> binary segmentation task:

    Task 0: OCT B-scan grayscale image (uint8 PNG).
    Task 1: binary fluid/cyst mask.

    Expected source layout (after extraction):
      source_path/
        2015_BOE_Chiu/
          Subject_*.mat   (volumetric OCT + manualFluid1 + manualLayers1)

    Notes:
    - Source is a set of MATLAB .mat volumes; each volume contains multiple
      2D B-scan slices and associated layer/fluid annotations.
    - Only slices with at least one non-zero fluid pixel are kept.
    - One sample corresponds to one B-scan slice from one subject volume.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Per-sample metadata (subject_id, slice_index, fluid stats) is cached in
      self.cached_metadata after preprocess().
    - Metadata stores subject ID, slice index, fluid statistics, missing layer annotation fraction
      and present classes.
    - Splits are subject-aware, so all slices from one subject remain in the same split 
      to avoid subject leakage
    - Default split: 25:25:50
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir: str | Path) -> Path:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        zip_filename = Path(self.url).name
        extracted_dir = out_dir / "2015_BOE_Chiu"

        if extracted_dir.exists() and any(extracted_dir.iterdir()):
            print(f"[DME Duke (Seg)] Already exists: {extracted_dir}")
            return extracted_dir

        zip_path = out_dir / zip_filename
        print(f"[DME Duke (Seg)] Downloading from {self.url} -> {zip_path}")

        try:
            with urllib.request.urlopen(self.url) as response, open(zip_path, "wb") as out_file:
                total_size = int(response.info().get("Content-Length", 0))
                with tqdm.tqdm(total=total_size, unit="B", unit_scale=True, unit_divisor=1024, desc=zip_filename) as pbar:
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        pbar.update(len(chunk))

            print("[DME Duke (Seg)] Download complete.")
            print(f"[DME Duke (Seg)] Extracting {zip_path} -> {out_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=out_dir)
            print("[DME Duke (Seg)] Extraction complete.")
        finally:
            if zip_path.exists():
                zip_path.unlink()

        if not extracted_dir.exists():
            raise FileNotFoundError(f"Extraction failed: Expected directory '{extracted_dir}' not found.")
        return extracted_dir

    def preprocess(self, base_dir, source_path):
        base_dir = Path(base_dir)
        source_path = Path(source_path) / "2015_BOE_Chiu"

        image_dirs = sorted([d for d in os.listdir(base_dir) if d.startswith("images_") and (base_dir / d).is_dir()])
        if len(image_dirs) != 2:
            raise RuntimeError(f"[DME Duke (Seg)] Expected 2 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split("_")[-2]
        out_img_dir = base_dir / image_dirs[0]
        out_lbl_dir = base_dir / image_dirs[1]

        metadata_records = []
        image_counter = 0
        print(f"[DME Duke (Seg)] Using source path: {source_path}")
        print("[DME Duke (Seg)] Processing dataset...")

        for mat_file_path in tqdm.tqdm(sorted(list(source_path.glob("Subject_*.mat"))), desc="[DME Duke (Seg)] Processing subjects", unit="subject"):
            subject_id = mat_file_path.stem
            data = loadmat(mat_file_path)

            images_vol = data["images"]
            fluid_vol  = data["manualFluid1"]  # manualFluid1 is used to build the binary segmentation mask.
            layers_vol = data["manualLayers1"]  # manualLayers1 is only used for metadata, not for the segmentation target.

            num_slices = images_vol.shape[2]

            for i in range(num_slices):
                fluid_slice = fluid_vol[:, :, i]
                fluid_slice_no_nan = np.nan_to_num(fluid_slice, nan=0.0)
                fluid_pixel_count = int((fluid_slice_no_nan > 0).sum())

                # slices without fluid are skipped.
                if fluid_pixel_count == 0:
                    continue

                image_slice = images_vol[:, :, i]
                Image.fromarray(image_slice.astype(np.uint8)).save(
                    out_img_dir / f"image_{dataset_counter}_0_{image_counter}.png"
                )

                # all non-zero fluid labels are collapsed into class 1.
                fluid_sem = (fluid_slice_no_nan > 0).astype(np.uint8)
                Image.fromarray(fluid_sem, mode="L").save(
                    out_lbl_dir / f"image_{dataset_counter}_1_{image_counter}.png"
                )

                total_pixels = int(image_slice.size)
                # Calculate fluid statistics
                fluid_area_fraction = fluid_pixel_count / total_pixels if total_pixels > 0 else 0.0

                layers_slice = layers_vol[:, :, i]
                missing_layer_data_fraction = float(np.isnan(layers_slice).sum() / layers_slice.size) if layers_slice.size > 0 else 0.0

                # num_cysts counts non-zero fluid IDs if manualFluid1 stores instance IDs, otherwise it acts as a fluid-presence proxy.
                unique_ids = np.unique(fluid_slice_no_nan)
                num_cysts = int((len(unique_ids) - 1) if 0 in unique_ids else len(unique_ids))

                metadata_records.append({
                    "image_index": image_counter,
                    "subject_id": subject_id,
                    "slice_index": i,
                    "num_cysts": num_cysts,
                    "fluid_area_fraction": fluid_area_fraction,
                    "missing_layer_data_fraction": missing_layer_data_fraction,
                    "present_classes": "1",  # present_classes is always "1" after filtering.
                })

                image_counter += 1

        self.cached_metadata = metadata_records
        print("[DME Duke (Seg)] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path):
        base_dir = Path(base_dir)
        out = base_dir / "class_names.csv"

        df = pd.DataFrame([
            {"class_id": 0, "class_name": "background"},
            {"class_id": 1, "class_name": "fluid"},
        ])
        df.to_csv(out, index=False)

        print(f"[DME Duke (Seg)] Wrote class names -> {out}")
        return out


    def write_image_meta_data_csv(self, base_dir: str, source_path: str, train_val_test_split: str) -> None:
        if self.cached_metadata is not None:
            print("[DME Duke (Seg)] Using cached metadata to generate image meta data CSV...")
        else:
            raise RuntimeError(
                "[DME Duke (Seg)] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )

        base_dir = Path(base_dir)
        df = pd.DataFrame(self.cached_metadata)

        # subject-level splitting prevents train/val/test leakage.
        try:
            parts = [int(p) for p in train_val_test_split.split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError()
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[DME Duke (Seg)] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        subject_df = df.groupby("subject_id")["fluid_area_fraction"].mean().reset_index()

        n_bins = 3
        strata = None
        while n_bins > 1:
            try:
                # severity bins are used only when enough subjects per bin are available.
                subject_df["severity_bin"] = pd.qcut(subject_df["fluid_area_fraction"], q=n_bins, labels=False, duplicates="drop")
                bc = subject_df["severity_bin"].value_counts()
                if bc.min() >= 2:
                    strata = subject_df["severity_bin"]
                    break
                n_bins -= 1
            except Exception:
                n_bins -= 1

        all_subjects = subject_df["subject_id"]
        test_ratio = test_p / 100.0

        train_val_subjects, test_subjects = train_test_split(
            all_subjects, test_size=test_ratio, random_state=42, stratify=strata
        )

        train_val_strata = None
        if strata is not None:
            train_val_strata = subject_df[subject_df["subject_id"].isin(train_val_subjects)]["severity_bin"]
            if train_val_strata.value_counts().min() < 2:
                train_val_strata = None

        # validation ratio is computed relative to the train+val remainder.
        val_ratio_adjusted = val_p / (train_p + val_p)
        train_subjects, val_subjects = train_test_split(
            train_val_subjects, test_size=val_ratio_adjusted, random_state=42, stratify=train_val_strata
        )

        subject_to_split = {sub: "train" for sub in train_subjects}
        subject_to_split.update({sub: "val" for sub in val_subjects})
        subject_to_split.update({sub: "test" for sub in test_subjects})
        df["split"] = df["subject_id"].map(subject_to_split)

        cols = [
            "image_index", "split", "subject_id", "slice_index",
            "num_cysts", "fluid_area_fraction", "missing_layer_data_fraction",
            "present_classes",
        ]
        out = base_dir / "image_meta_data.csv"
        df.to_csv(out, index=False, columns=cols)
        print(f"[DME Duke (Seg)] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} -> {out}")
