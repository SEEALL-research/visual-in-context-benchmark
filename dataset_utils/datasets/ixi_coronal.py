from pathlib import Path
import csv
import shutil
import urllib.request
import urllib.error
import tarfile

import numpy as np
import tqdm
import nibabel as nib
import os
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split

from .base import Dataset
from .registry import register_dataset


@register_dataset("ixi_coronal")
class IXICoronal(Dataset):
    """
    IXI is used as a medical modality-transfer dataset.
    The class extracts one representative 2D slice per subject from paired T2 and PD MRI volumes.
    It is converted into 2 benchmark-style image-to-image tasks:
      Task 0: T2 MRI slice.
      Task 1: PD MRI slice.

    Expected source layout:
    source_path/
        IXI/
        T2/
            IXI*.nii or IXI*.nii.gz
        PD/
            IXI*.nii or IXI*.nii.gz
        IXI.xls  (optional patient metadata)
    
    The specific view is:
      - `IXI_Coronal`: coronal slice.

    - One sample corresponds to one subject with both T2 and PD volumes.
    - Only subjects available in both modalities are processed.
    - A representative coronal slice is selected from the T2 volume based on
      foreground extent, and the corresponding slice index is mapped to the PD volume.
    - Slices are intensity-normalized to uint8 and saved as 3-channel grayscale PNGs.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Per-sample metadata is cached in self.cached_metadata after preprocess().
    - Metadata stores subject ID, patient ID, hospital, view, and optional IXI
      spreadsheet fields.
    - Train/val/test splitting is random over processed subject samples.
    - class_names.csv is skipped because this is an image-to-image task.
    - Default split: 25:25:50.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir: str | Path) -> Path:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        extracted_root = out_dir / "IXI"
        extracted_root.mkdir(parents=True, exist_ok=True)

        base_url = str(self.url)
        if not base_url.endswith("/"):
            base_url += "/"

        files = ["IXI-T2.tar", "IXI-PD.tar", "IXI.xls"]

        for fname in files:
            url = base_url + fname

            if fname.lower().endswith((".xls", ".xlsx")):
                dst = extracted_root / fname
                if dst.exists():
                    print(f"[IXI Coronal] Skipping {fname} (already exists)")
                    continue
                print(f"[IXI Coronal] Downloading {url} → {dst}")
                try:
                    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
                        shutil.copyfileobj(r, f)
                except urllib.error.HTTPError as e:
                    print(f"[IXI Coronal] WARNING: {fname} HTTP {e.code} (skipping)")
                continue

            modality = fname.replace("IXI-", "").replace(".tar", "")
            modality_dir = extracted_root / modality
            modality_dir.mkdir(parents=True, exist_ok=True)

            marker = modality_dir / ".download_complete"
            if marker.exists():
                print(f"[IXI Coronal] Skipping {fname} (already extracted)")
                continue

            archive_path = out_dir / fname
            print(f"[IXI Coronal] Downloading {url} → {archive_path}")
            try:
                with urllib.request.urlopen(url) as r, open(archive_path, "wb") as f:
                    shutil.copyfileobj(r, f)
                print("[IXI Coronal] Download complete.")
                print(f"[IXI Coronal] Extracting {archive_path} → {modality_dir}")
                with tarfile.open(archive_path, "r:*") as t:
                    t.extractall(modality_dir)
                print("[IXI Coronal] Extraction complete.")
                marker.write_text("ok\n")

            except (urllib.error.HTTPError, tarfile.ReadError) as e:
                print(f"[IXI Coronal] WARNING: failed {fname}: {e} (keeping {archive_path} for inspection)")
                continue
            finally:
                if marker.exists() and archive_path.exists():
                    archive_path.unlink()

        return extracted_root

    def preprocess(self, base_dir, source_path) -> None:
        base_dir = Path(base_dir)
        source_path = Path(source_path)

        TASK_MAP = {"T2": 0, "PD": 1}

        image_dirs = sorted([d for d in os.listdir(base_dir) if d.startswith("images_") and (base_dir / d).is_dir()])
        if not image_dirs:
            raise RuntimeError(f"[IXI Coronal] No images_* folders found under {base_dir}")
        dir0 = next((d for d in image_dirs if d.endswith("_0")), image_dirs[0])
        dataset_counter = int(dir0.split("_")[-2])

        out_t2 = base_dir / f"images_{dataset_counter}_0"
        out_pd = base_dir / f"images_{dataset_counter}_1"
        out_t2.mkdir(parents=True, exist_ok=True)
        out_pd.mkdir(parents=True, exist_ok=True)

        def load_vol(p: Path):
            try:
                img = nib.load(str(p))
                data = img.get_fdata(dtype=np.float32)
                if data.ndim == 4:
                    data = data[..., 0]
                return data if data.ndim == 3 else None
            except Exception as e:
                print(f"[IXI Coronal] SKIP {p}: {type(e).__name__}: {e}")
                return None

        def scale_u8(x: np.ndarray) -> np.ndarray:
            # intensity scaling uses non-zero percentile clipping.
            nz = x[x > 0]
            lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99)) if nz.size else (float(x.min()), float(x.max()))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = 0.0, 1.0
            return ((np.clip(x, lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)

        def best_coronal_y(vol: np.ndarray) -> int:
            # representative slice selection uses the slice with largest foreground support.
            nz = vol[vol > 0]
            if nz.size == 0:
                return vol.shape[1] // 2
            thr = np.percentile(nz, 10)
            return int(np.argmax((vol > thr).sum(axis=(0, 2))))

        def parse_patient(p: Path):
            stem = p.name[:-7] if p.name.endswith(".nii.gz") else (p.name[:-4] if p.name.endswith(".nii") else p.name)
            parts = stem.split("-")
            sid = parts[0]
            hosp = parts[1] if len(parts) > 1 else ""
            pid = int(sid.replace("IXI", "")) if sid.startswith("IXI") else -1
            return sid, pid, hosp

        def index_mod(dirp: Path):
            out = {}
            for p in sorted(dirp.glob("*.nii")) + sorted(dirp.glob("*.nii.gz")):
                # masks/brain files are ignored when indexing volumes.
                if "mask" in p.name.lower() or "brain" in p.name.lower():
                    continue
                sid = p.name.split("-")[0]
                out[sid] = p
            return out

        root = source_path / "IXI" if (source_path / "IXI").exists() else source_path
        t2_dir = root / "T2"
        pd_dir = root / "PD"
        if not t2_dir.exists() or not pd_dir.exists():
            raise RuntimeError(f"[IXI Coronal] Expected {t2_dir} and {pd_dir} to exist")

        # IXI.xls metadata is optional and merged when available.
        meta_by_id = {}
        xls_path = root / "IXI.xls"
        if xls_path.exists():
            try:
                df = pd.read_excel(xls_path)
                if "IXI_ID" in df.columns:
                    df = df.dropna(subset=["IXI_ID"]).copy()
                    df["IXI_ID"] = df["IXI_ID"].astype(int)
                    meta_by_id = {int(r["IXI_ID"]): r.to_dict() for _, r in df.iterrows()}
            except Exception as e:
                print(f"[IXI Coronal] WARNING: XLS read failed: {type(e).__name__}: {e}")

        t2_files = index_mod(t2_dir)
        pd_files = index_mod(pd_dir)
        # T2 and PD are paired by subject ID.
        sids = sorted(set(t2_files) & set(pd_files))
        print(f"[IXI Coronal] Using source path: {source_path}")
        print("[IXI Coronal] Processing dataset...")

        records = []
        sample_index = 0

        for sid in tqdm.tqdm(sids, desc="[IXI Coronal] Processing images for each subject", unit="subject"):
            t2_path = t2_files[sid]
            pd_path = pd_files[sid]

            t2_vol = load_vol(t2_path)
            pd_vol = load_vol(pd_path)
            if t2_vol is None or pd_vol is None:
                continue

            y_t2 = best_coronal_y(t2_vol)
            # PD slice index is mapped proportionally from the selected T2 slice.
            y_pd = int(round(y_t2 / max(t2_vol.shape[1] - 1, 1) * max(pd_vol.shape[1] - 1, 1)))

            _, pid, hosp = parse_patient(t2_path)

            for vol, y, out_dir, tid in [
                (t2_vol, y_t2, out_t2, TASK_MAP["T2"]),
                (pd_vol, y_pd, out_pd, TASK_MAP["PD"]),
            ]:
                sl = vol[:, y, :]
                img = scale_u8(sl).T
                rgb = np.stack([img, img, img], axis=-1)
                Image.fromarray(rgb).save(
                    out_dir / f"image_{dataset_counter}_{tid}_{sample_index}.png",
                    compress_level=1,
                    optimize=False,
                )

            rec = {"image_index": sample_index, "subject_id": sid, "patient_id": pid, "hospital": hosp, "view": "coronal"}
            if pid in meta_by_id:
                for k, v in meta_by_id[pid].items():
                    if k not in rec:
                        rec[k] = v

            records.append(rec)
            sample_index += 1

        self.cached_metadata = records
        print(f"[IXI Coronal] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path):
        # IXI modality transfer has no segmentation classes.
        print("[IXI Coronal] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        raw_metadata = self.cached_metadata
        if raw_metadata is None:
            raise RuntimeError("[IXI Coronal] Metadata cache not found. Run preprocess() first.")

        print("[IXI Coronal] Using cached metadata to generate image meta data CSV...")

        indices = np.arange(len(raw_metadata))

        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError()
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[IXI Coronal] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        test_ratio = test_p / 100.0
        train_val_idx, test_idx = train_test_split(indices, test_size=test_ratio, random_state=42, shuffle=True)

        val_ratio_adj = val_p / max(train_p + val_p, 1)
        train_idx, val_idx = train_test_split(train_val_idx, test_size=val_ratio_adj, random_state=42, shuffle=True)

        split_map = {int(i): "train" for i in train_idx}
        split_map.update({int(i): "val" for i in val_idx})
        split_map.update({int(i): "test" for i in test_idx})

        all_keys = set()
        for r in raw_metadata:
            all_keys.update(r.keys())

        preferred = ["image_index", "split", "subject_id", "patient_id", "hospital", "view"]
        rest = [k for k in sorted(all_keys) if k not in set(preferred)]
        fieldnames = preferred + rest
        if "split" not in fieldnames:
            fieldnames.insert(1, "split")

        out_rows = []
        for i, r in enumerate(raw_metadata):
            row = dict(r)
            row["image_index"] = int(row.get("image_index", i))
            row["split"] = split_map.get(int(i), "unused")
            # metadata fields are made CSV-friendly before writing.
            for k, v in list(row.items()):
                if isinstance(v, (list, dict, tuple, set)):
                    row[k] = str(v)
            out_rows.append(row)

        metadata_csv_path = Path(base_dir) / "image_meta_data.csv"
        with open(metadata_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(out_rows)

        print(f"[IXI Coronal] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} → {metadata_csv_path}")
