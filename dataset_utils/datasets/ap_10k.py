import os
import json
import re
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import csv
import requests
import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from collections import Counter as _Counter

from .base import Dataset
from .registry import register_dataset


@register_dataset("ap_10k")
class AP10K(Dataset):
    """
    AP-10K -> object detection and keypoint detection tasks of different animal species

    Task 0: RGB image (sampled)
    Task 1: Bounding-box image (filled red rectangle on black background)
    Task 2: Keypoints image (red dots on black background)

    Expected source layout (typical AP-10K release / mmpose convention):
      source_path/
        annotations/
          ap10k-train-split1.json
          ap10k-val-split1.json
          ap10k-test-split1.json
          (or any ap10k*.json)
        data/
          <file_name from COCO json>

    Notes:
    - We sample up to `per_class_min` annotation-instances per species (category).
      (One sample == one COCO annotation; RGB is the full image.)
    - Output filenames follow your convention:
        image_<dataset_counter>_<task_id>_<global_index>.png
    - We cache per-sample metadata in `cached_metadata` for split CSV creation.
    Splits are created at category/species level to avoid category leakage.
    - We filter out multi-animal images so each sample corresponds to one animal instance
    - We filter out samples with too few keypoints
    
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir: str | Path) -> Path:
        """
        Download AP-10K via gdown (Google Drive link expected),
        extract, then return the detected dataset root.
        """
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        existing = self._find_ap10k_root_if_exists(out_dir)
        if existing is not None:
            print(f"[AP10K] Already exists: {existing}")
            return existing

        url = getattr(self, "url", None)
        if not url:
            raise RuntimeError(
                "[AP10K] Missing self.url. Provide the Google Drive link, e.g. "
                "'https://drive.google.com/file/d/<ID>/view'."
            )

        # Lazy import: gdown is only required when AP-10K is used.
        try:
            import gdown
        except Exception as e:
            raise RuntimeError(
                "[AP10K] gdown is required. Install with: pip install --user gdown"
            ) from e

        # Use a stable archive name; the Google Drive link serves a zip.
        archive_path = out_dir / "ap10k.zip"

        print(f"[AP10K] Downloading (gdown) from {url} → {archive_path}")
        ok_path = gdown.download(str(url), str(archive_path), quiet=False, fuzzy=True)
        if not ok_path or not archive_path.exists():
            raise RuntimeError("[AP10K] gdown download failed (no file written).")

        # Extract
        if zipfile.is_zipfile(archive_path):
            print(f"[AP10K] Extracting zip {archive_path.name} → {out_dir}")
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(path=out_dir)
        elif tarfile.is_tarfile(archive_path):
            print(f"[AP10K] Extracting tar {archive_path.name} → {out_dir}")
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(path=out_dir)
        else:
            raise RuntimeError(f"[AP10K] Downloaded file is not a zip/tar: {archive_path}")

        try:
            archive_path.unlink()
        except Exception:
            pass

        root = self._find_ap10k_root(out_dir)
        print(f"[AP10K] Download complete.")
        return root

    @staticmethod
    def _find_ap10k_root_if_exists(out_dir: Path) -> Path | None:
        cands = [
            out_dir / "ap-10k",
            out_dir / "AP-10K",
            out_dir / "AP-10K-main",
            out_dir / "ap10k",
            out_dir,
        ]

        def _has_jsons(p: Path) -> bool:
            return any(p.glob("ap10k-*.json")) or any(p.glob("ap10k*.json"))

        for c in cands:
            if not c.exists():
                continue
            if (c / "data").is_dir() and _has_jsons(c):
                return c
            if (c / "annotations").is_dir() and ((c / "data").is_dir() or (c / "images").is_dir()):
                if _has_jsons(c / "annotations") or any((c / "annotations").glob("*.json")):
                    return c

        # Fallback: scan recursively for a data/ directory paired with AP-10K JSONs.
        for p in out_dir.rglob("data"):
            root = p.parent
            if _has_jsons(root):
                return root
            ann = root / "annotations"
            if ann.is_dir() and ( _has_jsons(ann) or any(ann.glob("*.json")) ):
                return root

        return None

    @classmethod
    def _find_ap10k_root(cls, out_dir: Path) -> Path:
        found = cls._find_ap10k_root_if_exists(out_dir)
        if found is None:
            raise RuntimeError(
                "[AP10K] Could not find dataset root containing 'annotations/' and ('data/' or 'images/')."
            )
        return found

    @staticmethod
    def _load_coco_jsons(json_paths: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
        images_by_id: dict[int, dict] = {}
        cats_by_id: dict[int, dict] = {}
        annotations: list[dict] = []

        for p in tqdm(json_paths, desc="[AP10K] Loading COCO JSONs", unit="json"):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)

            anns = d.get("annotations", []) or []
            if len(anns) == 0:
                continue

            for img in d.get("images", []) or []:
                if "id" in img:
                    images_by_id[int(img["id"])] = img

            for cat in d.get("categories", []) or []:
                if "id" in cat:
                    cats_by_id[int(cat["id"])] = cat

            annotations.extend(anns)

        if not annotations:
            raise RuntimeError("[AP10K] JSON files were found, but none contained annotations.")

        return list(images_by_id.values()), annotations, list(cats_by_id.values())
    
    @staticmethod
    def _resolve_image_base(source_root: Path) -> Path:
        if (source_root / "data").is_dir():
            return source_root / "data"
        if (source_root / "images").is_dir():
            return source_root / "images"
        # fallback
        return source_root

    @staticmethod
    def _resolve_image_path(img_base: Path, source_root: Path, file_name: str) -> Path | None:
        # Try common resolutions (avoid expensive rglob on big datasets)
        p1 = img_base / file_name
        if p1.exists():
            return p1

        p2 = source_root / file_name
        if p2.exists():
            return p2

        # Handle if file_name redundantly includes "data/" or "images/"
        for prefix in ("data/", "images/"):
            if file_name.startswith(prefix):
                p3 = img_base / file_name[len(prefix) :]
                if p3.exists():
                    return p3
                p4 = source_root / file_name
                if p4.exists():
                    return p4

        return None
        
    @staticmethod
    def _clip_xyxy(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
        # Clip bounding box coordinates to image bounds, ensuring x2 > x1 and y2 > y1.
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        if x2 <= x1:
            x2 = min(w - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(h - 1, y1 + 1)
        return x1, y1, x2, y2

    @staticmethod
    def _clip_point(x: int, y: int, w: int, h: int) -> tuple[int, int]:
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        return x, y

    @staticmethod
    def _draw_keypoints_on_black(w: int, h: int, points: list[tuple[int, int]], radius_px: int = 5) -> Image.Image:
        img = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        r = int(radius_px)
        for (x, y) in points:
            x0, y0 = x - r, y - r
            x1, y1 = x + r, y + r
            draw.ellipse([x0, y0, x1, y1], fill=(255, 0, 0))
        return img

    def _parse_keypoints(self, kps, w: int, h: int, only_visible: bool = False):
        """
        COCO keypoints: [x1,y1,v1, x2,y2,v2, ...]
        v: 0=not labeled, 1=labeled not visible, 2=visible.
        With only_visible=False (default), includes both v=1 and v=2 (all labeled/present keypoints).
        """
        kp_by_part: dict[int, list[int]] = {}
        present: list[int] = []

        if not kps:
            return kp_by_part, present, 0

        n = len(kps) // 3
        for pid in range(n):
            x = float(kps[3 * pid + 0])
            y = float(kps[3 * pid + 1])
            v = int(float(kps[3 * pid + 2]))

            if only_visible:
                if v != 2:
                    continue
            else:
                if v <= 0:
                    continue

            xi = int(round(x))
            yi = int(round(y))
            xi, yi = self._clip_point(xi, yi, w, h)

            kp_by_part[pid] = [xi, yi, v]
            present.append(pid)

        present.sort()
        return kp_by_part, present, len(present)

    def preprocess(self, base_dir: str | Path, source_path: str | Path) -> None:
        """
        Samples up to 30 instances per species, deterministically (sorted by file_name, ann_id).
        Skips instances with fewer than 7 present/labeled keypoints.
        Caches per-sample metadata for write_image_meta_data_csv().
        """
        base_dir = Path(base_dir)
        source_root = self._find_ap10k_root(Path(source_path))
        json_dir = source_root / "annotations"
        if not json_dir.is_dir():
            json_dir = source_root  # ap10k-*.json is in the root, not annotations/

        img_base = self._resolve_image_base(source_root)

        image_dirs = sorted([d for d in os.listdir(base_dir) if d.startswith("images_") and (base_dir / d).is_dir()])
        if len(image_dirs) != 3:
            raise RuntimeError(f"[AP10K] Expected 3 task folders under {base_dir}, found {image_dirs}")

        task_map: dict[int, Path] = {}
        for d in image_dirs:
            try:
                tid = int(d.split("_")[-1])
            except Exception:
                continue
            task_map[tid] = base_dir / d
        if 0 not in task_map or 1 not in task_map or 2 not in task_map:
            task_map = {0: base_dir / image_dirs[0], 1: base_dir / image_dirs[1], 2: base_dir / image_dirs[2]}

        dataset_counter = image_dirs[0].split("_")[-2]
        out_rgb_dir = task_map[0]
        out_bbox_dir = task_map[1]
        out_kpt_dir = task_map[2]
        out_rgb_dir.mkdir(parents=True, exist_ok=True)
        out_bbox_dir.mkdir(parents=True, exist_ok=True)
        out_kpt_dir.mkdir(parents=True, exist_ok=True)

        print(f"[AP10K] Using source path: {source_path}")
        print("[AP10K] Processing dataset...")

        # AP-10K ships three independent split variants (split1/split2/split3).
        # Always load only ONE variant: mixing them causes the same annotation IDs
        # to appear multiple times, which makes every image look like a "multi-animal" image.
        SPLIT_VARIANT = "split1"  # change to "split2" or "split3" if needed
        json_paths = sorted(json_dir.glob(f"ap10k*{SPLIT_VARIANT}.json"))
        if not json_paths:
            # fallback: load all JSON files (annotation IDs will be deduplicated later)
            json_paths = sorted(json_dir.glob("ap10k*.json")) or sorted(json_dir.glob("*.json"))
            print(f"[AP10K] Warning: no split-specific JSONs found for '{SPLIT_VARIANT}', loading all.")
        else:
            print(f"[AP10K] Loading split variant '{SPLIT_VARIANT}': {[p.name for p in json_paths]}")
        if not json_paths:
            raise RuntimeError(f"[AP10K] No annotation JSON files found in {json_dir}")
        images, annotations, categories = self._load_coco_jsons(json_paths)
        img_by_id = {int(i["id"]): i for i in images if "id" in i}
        cat_by_id = {int(c["id"]): c for c in categories if "id" in c}

        # group annotations by category (species)
        cat_to_anns: dict[int, list[dict]] = {}
        for ann in tqdm(annotations, desc="[AP10K] Grouping annotations", unit="ann"):
            try:
                cid = int(ann["category_id"])
                img_id = int(ann["image_id"])
            except Exception:
                continue
            if img_id not in img_by_id:
                continue
            cat_to_anns.setdefault(cid, []).append(ann)

        # Count how many annotations reference each image; keep only single-animal images.
        # Deduplicate by annotation ID first — train/val/test JSONs often share the same
        # annotations, which would otherwise make every image look like it has multiple animals.
        seen_ann_ids: set[int] = set()
        unique_annotations: list[dict] = []
        for ann in tqdm(annotations, desc="[AP10K] Deduplicating annotations", unit="ann"):
            aid = int(ann.get("id", -1))
            if aid not in seen_ann_ids:
                seen_ann_ids.add(aid)
                unique_annotations.append(ann)
        ann_count_per_image = _Counter(
            int(a["image_id"]) for a in unique_annotations if "image_id" in a
            )
        multi_animal_ids = {
            img_id for img_id, cnt in ann_count_per_image.items() if cnt > 1
            }

        for cid in tqdm(list(cat_to_anns.keys()), desc="[AP10K] Filtering categories", unit="cat"):
            cat_to_anns[cid] = [a for a in cat_to_anns[cid] if int(a["image_id"]) not in multi_animal_ids]
            if not cat_to_anns[cid]:
                del cat_to_anns[cid]

        total_available = sum(len(v) for v in cat_to_anns.values())
        global_index = 0
        metadata_records: list[dict] = []

        print(f"[AP10K] Using root: {source_root}")
        print(f"[AP10K] Found categories: {len(cat_to_anns)} (from COCO categories: {len(cat_by_id)})")
        print(f"[AP10K] Filtered out {len(multi_animal_ids)} multi-animal images; "
              f"keeping {total_available} single-animal annotations…")


        all_items = []
        for cid in sorted(cat_to_anns.keys()):
            cat_name = cat_by_id.get(cid, {}).get("name", f"cat_{cid}")
            for ann in cat_to_anns[cid]:
                all_items.append((cid, cat_name, ann))

        pbar = tqdm(
            all_items,
            desc="[AP10K] Processing images",
            unit="image",
        )

        for cid, cat_name, ann in pbar:
            img_id = int(ann["image_id"])
            img_info = img_by_id.get(img_id)
            if not img_info:
                continue

            file_name = str(img_info.get("file_name", ""))
            img_path = self._resolve_image_path(img_base, source_root, file_name)
            if img_path is None or not img_path.exists():
                continue

            bbox = ann.get("bbox", None)
            if not bbox or len(bbox) < 4:
                continue

            kps = ann.get("keypoints", [])
            rgb_tmp = Image.open(img_path).convert("RGB")
            w, h = rgb_tmp.size
            kp_by_part, present_part_ids, num_keypoints = self._parse_keypoints(
                kps, w, h, only_visible=False
            )

            MIN_KEYPOINTS = 7
            if num_keypoints < MIN_KEYPOINTS:
                continue

            rgb_tmp.save(out_rgb_dir / f"image_{dataset_counter}_0_{global_index}.png")

            x, y, bw, bh = map(float, bbox[:4])
            x1 = int(round(x))
            y1 = int(round(y))
            x2 = int(round(x + bw))
            y2 = int(round(y + bh))
            x1, y1, x2, y2 = self._clip_xyxy(x1, y1, x2, y2, w, h)

            bbox_img = Image.new("RGB", (w, h), (0, 0, 0))
            draw = ImageDraw.Draw(bbox_img)
            draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0))
            bbox_img.save(out_bbox_dir / f"image_{dataset_counter}_1_{global_index}.png")

            pts = [(kp_by_part[pid][0], kp_by_part[pid][1]) for pid in present_part_ids]
            kpt_img = self._draw_keypoints_on_black(w, h, pts, radius_px=5)
            kpt_img.save(out_kpt_dir / f"image_{dataset_counter}_2_{global_index}.png")

            ann_id = int(ann.get("id", -1))
            has_all_keypoints = int(num_keypoints == 17)

            metadata_records.append(
                {
                    "image_index": int(global_index),
                    "split": "",  # filled in write_image_meta_data_csv
                    "category_name": str(cat_name),
                    "category_id": int(cid),
                    "image_id": int(img_id),
                    "ann_id": int(ann_id),
                    "file_name": file_name,
                    "bbox_x": float(x),
                    "bbox_y": float(y),
                    "bbox_w": float(bw),
                    "bbox_h": float(bh),
                    "num_keypoints": int(num_keypoints),
                    "has_all_keypoints": int(has_all_keypoints),
                    "present_keypoints": ",".join(map(str, present_part_ids)),
                    "kp_by_part": json.dumps(kp_by_part),
                    "kp_radius_px": 5,
                }
            )

            global_index += 1
            pbar.set_postfix(kept=global_index)

        self.cached_metadata = metadata_records
        print(f"[AP10K] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path):
        # No segmentation available for AP10K, bbox/keypoint targets do not use class-name CSVs.
        print("[AP10K] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        
        if self.cached_metadata is not None:
            print("[AP10K] Using cached metadata to generate image meta data CSV...")
            raw_metadata = self.cached_metadata
        else:
            raise RuntimeError(
                "[AP10K] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )

        base_dir = Path(base_dir)

        try:
            train_p, val_p, test_p = [int(x) for x in str(train_val_test_split).split(":")]
            if train_p + val_p + test_p != 100:
                raise ValueError
        except Exception:
            print(f"[AP10K] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        # group indices by species (category_name)
        class_to_indices: dict[str, list[int]] = {}
        for i, rec in enumerate(raw_metadata):
            cls = rec["category_name"]
            class_to_indices.setdefault(cls, []).append(i)

        classes = sorted(class_to_indices.keys())
        n_classes = len(classes)
        if n_classes == 0:
            raise RuntimeError("[AP10K] No classes found in metadata.")

        def _count_from_pct(pct: int, n: int) -> int:
            if pct <= 0:
                return 0
            return max(1, min(n - 1, int(round(n * (pct / 100.0)))))

        n_test = _count_from_pct(test_p, n_classes)
        if n_test == 0:
            trainval_classes, test_classes = classes, []
        else:
            trainval_classes, test_classes = train_test_split(
                classes,
                test_size=n_test,  # int count
                random_state=42,
                shuffle=True,
                stratify=None,
            )

        if (train_p + val_p) == 0:
            raise ValueError("[AP10K] train_p + val_p must be > 0")

        if val_p <= 0 or len(trainval_classes) <= 1:
            train_classes, val_classes = trainval_classes, []
        else:
            # val fraction within train+val -> convert to count
            val_pct_within = int(round(100 * (val_p / (train_p + val_p))))
            n_val = _count_from_pct(val_pct_within, len(trainval_classes))
            train_classes, val_classes = train_test_split(
                trainval_classes,
                test_size=n_val,  # int count
                random_state=42,
                shuffle=True,
                stratify=None,
            )

        train_classes = set(train_classes)
        val_classes = set(val_classes)
        test_classes = set(test_classes)

        rows = []
        split_counts = {"train": 0, "val": 0, "test": 0}

        for rec in raw_metadata:
            cls = rec["category_name"]
            if cls in train_classes:
                split = "train"
            elif cls in val_classes:
                split = "val"
            else:
                split = "test"

            r = dict(rec)
            r["split"] = split
            rows.append(r)
            split_counts[split] += 1

        csv_path = base_dir / "image_meta_data.csv"
        fieldnames = [
            "image_index",
            "split",
            "category_name",
            "category_id",
            "image_id",
            "ann_id",
            "file_name",
            "bbox_x",
            "bbox_y",
            "bbox_w",
            "bbox_h",
            "num_keypoints",
            "has_all_keypoints",
            "present_keypoints",
            "kp_by_part",
            "kp_radius_px",
        ]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        print(
            f"[AP10K] Wrote {csv_path}\n"
            f"[AP10K] Class splits: train={len(train_classes)}, val={len(val_classes)}, test={len(test_classes)}\n"
            f"[AP10K] Image counts: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}"
        )