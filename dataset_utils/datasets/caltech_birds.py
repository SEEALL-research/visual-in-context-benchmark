import os
import json
import re
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlparse

import csv
import requests
import numpy as np
from PIL import Image, ImageDraw
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .base import Dataset
from .registry import register_dataset


@register_dataset("caltech_birds")
class CaltechBirds(Dataset):
    """
    CUB/Caltech Birds -> object detection and keypoint detection tasks of different bird species

    Task 0: RGB bird image.
    Task 1: Bounding-box target rendered as a filled red rectangle on a black background.
    Task 2: Keypoint target rendered as red dots on a black background.

    Expected source layout:
    source_path/
        images/
        <class_folder>/
            *.jpg
        images.txt
        bounding_boxes.txt
        parts/
        part_locs.txt

    Notes:
    - One sample corresponds to one bird image with its bounding box and visible keypoints.
    - During preprocessing, up to 30 images are taken per bird class using the sorted image order.
    - Keypoints with visibility flag 1 are rendered; invisible keypoints are ignored.
    - Outputs are saved as:
        image_<dataset_counter>_<task_id>_<global_index>.png
    - Metadata stores bird class, bounding-box coordinates, visible keypoint ids, and split information.
    - Train/val/test splitting is performed at class level to avoid bird-category leakage.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir: str | Path) -> Path:
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)


        existing = self._find_cub_root_if_exists(out_dir)
        if existing is not None:
            print(f"[CaltechBirds] Already exists: {existing}")
            return existing

        print(f"[CaltechBirds] Downloading from {self.url} → {out_dir}")


        urls_to_download = []
        parsed = urlparse(self.url)
        if re.search(r"\.(zip|tar|tgz|tar\.gz|tar\.bz2|tar\.xz)$", parsed.path, re.IGNORECASE):
            urls_to_download = [self.url]
        else:

            resp = requests.get(self.url, allow_redirects=True, timeout=60)
            resp.raise_for_status()
            base_url = resp.url
            html = resp.text

            file_link_re = re.compile(
                r'href="(?P<href>(?:https?://[^"]+)?/records/[^"/]+/files/[^"?]+(?:\?download=1)?)"',
                re.IGNORECASE,
            )
            raw_links = {m.group("href") for m in file_link_re.finditer(html)}
            for href in sorted(raw_links):
                u = urljoin(base_url, href)
                if "download=1" not in u:
                    u += ("&download=1" if "?" in u else "?download=1")
                urls_to_download.append(u)

            if not urls_to_download:
                raise RuntimeError("[CaltechBirds] No downloadable file links found on the record page.")

        downloaded_paths: list[Path] = []
        try:
            for file_url in urls_to_download:
                name = Path(urlparse(file_url).path).name or "download.bin"
                out_path = out_dir / name

                if out_path.exists():
                    print(f"[CaltechBirds] Already exists: {out_path.name}")
                else:
                    print(f"[CaltechBirds] Downloading {name} …")
                    with requests.get(file_url, stream=True, timeout=60) as r:
                        r.raise_for_status()
                        with open(out_path, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    f.write(chunk)

                downloaded_paths.append(out_path)
                print(f"[CaltechBirds] Download complete: {out_path.name}")

                if tarfile.is_tarfile(out_path):
                    print(f"[CaltechBirds] Extracting tar {out_path.name} → {out_dir}")
                    with tarfile.open(out_path, "r:*") as tf:
                        tf.extractall(path=out_dir)
                    print("[CaltechBirds] Extraction complete.")

        finally:

            for p in downloaded_paths:
                if p.exists() and (zipfile.is_zipfile(p) or tarfile.is_tarfile(p)):
                    print(f"[CaltechBirds] Cleaning up by removing {p.name}")
                    try:
                        p.unlink()
                    except Exception:
                        pass

        root = self._find_cub_root(out_dir)
        print(f"[CaltechBirds] Ready at: {root}")
        return root

    @staticmethod
    def _find_cub_root_if_exists(out_dir: Path) -> Path | None:
        # locating the CUB root directory

        cands = [
            out_dir / "CUB_200_2011",
            out_dir / "CUB_200_2011" / "CUB_200_2011",
            out_dir,
        ]
        for c in cands:
            if (c / "images").is_dir() and (
                (c / "images.txt").exists() or (c / "image.txt").exists()
            ) and (c / "bounding_boxes.txt").exists():
                return c

        for p in out_dir.rglob("images.txt"):
            base = p.parent
            if (base / "images").is_dir() and (base / "bounding_boxes.txt").exists():
                return base
        for p in out_dir.rglob("image.txt"):
            base = p.parent
            if (base / "images").is_dir() and (base / "bounding_boxes.txt").exists():
                return base
        return None

    @classmethod
    def _find_cub_root(cls, out_dir: Path) -> Path:
        found = cls._find_cub_root_if_exists(out_dir)
        if found is None:
            raise RuntimeError(
                "[CaltechBirds] Could not find dataset root containing "
                "'images/', 'images.txt' (or 'image.txt'), and 'bounding_boxes.txt'."
            )
        return found


    @staticmethod
    def _parse_images_txt(path: Path) -> dict[str, int]:
        # parsing CUB annotation files

        rel_to_id: dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    img_id = int(parts[0])
                except Exception:
                    continue
                rel_path = parts[1]
                rel_to_id[rel_path] = img_id
        return rel_to_id

    @staticmethod
    def _parse_bboxes_txt(path: Path) -> dict[int, tuple[float, float, float, float]]:

        id_to_bbox: dict[int, tuple[float, float, float, float]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    img_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    id_to_bbox[img_id] = (x, y, w, h)
                except Exception:
                    continue
        return id_to_bbox

    @staticmethod
    def _clip_xyxy(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
        # clipping boxes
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
    def _parse_parts_txt(path: Path) -> dict[int, dict[int, tuple[int, int]]]:
        out: dict[int, dict[int, tuple[int, int]]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                cols = ln.strip().split()
                if len(cols) < 5:
                    continue
                try:
                    img_id = int(cols[0])
                    part_id = int(cols[1])
                    x = float(cols[2])
                    y = float(cols[3])
                    vis = int(float(cols[4]))
                except Exception:
                    continue

                if vis != 1:
                    continue

                xi = int(round(x))
                yi = int(round(y))
                out.setdefault(img_id, {})[part_id] = (xi, yi)
        return out


    @staticmethod
    def _clip_point(x: int, y: int, w: int, h: int) -> tuple[int, int]:
        # clipping keypoints
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        return x, y

    @staticmethod
    def _draw_keypoints_on_black(w: int, h: int, points: list[tuple[int, int]], radius_px: int = 5) -> Image.Image:
        # rendering keypoints
        img = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        r = int(radius_px)

        for (x, y) in points:
            x0, y0 = x - r, y - r
            x1, y1 = x + r, y + r
            draw.ellipse([x0, y0, x1, y1], fill=(255, 0, 0))
        return img

    def preprocess(self, base_dir: str | Path, source_path: str | Path) -> None:
        base_dir = Path(base_dir)
        source_root = self._find_cub_root(Path(source_path))

        image_dirs = sorted(
            [d for d in os.listdir(base_dir) if d.startswith("images_") and (base_dir / d).is_dir()]
        )
        if len(image_dirs) != 3:
            raise RuntimeError(f"[CaltechBirds] Expected 3 task folders under {base_dir}, found {image_dirs}")

        # Map by task id suffix (…_0 / …_1)
        task_map: dict[int, Path] = {}
        for d in image_dirs:
            try:
                tid = int(d.split("_")[-1])
            except Exception:
                continue
            task_map[tid] = base_dir / d

        if 0 not in task_map or 1 not in task_map or 2 not in task_map:
            # fallback: assume sorted order
            task_map = {0: base_dir / image_dirs[0], 1: base_dir / image_dirs[1], 2: base_dir / image_dirs[2]}

        dataset_counter = image_dirs[0].split("_")[-2]
        out_rgb_dir = task_map[0]
        out_bbox_dir = task_map[1]
        out_kpt_dir = task_map[2]

        out_rgb_dir.mkdir(parents=True, exist_ok=True)
        out_bbox_dir.mkdir(parents=True, exist_ok=True)
        out_kpt_dir.mkdir(parents=True, exist_ok=True)

        images_dir = source_root / "images"
        images_txt = source_root / "images.txt"
        if not images_txt.exists():
            images_txt = source_root / "image.txt"
        bboxes_txt = source_root / "bounding_boxes.txt"

        if not images_dir.is_dir():
            raise RuntimeError(f"[CaltechBirds] Missing images directory: {images_dir}")
        if not images_txt.exists():
            raise RuntimeError(f"[CaltechBirds] Missing images list file: {images_txt}")
        if not bboxes_txt.exists():
            raise RuntimeError(f"[CaltechBirds] Missing bounding_boxes.txt: {bboxes_txt}")

        rel_to_id = self._parse_images_txt(images_txt)
        id_to_bbox = self._parse_bboxes_txt(bboxes_txt)

        parts_txt = source_root / "parts" / "part_locs.txt"
        if not parts_txt.exists():
            alt = source_root / "parts" / "part_locs.txt"
            if alt.exists():
                parts_txt = alt
        if not parts_txt.exists():
            raise RuntimeError(f"[CaltechBirds] Missing parts file: tried {source_root/'parts/parts.txt'} and {source_root/'parts/part_locs.txt'}")

        
        if not parts_txt.exists():
            raise RuntimeError(f"[CaltechBirds] Missing parts.txt: {parts_txt}")

        id_to_parts = self._parse_parts_txt(parts_txt)

        print(f"[CaltechBirds] parts.txt parsed: {len(id_to_parts)} images with >=1 visible keypoint")

        # sampling images per class
        per_class_min = 30
        bird_folders = sorted([p for p in images_dir.iterdir() if p.is_dir()])

        global_image_counter = 0
        metadata_records: list[dict] = []

        print(f"[CaltechBirds] Using source path: {source_root}")
        print("[CaltechBirds] Processing dataset...")

        for bird_folder in tqdm(bird_folders, desc="[CaltechBirds] Processing images", unit="folder"):
            imgs = sorted([p for p in bird_folder.glob("*.jpg")])
            if not imgs:
                continue
            take = min(per_class_min, len(imgs))
            sampled = imgs[:take]

            bird_folder_name = bird_folder.name
            bird_name = bird_folder_name.split(".", 1)[1] if "." in bird_folder_name else bird_folder_name

            for img_path in sampled:
                rel_path = f"{bird_folder_name}/{img_path.name}"
                if rel_path not in rel_to_id:
                    continue
                img_id = rel_to_id[rel_path]
                if img_id not in id_to_bbox:
                    continue

                rgb = Image.open(img_path).convert("RGB")
                w, h = rgb.size
                rgb.save(out_rgb_dir / f"image_{dataset_counter}_0_{global_image_counter}.png")

                x, y, bw, bh = id_to_bbox[img_id]
                x1 = int(round(x))
                y1 = int(round(y))
                x2 = int(round(x + bw))
                y2 = int(round(y + bh))
                x1, y1, x2, y2 = self._clip_xyxy(x1, y1, x2, y2, w, h)

                bbox_img = Image.new("RGB", (w, h), (0, 0, 0))
                draw = ImageDraw.Draw(bbox_img)
                draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0))
                bbox_img.save(out_bbox_dir / f"image_{dataset_counter}_1_{global_image_counter}.png")

                parts_dict = id_to_parts.get(img_id, {})

                present_part_ids = sorted(parts_dict.keys())
                num_keypoints = len(present_part_ids)
                has_keypoints = int(num_keypoints > 0)
                has_all_keypoints = int(num_keypoints == 15)

                kp_by_part = {
                    int(pid): list(self._clip_point(*parts_dict[pid], w, h))
                    for pid in present_part_ids
                }
                pts = [tuple(kp_by_part[pid]) for pid in present_part_ids]

                kpt_img = self._draw_keypoints_on_black(w, h, pts, radius_px=5)
                kpt_img.save(out_kpt_dir / f"image_{dataset_counter}_2_{global_image_counter}.png")

                metadata_records.append(
                    {
                        "image_index": int(global_image_counter),
                        "image_id": int(img_id),
                        "bird_name": bird_name,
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
                global_image_counter += 1

        self.cached_metadata = metadata_records

        print(f"[CaltechBirds] Preprocessing complete.")

    def write_class_names_csv(self, base_dir, source_path):
        # No segmentation classes for this dataset.
        print("[CaltechBirds] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        if self.cached_metadata is not None:
            print("[CaltechBirds] Using cached metadata to generate image meta data CSV...")
            md = self.cached_metadata
        else:
            raise RuntimeError(
                "[CaltechBirds] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )

        base_dir = Path(base_dir)

        try:
            train_p, val_p, test_p = [int(x) for x in str(train_val_test_split).split(":")]
            if train_p + val_p + test_p != 100:
                raise ValueError
        except Exception:
            print(f"[CaltechBirds] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        class_to_indices: dict[str, list[int]] = {}
        for i, rec in enumerate(md):
            cls = rec["bird_name"]
            class_to_indices.setdefault(cls, []).append(i)

        classes = sorted(class_to_indices.keys())

        n_classes = len(classes)
        if n_classes == 0:
            raise RuntimeError("[CaltechBirds] No classes found in metadata.")

        # using class-level splits to avoid category leakage
        def _count_from_pct(pct: int, n: int) -> int:
            if pct <= 0:
                return 0
            return max(1, min(n - 1, int(round(n * (pct / 100.0)))))

        n_test = _count_from_pct(test_p, n_classes)
        n_trainval = n_classes - n_test

        # split off test classes
        if n_test == 0:
            trainval_classes, test_classes = classes, []
        else:
            trainval_classes, test_classes = train_test_split(
                classes,
                test_size=n_test,
                random_state=42,
                shuffle=True,
                stratify=None,
            )

        # split train vs val (within trainval)
        if (train_p + val_p) == 0:
            raise ValueError("[CaltechBirds] train_p + val_p must be > 0")

        if val_p <= 0 or len(trainval_classes) <= 1:
            train_classes, val_classes = trainval_classes, []
        else:
            # val fraction of train+val -> count
            n_val = _count_from_pct(int(round(100 * (val_p / (train_p + val_p)))), len(trainval_classes))
            train_classes, val_classes = train_test_split(
                trainval_classes,
                test_size=n_val,
                random_state=42,
                shuffle=True,
                stratify=None,
            )

        train_classes = set(train_classes)
        val_classes = set(val_classes)
        test_classes = set(test_classes)

        rows = []
        split_counts = {"train": 0, "val": 0, "test": 0}

        for rec in md:
            cls = rec["bird_name"]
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
            "bird_name",
            "image_id",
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
            f"[CaltechBirds] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} → {csv_path}"
        )