import csv
import json
import os
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .base import Dataset
from .registry import register_dataset


KEYPOINT_NAMES = [
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]
NUM_KEYPOINTS = len(KEYPOINT_NAMES)


@register_dataset("open_thermal_pose")
class OpenThermalPose(Dataset):
    """
    OpenThermalPose -> keypoint detection.

    Task 0: thermal image.
    Task 1: keypoint map rendered as red dots on black background.

    Expected layout:
      source_path/OpenThermalPose/ or source_path/
        train/images/, train/labels/
        val/images/, val/labels/
        test/images/, test/labels/

    Labels use YOLO-pose format:
      class_id cx cy bw bh x1 y1 v1 ... x17 y17 v17

    Coordinates are normalized to [0,1]; visibility uses 0 not labeled, 1 occluded, 2 visible.

    Only single-person frames with one valid label line are kept.
    Keypoints with visibility > 0 are converted to pixel coordinates and clipped to image bounds.
    All present keypoints are rendered as red circles with fixed radius.

    Files follow image_<dataset_counter>_<task_id>_<global_index>.png.
    Metadata stores keypoint count, present keypoint IDs, coordinates, and keypoint radius.

    Original train/val/test split is used only for stratified benchmark splitting.
    class_names.csv is skipped because this is not semantic segmentation.
    """

    DEFAULT_URL  = "https://huggingface.co/datasets/issai/OpenThermalPose/resolve/main/OpenThermalPose.zip"
    KP_RADIUS_PX = 5

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata: list[dict] | None = None

    def download(self, dest_dir: str | Path) -> Path:
        import requests

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        marker = dest_dir / ".otp_download_complete"  # .otp_download_complete avoids repeated extraction

        if marker.exists():
            print("[OpenThermalPose] Already downloaded and extracted — skipping.")
            return self._find_source_root(dest_dir)

        url_str = str(getattr(self, "url", None) or self.DEFAULT_URL).strip()
        archive_path = dest_dir / "OpenThermalPose.zip"

        if not archive_path.exists():
            print(f"[OpenThermalPose] Downloading from {url_str} → {archive_path}")
            tmp_path = archive_path.with_suffix(".zip.part")
            try:
                with requests.get(url_str, stream=True, allow_redirects=True, timeout=60) as r:
                    r.raise_for_status()
                    total = int(r.headers.get("Content-Length", 0))
                    with open(tmp_path, "wb") as f, tqdm(
                        total=total, unit="B", unit_scale=True, unit_divisor=1024,
                        desc="[OpenThermalPose] Download",
                    ) as pbar:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                tmp_path.replace(archive_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            print("[OpenThermalPose] Download complete.")
        else:
            print(f"[OpenThermalPose] Archive already present: {archive_path.name}")

        print(f"[OpenThermalPose] Extracting → {dest_dir} …")
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as z:
                z.extractall(dest_dir)
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as t:
                t.extractall(dest_dir)
        else:
            raise RuntimeError(f"[OpenThermalPose] Unknown archive format: {archive_path}")

        archive_path.unlink()
        marker.write_text("ok\n")
        print("[OpenThermalPose] Extraction complete.")
        return self._find_source_root(dest_dir)

    @staticmethod
    def _find_source_root(path: Path) -> Path:
        """_find_source_root handles nested extraction layouts."""
        splits = {"train", "val", "test"}

        def _is_root(p: Path) -> bool:
            if not p.is_dir():
                return False
            children = {c.name for c in p.iterdir() if c.is_dir()}
            return any((p / s / "images").is_dir() for s in splits & children)

        candidates = [path]
        for child in sorted(path.iterdir()):
            if child.is_dir():
                candidates.append(child)
                for grandchild in sorted(child.iterdir()):
                    if grandchild.is_dir():
                        candidates.append(grandchild)

        for c in candidates:
            if _is_root(c):
                return c

        for c in sorted(path.rglob("*")):
            if _is_root(c):
                return c

        return path

    @staticmethod
    def _image_extensions() -> set[str]:
        return {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    @staticmethod
    def _parse_yolo_pose_line(
        line: str,
        img_w: int,
        img_h: int,
    ) -> dict | None:
        tokens = line.strip().split()
        if len(tokens) < 5 + NUM_KEYPOINTS * 3:
            return None

        try:
            class_id = int(tokens[0])
            cx, cy, bw, bh = (float(t) for t in tokens[1:5])
            kp_tokens = [float(t) for t in tokens[5:5 + NUM_KEYPOINTS * 3]]
        except ValueError:
            return None

        abs_cx  = cx * img_w
        abs_cy  = cy * img_h
        abs_bw  = bw * img_w
        abs_bh  = bh * img_h
        abs_x   = abs_cx - abs_bw / 2
        abs_y   = abs_cy - abs_bh / 2

        pts: list[tuple[int, int]] = []
        present_ids: list[int] = []
        kp_by_part: dict[int, list[int]] = {}

        for k in range(NUM_KEYPOINTS):
            xn  = kp_tokens[k * 3]
            yn  = kp_tokens[k * 3 + 1]
            vis = int(kp_tokens[k * 3 + 2])

            if vis > 0:
                xp = int(round(xn * img_w))
                yp = int(round(yn * img_h))
                xp = max(0, min(img_w - 1, xp))
                yp = max(0, min(img_h - 1, yp))
                pts.append((xp, yp))
                present_ids.append(k + 1)  # present_ids are stored 1-indexed for consistency
                kp_by_part[k + 1] = [xp, yp]

        return {
            "class_id":   class_id,
            "bbox_cx":    abs_cx,
            "bbox_cy":    abs_cy,
            "bbox_w":     abs_bw,
            "bbox_h":     abs_bh,
            "bbox_x":     abs_x,
            "bbox_y":     abs_y,
            "pts":        pts,
            "present_ids": present_ids,
            "kp_by_part": kp_by_part,
        }

    @staticmethod
    def _draw_keypoints_on_black(
        w: int,
        h: int,
        points: list[tuple[int, int]],
        radius_px: int = 5,
    ) -> Image.Image:
        img  = Image.new("RGB", (max(w, 1), max(h, 1)), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        r = max(1, int(radius_px))
        for (x, y) in points:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 0, 0))
        return img

    def preprocess(self, base_dir: str | Path, source_path: str | Path) -> None:
        base_dir    = Path(base_dir)
        source_root = self._find_source_root(Path(source_path))
        print(f"[OpenThermalPose] Using source path: {source_root}")
        print("[OpenThermalPose] Processing dataset...")

        image_dirs = sorted(
            d for d in os.listdir(base_dir)
            if d.startswith("images_") and (base_dir / d).is_dir()
        )
        if len(image_dirs) != 2:
            raise RuntimeError(
                f"[OpenThermalPose] Expected 2 task folders under {base_dir}, "
                f"found {image_dirs}"
            )

        dataset_counter = image_dirs[0].split("_")[-2]
        task_map: dict[int, Path] = {}
        for d in image_dirs:
            try:
                tid = int(d.split("_")[-1])
            except Exception:
                continue
            task_map[tid] = base_dir / d

        out_img_dir = task_map.get(0, base_dir / image_dirs[0])
        out_kpt_dir = task_map.get(1, base_dir / image_dirs[1])
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_kpt_dir.mkdir(parents=True, exist_ok=True)

        global_idx        = 0
        metadata_records: list[dict] = []
        img_exts          = self._image_extensions()

        for split in ("train", "val", "test"):
            split_dir = source_root / split
            if not split_dir.is_dir():
                continue

            images_dir = split_dir / "images"
            labels_dir = split_dir / "labels"
            if not images_dir.is_dir() or not labels_dir.is_dir():
                print(f"[OpenThermalPose]   Split '{split}': images/ or labels/ missing — skipping.")
                continue

            MIN_TOKENS = 5 + NUM_KEYPOINTS * 3
            img_files = sorted(
                p for p in images_dir.iterdir()
                if p.suffix.lower() in img_exts
            )
            print(f"[OpenThermalPose]   Split '{split}': {len(img_files)} images")

            for img_path in tqdm(img_files, desc=f"[OpenThermalPose] Processing {split}", unit="image"):
                label_path = labels_dir / (img_path.stem + ".txt")
                if not label_path.exists():
                    continue

                raw_lines = label_path.read_text(encoding="utf-8").splitlines()
                valid_lines = [
                    ln for ln in raw_lines
                    if len(ln.strip().split()) >= MIN_TOKENS
                ]
                if len(valid_lines) != 1:
                    continue  # multi-person or empty labels are skipped

                try:
                    with Image.open(img_path) as im:
                        im_rgb = im.convert("RGB")
                        img_w, img_h = im_rgb.size
                except Exception as e:
                    print(f"[OpenThermalPose]   SKIP {img_path.name}: {e}")
                    continue

                parsed = self._parse_yolo_pose_line(valid_lines[0], img_w, img_h)
                if parsed is None:
                    continue

                person  = parsed
                all_pts = person["pts"]

                im_rgb.save(
                    out_img_dir / f"image_{dataset_counter}_0_{global_idx}.png"
                )

                kpt_img = self._draw_keypoints_on_black(
                    img_w, img_h, all_pts, self.KP_RADIUS_PX
                )
                kpt_img.save(
                    out_kpt_dir / f"image_{dataset_counter}_1_{global_idx}.png"
                )

                metadata_records.append({
                    "image_index":       int(global_idx),
                    "split":             "",
                    "source_split":      split,
                    "num_keypoints":     int(len(person["pts"])),
                    "present_keypoints": ",".join(map(str, person["present_ids"])),
                    "kp_by_part":        json.dumps(person["kp_by_part"]),  # kp_by_part is serialized as JSON
                    "kp_radius_px":      self.KP_RADIUS_PX,
                })
                global_idx += 1

        self.cached_metadata = metadata_records
        print(
            f"[OpenThermalPose] Preprocessing complete. "
            f"{len(metadata_records)} single-person samples kept."
        )

    def write_class_names_csv(self, base_dir, source_path) -> None:
        print("[OpenThermalPose] Skipping class_names.csv (no segmentation available).")
        return None

    def write_image_meta_data_csv(
        self,
        base_dir: str | Path,
        source_path: str | Path,
        train_val_test_split: str,
    ) -> None:
        if self.cached_metadata is not None:
            print("[OpenThermalPose] Using cached metadata to generate image meta data CSV...")
            md = self.cached_metadata
        else:
            raise RuntimeError(
                "[OpenThermalPose] Metadata cache not found. You must run the `preprocess()` first."
            )

        base_dir = Path(base_dir)

        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[OpenThermalPose] Invalid split '{train_val_test_split}', using 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        source_splits = [r["source_split"] for r in md]
        split_map: dict[int, str] = {}
        indices = list(range(len(md)))

        if test_p > 0 and len(md) > 1:
            tv_idx, test_idx = train_test_split(
                indices,
                test_size=test_p / 100.0,
                random_state=42,
                stratify=source_splits,
            )
        else:
            tv_idx, test_idx = indices, []

        split_map.update({i: "test" for i in test_idx})

        val_r = val_p / (train_p + val_p) if (train_p + val_p) > 0 else 0.0
        tv_src = [source_splits[i] for i in tv_idx]

        if val_p > 0 and len(tv_idx) > 1:
            tr_idx, val_idx = train_test_split(
                tv_idx,
                test_size=val_r,
                random_state=42,
                stratify=tv_src,
            )
        else:
            tr_idx, val_idx = tv_idx, []

        split_map.update({i: "train" for i in tr_idx})
        split_map.update({i: "val"   for i in val_idx})

        fieldnames = [
            "image_index",
            "split",
            "num_keypoints",
            "present_keypoints",
            "kp_by_part",
            "kp_radius_px",
        ]

        rows = []
        split_counter = {"train": 0, "val": 0, "test": 0}
        for i, rec in enumerate(md):
            r = dict(rec)
            r["split"] = split_map.get(i, "train")
            rows.append(r)
            split_counter[r["split"]] = split_counter.get(r["split"], 0) + 1

        csv_path = base_dir / "image_meta_data.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        print(f"[OpenThermalPose] Created image_meta_data.csv with stratified split {train_p}:{val_p}:{test_p} -> {csv_path}")
