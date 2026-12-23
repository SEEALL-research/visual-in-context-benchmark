import os, re, html
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
import numpy as np
from sklearn.model_selection import train_test_split
import csv
from collections import Counter
from zipfile import ZipFile
import requests
import tqdm

from .base import Dataset
from .registry import register_dataset

@register_dataset("llvip")
class LLVIP(Dataset):
    """
    LLVIP -> visible/infrared modality transfer and object detection.

    Tasks:
    - Task 0: Visible RGB image.
    - Task 1: Infrared grayscale image.
    - Task 2: Object-detection target with filled rectangles.

    Expected Layout:
    source_path/LLVIP/
        visible/<split>/*.jpg
        infrared/<split>/*.jpg
        Annotations/*.xml

    Notes:
    - One sample is one aligned visible/infrared frame with VOC bounding boxes.
    - Only every 25th frame per scene is kept to reduce redundancy.
    - Boxes are clipped and rendered into RGB channels to handle overlap:
        - Overlapping boxes are assigned sequentially to Red, Green, and then Blue channels.
        - Samples with more than three overlapping boxes at any point are filtered out.
    - Filename pattern: image_<dataset_counter>_<task_id>_<global_index>.png.
    - Metadata stores scene type, object count, and maximum overlap.
    - Splits are stratified by scene type where possible.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir):
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        target_dir = out_dir / "LLVIP"
        if target_dir.exists():
            print(f"[LLVIP] Already exists: {target_dir}")
            return target_dir

        zip_path = out_dir / "LLVIP.zip"
        print(f"[LLVIP] Downloading from {self.url} -> {zip_path}")

        try:
            # Google Drive confirmation handling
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
            print("[LLVIP] Download complete.")

            print(f"[LLVIP] Extracting {zip_path} -> {out_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=out_dir)
            print("[LLVIP] Extraction complete.")

        finally:
            if zip_path.exists():
                print(f"[LLVIP] Cleaning up by removing {zip_path}")
                zip_path.unlink()

        return target_dir

    @staticmethod
    def _clip_box(box, w, h):
        x1, y1, x2, y2 = box
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w - 1, int(x2)))
        y2 = max(0, min(h - 1, int(y2)))
        if x2 <= x1: x2 = min(w - 1, x1 + 1)
        if y2 <= y1: y2 = min(h - 1, y1 + 1)
        return (x1, y1, x2, y2)

    @staticmethod
    def _intersects(a, b):
        """Strict intersection only: touching edges does NOT count as overlap."""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


    @staticmethod
    def _max_overlap_rects(rects, early_stop=3):
        n = len(rects)
        if n <= 1:
            return n
        xs = sorted(set([x for (x1, _, x2, _) in rects for x in (x1, x2)]))
        ys = sorted(set([y for (_, y1, _, y2) in rects for y in (y1, y2)]))
        if len(xs) < 2 or len(ys) < 2:
            return 0

        max_c = 0
        for xi in range(len(xs) - 1):
            xmid = (xs[xi] + xs[xi + 1]) / 2.0
            for yi in range(len(ys) - 1):
                ymid = (ys[yi] + ys[yi + 1]) / 2.0
                c = 0
                for (x1, y1, x2, y2) in rects:
                    if x1 <= xmid <= x2 and y1 <= ymid <= y2:
                        c += 1
                if c > max_c:
                    max_c = c
                    if max_c > early_stop:
                        return max_c
        return max_c

    @staticmethod
    def _read_voc_boxes(xml_path):
        import xml.etree.ElementTree as ET
        rects = []
        if not xml_path.exists():
            return rects
        root = ET.parse(xml_path).getroot()
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                xmin = int(float(bb.findtext("xmin", "0")))
                ymin = int(float(bb.findtext("ymin", "0")))
                xmax = int(float(bb.findtext("xmax", "0")))
                ymax = int(float(bb.findtext("ymax", "0")))
                rects.append((xmin, ymin, xmax, ymax))
            except Exception:
                continue
        return rects


    
    @staticmethod
    def _expand_box(box, pad, w, h):
        """Expand a box by `pad` pixels on all sides, clipped to image bounds."""
        x1, y1, x2, y2 = box
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w - 1, x2 + pad)
        y2 = min(h - 1, y2 + pad)
        return (x1, y1, x2, y2)


    def preprocess(self, base_dir, source_path):
        pad_assign = 0
        fill_pad  = 0

        # Filename pattern encodes scene/frame.
        FNAME = re.compile(r'^(\d{2})(\d{4})\.jpg$', re.IGNORECASE)
        source_path = Path(source_path) / "LLVIP"
        base_dir = Path(base_dir)

        image_dirs = sorted(
            [d for d in os.listdir(base_dir) if d.startswith("images_") and os.path.isdir(os.path.join(base_dir, d))]
        )
        if len(image_dirs) != 3:
            raise RuntimeError(f"[LLVIP] Expected 3 task folders under {base_dir}, found {image_dirs}")

        dataset_counter = image_dirs[0].split('_')[-2]
        output_rgb_dir = base_dir / image_dirs[0]
        output_infrared_dir = base_dir / image_dirs[1]
        output_objdetection_dir = base_dir / image_dirs[2]

        output_rgb_dir.mkdir(parents=True, exist_ok=True)
        output_infrared_dir.mkdir(parents=True, exist_ok=True)
        output_objdetection_dir.mkdir(parents=True, exist_ok=True)

        print(f"[LLVIP] Using source path: {source_path}")
        print("[LLVIP] Processing dataset...")

        vis = {p.name: p for p in (source_path / "visible").glob("*/*.jpg")}
        ir  = {p.name: p for p in (source_path / "infrared").glob("*/*.jpg")}
        anns_dir = source_path / "Annotations"

        by_scene = {}
        for name, vpath in vis.items():
            if name not in ir:
                continue
            m = FNAME.match(name)
            if not m:
                continue
            scene, frame = m.group(1), int(m.group(2))
            by_scene.setdefault(scene, []).append((frame, name))
        for s in by_scene:
            by_scene[s].sort()

        global_image_counter = 0
        metadata_records = []

        for scene, items in tqdm.tqdm(sorted(by_scene.items()), desc="[LLVIP] Processing scenes", unit="scene"):
            if not items:
                continue

            max_frame = items[-1][0]
            # Only every 25th frame is sampled.
            wanted = set(range(25, max_frame + 1, 25))

            for frame, name in items:
                if frame not in wanted:
                    continue
                if name not in ir:
                    continue

                vpath = vis[name]
                ipath = ir[name]

                # IR image defines target size.
                ir_img_L = Image.open(ipath).convert("L")
                w, h = ir_img_L.size

                xml_path = anns_dir / (Path(name).with_suffix(".xml").name)

                rects = self._read_voc_boxes(xml_path)
                rects = [self._clip_box(b, w, h) for b in rects]

                rects_for_overlap = [self._expand_box(b, pad=pad_assign, w=w, h=h) for b in rects]
                # Overlap filtering ensures at most three simultaneously overlapping boxes.
                max_ov = self._max_overlap_rects(rects_for_overlap, early_stop=3)
                if max_ov > 3:
                    continue

                Image.open(vpath).convert("RGB").save(
                    output_rgb_dir / f"image_{dataset_counter}_0_{global_image_counter}.png"
                )
                ir_img_L.save(
                    output_infrared_dir / f"image_{dataset_counter}_1_{global_image_counter}.png"
                )

                rects_sorted = sorted(rects, key=lambda b: b[0], reverse=True)

                red_boxes_test = []
                green_boxes_test = []

                # RGB channels encode overlapping box layers.
                R = np.zeros((h, w), dtype=np.uint8)
                G = np.zeros((h, w), dtype=np.uint8)
                B = np.zeros((h, w), dtype=np.uint8)

                num_objects = 0

                for box in rects_sorted:
                    box_test = self._expand_box(box, pad=pad_assign, w=w, h=h)
                    overlaps_red = any(self._intersects(box_test, rb) for rb in red_boxes_test)
                    overlaps_green = any(self._intersects(box_test, gb) for gb in green_boxes_test)

                    if overlaps_red and overlaps_green:
                        channel = "B"
                    elif overlaps_red:
                        channel = "G"
                        green_boxes_test.append(box_test)
                    else:
                        channel = "R"
                        red_boxes_test.append(box_test)

                    x1, y1, x2, y2 = self._expand_box(box, pad=fill_pad, w=w, h=h)

                    x1i = max(0, min(w, int(x1)))
                    y1i = max(0, min(h, int(y1)))
                    x2i = max(0, min(w, int(x2) + 1))
                    y2i = max(0, min(h, int(y2) + 1))
                    if x2i <= x1i or y2i <= y1i:
                        continue

                    if channel == "R":
                        R[y1i:y2i, x1i:x2i] = 255
                    elif channel == "G":
                        G[y1i:y2i, x1i:x2i] = 255
                    else:
                        B[y1i:y2i, x1i:x2i] = 255

                    num_objects += 1

                det_rgb = np.stack([R, G, B], axis=-1)
                Image.fromarray(det_rgb, mode="RGB").save(
                    output_objdetection_dir / f"image_{dataset_counter}_2_{global_image_counter}.png"
                )

                metadata_records.append({
                    "image_index": global_image_counter,
                    "scene_type": int(scene),
                    "num_objects": int(num_objects),
                    "max_overlap": int(max_ov),
                })

                global_image_counter += 1

        self.cached_metadata = metadata_records
        print(f"[LLVIP] Preprocessing complete. Kept {global_image_counter} samples.")



    def write_class_names_csv(self, base_dir, source_path):
        print("[LLVIP] Skipping class_names.csv (no segmentation available).")
        return None
    
    def write_image_meta_data_csv(self, base_dir, source_path, train_val_test_split) -> None:
        if self.cached_metadata is None:
            raise RuntimeError("[LLVIP] Metadata cache not found. Run preprocess() first.")

        print("[LLVIP] Using cached metadata to generate image meta data CSV...")

        base_dir = Path(base_dir)
        raw_metadata = self.cached_metadata

        all_scenes = [rec["scene_type"] for rec in raw_metadata]
        indices = np.arange(len(raw_metadata))

        try:
            parts = [int(p) for p in str(train_val_test_split).split(":")]
            if len(parts) != 3 or sum(parts) != 100:
                raise ValueError()
            train_p, val_p, test_p = parts
        except ValueError:
            print(f"[LLVIP] Invalid split format '{train_val_test_split}'. Using default 25:25:50.")
            train_p, val_p, test_p = 25, 25, 50

        test_ratio = test_p / 100.0
        train_val_indices, test_indices = train_test_split(
            indices, test_size=test_ratio, random_state=42, stratify=all_scenes
        )

        # Rare scene types are kept in train to avoid stratification errors.
        train_val_labels = [all_scenes[i] for i in train_val_indices]
        label_counts = Counter(train_val_labels)

        rare_indices, common_indices = [], []
        for idx, label in zip(train_val_indices, train_val_labels):
            (rare_indices if label_counts[label] < 2 else common_indices).append(idx)

        common_labels = [all_scenes[i] for i in common_indices]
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

        split_map = {int(i): "train" for i in train_indices}
        split_map.update({int(i): "val" for i in val_indices})
        split_map.update({int(i): "test" for i in test_indices})

        final_rows = []
        for i, rec in enumerate(raw_metadata):
            final_rows.append({
                "image_index": rec["image_index"],
                "scene_type": rec["scene_type"],
                "num_objects": rec["num_objects"],
                "max_overlap": rec.get("max_overlap", 0),
                "split": split_map.get(i, "unused"),
            })

        metadata_csv_path = base_dir / "image_meta_data.csv"
        fieldnames = ["image_index", "scene_type", "num_objects", "max_overlap", "split"]

        with open(metadata_csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(final_rows)

        print(f"[LLVIP] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} -> {metadata_csv_path}")
