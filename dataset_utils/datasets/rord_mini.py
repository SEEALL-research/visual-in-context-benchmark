from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps, ImageDraw
import csv
import re
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .base import Dataset
from .registry import register_dataset


@register_dataset("rord_mini")
class RORDMini(Dataset):
    """
    RORD Mini -> object-removal / object-manipulation task:

    Task 0: object-removed / inpainted ground-truth image.
    Task 1: input image with red bounding boxes around removed objects.
    Task 2: input image with removed-object mask regions colored gray.

    Expected source layout:
      source_path/
        input/
        gt/
        object_mask/

    Notes:
    - One sample corresponds to one aligned input image, object-removed ground truth, and object mask.
    - Samples are aligned by common filename stem across `input`, `gt`, and `object_mask`.
    - Object masks are used to derive both red bounding boxes and gray object overlays.
    - Bounding boxes are extracted from connected components in the object mask.
    - Masks are resized with nearest-neighbor interpolation if needed.
    - Output filenames: image_<dataset_counter>_<task_id>_<global_index>.png
    - Metadata stores image index only.
    - Train/val/test splitting is random over aligned sample indices.
    - class_names.csv is skipped because this is not semantic segmentation.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cached_metadata = None

    def download(self, dest_dir: str | Path) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        extracted_dir = dest_dir / "rord-mini"
        if extracted_dir.exists() and any(extracted_dir.iterdir()):
            print(f"[RORD Mini] Already extracted: '{extracted_dir}'")
            return extracted_dir

        zip_paths = sorted(dest_dir.glob("*.zip"))
        print(f"[RORD Mini] Looking for source zip file(s) in: '{dest_dir}'")
        if not zip_paths:
            raise FileNotFoundError(
                f"[RORD Mini] No .zip file found in '{dest_dir}'. "
                f"Please manually download the RORD-mini zip from:\n"
                f"{self.url}\n"
                f"and place the .zip file inside '{dest_dir}'."
            )

        extracted_dir.mkdir(parents=True, exist_ok=True)
        for zip_path in zip_paths:
            print(f"[RORD Mini] Extracting {zip_path.name} → {extracted_dir}")
            with ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(path=extracted_dir)
            zip_path.unlink()

        print("[RORD Mini] Extraction complete.")
        return extracted_dir

    def preprocess(self, base_dir, source_path):
        import os

        base_dir = Path(base_dir)
        source_path = Path(source_path)

        try:
            from scipy.ndimage import label as cc_label
        except Exception:
            cc_label = None

        def find_dir(root: Path, candidates: list[str]) -> Path:
            candidates_l = [c.lower() for c in candidates]

            for p in root.rglob("*"):
                if p.is_dir() and p.name.lower() in candidates_l:
                    return p

            for p in root.rglob("*"):
                if p.is_dir():
                    nm = p.name.lower()
                    if any(c in nm for c in candidates_l):
                        return p

            raise RuntimeError(f"Could not find any of {candidates} under {root}")

        def collect_by_stem(root: Path, exts=(".png", ".jpg", ".jpeg")) -> dict[str, Path]:
            out = {}
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in exts:
                    key = p.stem
                    if key in out:
                        print(f"[RORD Mini] Warning: duplicate stem '{key}': {out[key]} vs {p} (keeping first)")
                        continue
                    out[key] = p
            return out

        def save_as_png(src: Path, dst_png: Path, *, force_mode: str | None = None) -> None:
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im)
                if force_mode is not None:
                    im = im.convert(force_mode)
                else:
                    if im.mode == "CMYK":
                        im = im.convert("RGB")
                im.save(dst_png, format="PNG")

        def mask_to_boxes(mask_bool: np.ndarray, min_pixels: int = 10):
            if cc_label is None:
                ys, xs = np.where(mask_bool)
                if ys.size == 0:
                    return []
                return [(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))]

            lbl, n = cc_label(mask_bool.astype(np.uint8))
            boxes = []
            for k in range(1, n + 1):
                ys, xs = np.where(lbl == k)
                if ys.size < min_pixels:
                    continue
                boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
            return boxes

        # source directories are located flexibly because extracted folder names may vary
        input_dir = find_dir(source_path, ["input"])
        gt_dir    = find_dir(source_path, ["gt"])
        mask_dir  = find_dir(source_path, ["object_mask"])

        # ---- dataset counter ----
        destination_folder_names = sorted(
            name for name in os.listdir(base_dir)
            if name.startswith("images_") and (base_dir / name).is_dir()
        )
        if not destination_folder_names:
            raise RuntimeError(f"No 'images_*' folders found in {base_dir}")

        dataset_counter = destination_folder_names[0].split("_")[1]

        dest_removed = base_dir / f"images_{dataset_counter}_0"
        dest_bbox    = base_dir / f"images_{dataset_counter}_1"
        dest_gray    = base_dir / f"images_{dataset_counter}_2"
        for d in (dest_removed, dest_bbox, dest_gray):
            d.mkdir(parents=True, exist_ok=True)

        # Files are aligned by common filename stem.
        inputs = collect_by_stem(input_dir)
        gts    = collect_by_stem(gt_dir)
        masks  = collect_by_stem(mask_dir, exts=(".png", ".jpg", ".jpeg"))

        common = sorted(set(inputs.keys()) & set(gts.keys()) & set(masks.keys()))
        if not common:
            raise RuntimeError("[RORD Mini] No matching filenames across input/gt/mask.")

        print(f"[RORD Mini] Found {len(common)} aligned triplets (input/gt/mask). Processing images…")

        bbox_thickness = 5
        gray_rgb = (128, 128, 128)

        for i, stem in enumerate(tqdm(common, desc="[RORD Mini] Processing images", unit="image")):
            in_p   = inputs[stem]
            gt_p   = gts[stem]
            mask_p = masks[stem]

            save_as_png(gt_p, dest_removed / f"image_{dataset_counter}_0_{i}.png")

            with Image.open(in_p) as im_rgb:
                im_rgb = ImageOps.exif_transpose(im_rgb).convert("RGB")

            with Image.open(mask_p) as im_m:
                im_m = ImageOps.exif_transpose(im_m).convert("L")

            if im_m.size != im_rgb.size:
                # nearest-neighbor resizing preserves binary mask structure
                im_m = im_m.resize(im_rgb.size, resample=Image.NEAREST)

            mask = (np.array(im_m) > 0)

            # task 1 and task 2 are alternative visual encodings derived from the same object mask
            # connected components convert mask regions into boxes
            im_bbox = im_rgb.copy()
            draw = ImageDraw.Draw(im_bbox)
            for (x0, y0, x1, y1) in mask_to_boxes(mask):
                draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=bbox_thickness)
            im_bbox.save(dest_bbox / f"image_{dataset_counter}_1_{i}.png", format="PNG")

            arr = np.array(im_rgb)
            arr[mask] = gray_rgb
            Image.fromarray(arr).save(dest_gray / f"image_{dataset_counter}_2_{i}.png", format="PNG")

        self.cached_metadata = [{"image_index": i} for i in range(len(common))]
        print(f"[RORD Mini] Preprocessing complete. Processed {len(common)} aligned triplets.")

    def write_class_names_csv(self, base_dir, source_path):
        print("[RORD Mini] Skipping class_names.csv (no segmentation available).")
        return None
        
    def write_image_meta_data_csv(self, base_dir, source_path=None, train_val_test_split="25:25:50"):
        if self.cached_metadata is not None:
            print("[RORD Mini] Using cached metadata to generate image meta data CSV...")
        else:
            raise RuntimeError(
                "[RORD Mini] Metadata cache not found. You must run the `preprocess()` method before calling `write_image_meta_data_csv()`."
            )

        base_dir = Path(base_dir)

        task_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("images_")])
        if not task_dirs:
            raise RuntimeError(f"[RORD Mini] No 'images_*' folders found in {base_dir}")

        IMG_RE = re.compile(r"^image_\d+_\d+_(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)

        def indices_in_dir(d: Path) -> set[int]:
            s = set()
            for f in d.iterdir():
                if f.is_file():
                    m = IMG_RE.match(f.name)
                    if m:
                        s.add(int(m.group(1)))
            return s

        # metadata uses the intersection of indices across task folders to ensure all tasks are aligned
        common = None
        for d in task_dirs:
            s = indices_in_dir(d)
            common = s if common is None else (common & s)

        indices = sorted(common) if common else []
        if not indices:
            raise RuntimeError("[RORD Mini] No common indices found across task folders.")

        try:
            train_p, val_p, test_p = [int(x) for x in str(train_val_test_split).split(":")]
            if train_p + val_p + test_p != 100:
                raise ValueError
        except Exception:
            print(f"[RORD Mini] Invalid split '{train_val_test_split}', using 25:25:50")
            train_p, val_p, test_p = 25, 25, 50

        test_size = test_p / 100.0
        val_size_of_trainval = val_p / (train_p + val_p)

        trainval, test = train_test_split(indices, test_size=test_size, random_state=42, shuffle=True, stratify=None)
        train, val = train_test_split(trainval, test_size=val_size_of_trainval, random_state=42, shuffle=True, stratify=None)

        train_set, val_set, test_set = set(train), set(val), set(test)

        rows = []
        for idx in indices:
            if idx in train_set:
                split = "train"
            elif idx in val_set:
                split = "val"
            else:
                split = "test"
            rows.append({"image_index": int(idx), "split": split})

        out_path = base_dir / "image_meta_data.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image_index", "split"])
            w.writeheader()
            w.writerows(rows)

        print(f"[RORD Mini] Created image_meta_data.csv with split {train_p}:{val_p}:{test_p} -> {out_path}")


