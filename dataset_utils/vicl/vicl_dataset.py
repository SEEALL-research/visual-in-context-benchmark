from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import csv
import random
import json
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image

# ---- task helpers (moved out of this file) ----
from .tasks.transforms import (
    default_image_transform,
    default_mask_transform,
    default_depth_transform,
    default_inpaint_mask_transform,
    default_edge_transform
)

from .tasks.palettes import (
    hash_palette,
    select_spread_colors,
    load_color_list_csv,
)

from .tasks.colorization import build_colorization_sample
from .tasks.inpainting import build_inpainting_sample
from .tasks.depth import build_depth_sample
from .tasks.segmentation import build_segmentation_sample
from .tasks.flip import build_flip_sample
from .tasks.denoising import build_denoising_sample
from .tasks.rotation import build_rotation_sample
from .tasks.img2img import build_img2img_sample

def generate_procedural_mask(image_size: int, seed: int, mask_kind: str, size_range: Tuple[float, float]) -> torch.Tensor:
    """Build a deterministic 0/1 inpainting mask used to occlude a region of the image.

    Center is drawn from the inner 50% so the masked area always touches image
    content. Determinism via ``seed`` is what lets query+context use the same
    mask in ``same_context_mask`` mode.
    """
    H = W = image_size
    rng = random.Random(seed)

    mask = np.zeros((H, W), dtype=np.float32)
    smin, smax = size_range
    smin = max(0.0, min(1.0, float(smin)))
    smax = max(smin, min(1.0, float(smax)))
    size = rng.uniform(smin, smax) * min(H, W)

    cx = rng.uniform(0.25 * W, 0.75 * W)
    cy = rng.uniform(0.25 * H, 0.75 * H)

    if mask_kind == "ellipse":
        rx = size * rng.uniform(0.8, 1.2)
        ry = size * rng.uniform(0.8, 1.2)
        yy, xx = np.ogrid[:H, :W]
        m = (((xx - cx) / (rx + 1e-6)) ** 2 + ((yy - cy) / (ry + 1e-6)) ** 2) <= 1.0
        mask[m] = 1.0
    else:
        w = size * rng.uniform(0.8, 1.2)
        h = size * rng.uniform(0.8, 1.2)
        x0 = int(max(0, round(cx - w / 2)))
        y0 = int(max(0, round(cy - h / 2)))
        x1 = int(min(W, round(cx + w / 2)))
        y1 = int(min(H, round(cy + h / 2)))
        mask[y0:y1, x0:x1] = 1.0

    return torch.from_numpy(mask)


def apply_denoising_noise(
    img: torch.Tensor,
    seed: int,
    noise_type: str,
    std: float,
    clip: bool = True,
    return_noise: bool = True
) -> Dict[str, Any]:
    """Apply Gaussian or salt-and-pepper noise with a fully deterministic generator.

    For ``saltpepper`` ``std`` is interpreted as the corruption probability
    ``p`` (half pixels go to 0, half to 1). Returns a dict with the noisy
    image, the noise epsilon (Gaussian only) and the std actually used.
    """
    gen = torch.Generator(device=img.device)
    gen.manual_seed(seed)

    noise = None

    if noise_type == "saltpepper":
        # std is reused as Bernoulli probability p in [0,1]
        p = max(0.0, min(1.0, std))
        u = torch.rand(img.shape, generator=gen, device=img.device, dtype=img.dtype)

        noisy = img.clone()
        noisy[u < (p / 2.0)] = 0.0
        noisy[(u >= (p / 2.0)) & (u < p)] = 1.0

        noise = None
    else:
        # x_noisy = x + std * eps, eps ~ N(0,1)
        eps = torch.randn(img.shape, generator=gen, device=img.device, dtype=img.dtype)
        noisy = img + std * eps
        if return_noise:
            noise = eps

    if clip:
        noisy = noisy.clamp(0.0, 1.0)

    return {"noisy": noisy, "noise": noise, "std": std}


class VicLDatasetFromCSV(Dataset):
    """CSV-driven dataset that yields VICL samples for ``pipeline_2.py``.

    Each row in the split CSV defines one query image and a list of context
    image indices, all expressed as integer indices into the dataset's image
    folder. This class owns I/O (paths, CSV/metadata parsing, palette setup)
    and delegates per-task input/target assembly to the builders in
    ``vicl/tasks/*.py``.

    Directory layout assumed by default:
      - ``root/images_<dataset_id>_<query_dir_idx>/``  -- query images
      - ``root/images_<dataset_id>_<target_dir_idx>/`` -- task targets (when needed)
      - ``root/image_meta_data.csv``                   -- optional per-image metadata
    Files within each folder are named ``image_<dataset_id>_<dir_idx>_<index>.<ext>``.
    """

    def __init__(
        self,
        root: str | Path,
        csv_path: str | Path,
        dataset_id: int,
        task: str = "segmentation",
        task_idx: str ="1",
        query_dir_idx: Optional[str | int] = None,
        target_dir_idx: Optional[str | int] = None,
        image_size: int = 224,
        k_context: Optional[int] = None,
        split_filter: Optional[str] = None,
        image_dir_name: Optional[str] = None,
        label_dir_name: Optional[str] = None,
        image_prefix: str = "image",
        image_ext: str = ".png",
        label_ext: str = ".png",
        transform_img=None,
        transform_mask=None,
        transform_depth=None,
        transform_inpaint_mask=None,
        transform_edge=None,
        inpaint_fill_value: float = 0.0,
        proc_mask_kind: str = "rectangle",  # "rectangle" | "ellipse"
        proc_mask_size_range: Tuple[float, float] = (0.25, 0.5),
        same_context_mask: bool = True,
        seed: int = 0,
        class_names_csv: Optional[str | Path] = None,
        color_palette: Optional[torch.Tensor] = None,  # (N,3) in [0,1] or [0,255]
        color_list_csv: Optional[str | Path] = None,   # big R-G-B list; will be sampled
        depth_min: float = 0.0,
        depth_max: float = 10.0,
        depth_num_bins: int = 256,
        depth_invalid_value: Optional[float] = None,
        flip_mode: str = "horizontal",  # "horizontal" | "vertical" | "random"
        # ---- denoising ----
        denoise_noise_type: str = "gaussian",          # "gaussian" | "saltpepper"
        denoise_std: Optional[float] = None,
        denoise_clip: bool = True,                    # clamp to valid range after noise
        denoise_same_std_for_context: bool = False,   # reuse query std for all contexts
        denoise_return_noise: bool = True,            # include epsilon/noise tensor in output
        # ---- rotation ----
        rotation_angle: int = 90,
        # ---- segmentation ----
        segmentation_target_mode: str = "rgb"

    ) -> None:
        # ----- core identity / which task this dataset is configured for -----
        self.root = Path(root)
        self.csv_path = Path(csv_path)
        self.dataset_id = int(dataset_id)
        self.task = task.lower()

        # tasks that read a per-image GT from a separate target folder
        self.need_labels = self.task in {
            "segmentation",
            "depth",
            "object-detection",
            "edge-detection",
            "style-transfer",
            "keypoint-detection",
            "object-removal",
        }

        # query_dir_idx selects which images_<dataset_id>_<idx> folder is the input;
        # target_dir_idx points at the matching GT folder when one is needed.
        task_idx_str = str(task_idx).strip().rstrip(",")
        if query_dir_idx is None:
            query_dir_idx = 0
        self.query_dir_idx = str(query_dir_idx)

        if target_dir_idx is None:
            target_dir_idx = task_idx_str if self.need_labels else None
        self.target_dir_idx = None if target_dir_idx is None else str(target_dir_idx)
        self.image_size = int(image_size)
        self.k_context = k_context
        self.split_filter = split_filter
        self.image_prefix = image_prefix
        self.image_ext = image_ext
        self.label_ext = label_ext

        self.inpaint_fill_value = float(inpaint_fill_value)
        self.proc_mask_kind = proc_mask_kind.lower()
        self.proc_mask_size_range = proc_mask_size_range
        self.same_context_mask = same_context_mask
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.depth_num_bins = int(depth_num_bins)
        self.depth_invalid_value = None if depth_invalid_value is None else float(depth_invalid_value)
        self.flip_mode = str(flip_mode).lower()
        self.segmentation_target_mode = segmentation_target_mode.lower()

        self._base_seed = seed

        # Optional per-image metadata (e.g. keypoint annotations). Indexed by the
        # integer image_index. Missing file is non-fatal: only tasks that need
        # this metadata (currently keypoint-detection) will degrade gracefully.
        self.image_meta_path = self.root / "image_meta_data.csv"
        self.image_meta: Dict[int, Dict[str, str]] = {}

        if self.image_meta_path.exists():
            with open(self.image_meta_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    if "image_index" not in r:
                        continue
                    try:
                        ii = int(r["image_index"])
                    except Exception:
                        continue
                    self.image_meta[ii] = r
        else:
            self.image_meta = {}
            warnings.warn(
                f"[VICL] image_meta_data.csv not found at {self.image_meta_path}; "
                "continuing without image metadata."
            )

        # Segmentation only: class names + reference palette and a remap
        # from on-disk (raw) class IDs to a contiguous internal range.
        self.class_names_csv = Path(class_names_csv) if class_names_csv is not None else None
        self.color_list_csv = Path(color_list_csv) if color_list_csv is not None else None
        self.class_names: Optional[List[str]] = None
        self.num_classes: Optional[int] = None

        # raw on-disk class id <-> internal contiguous id (built from class_names_csv)
        self.class_id_to_new: Dict[int, int] = {}
        self.new_to_class_id: List[int] = []

        self.denoise_noise_type = str(denoise_noise_type).lower()
        self.denoise_std = None if denoise_std is None else float(denoise_std)
        self.denoise_clip = bool(denoise_clip)
        self.denoise_return_noise = bool(denoise_return_noise)
        self.rotation_angle = int(rotation_angle)
        if self.rotation_angle not in (90, 180, 270):
            raise ValueError(f"rotation_angle must be 90/180/270, got {self.rotation_angle}")



        # An explicit palette short-circuits class_names_csv / color_list_csv parsing.
        if color_palette is not None:
            if isinstance(color_palette, np.ndarray):
                color_palette = torch.from_numpy(color_palette)
            if not torch.is_tensor(color_palette):
                raise TypeError("color_palette must be a torch.Tensor or numpy array")
            if color_palette.ndim != 2 or color_palette.shape[1] != 3:
                raise ValueError(f"color_palette must have shape (N,3), got {tuple(color_palette.shape)}")
            cp = color_palette.float()
            if cp.max() > 1.0:
                cp = cp / 255.0
            self.color_palette = cp
            self.num_classes = int(cp.shape[0])
        else:
            self.color_palette = None  # initialized later for segmentation

        # Folder layout: images_<dataset_id>_<idx>/ for both query and target dirs.
        self.img_dir = self.root / (image_dir_name or f"images_{self.dataset_id}_{self.query_dir_idx}")

        self.lbl_dir = None
        if self.need_labels:
            if self.target_dir_idx is None:
                raise ValueError(f"Task '{self.task}' needs targets, but target_dir_idx is None.")
            self.lbl_dir = self.root / (label_dir_name or f"images_{self.dataset_id}_{self.target_dir_idx}")

        # --- existence checks ---
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Images folder not found: {self.img_dir}")
        if self.need_labels and (self.lbl_dir is None or not self.lbl_dir.exists()):
            raise FileNotFoundError(f"Labels folder required for task '{self.task}', not found: {self.lbl_dir}")

        # Modality-specific resize/normalization: BICUBIC for RGB, NEAREST for
        # label masks, min-max-norm for depth, max-pool for edge maps.
        self.transform_img = transform_img or (lambda im: default_image_transform(im, self.image_size))
        self.transform_mask = transform_mask or (lambda m: default_mask_transform(m, self.image_size))
        self.transform_depth = transform_depth or (lambda d: default_depth_transform(d, self.image_size))
        self.transform_inpaint_mask = (
            transform_inpaint_mask or (lambda m: default_inpaint_mask_transform(m, self.image_size))
        )
        self.transform_edge = transform_edge or (lambda e: default_edge_transform(e, self.image_size))

        # The split CSV is the source of truth for which (query, contexts)
        # tuples this dataset yields. Required columns:
        #   query_image_index, query_split, context_image_indices
        # Rows whose ``query_split`` doesn't match ``split_filter`` are skipped.
        rows: List[Dict[str, str]] = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = [h.strip() for h in (reader.fieldnames or [])]
            required = {"query_image_index", "query_split", "context_image_indices"}
            missing = required - set(headers)
            if missing:
                raise ValueError(f"CSV missing required columns: {sorted(missing)}")
            for r in reader:
                if self.split_filter and r["query_split"].strip() != self.split_filter:
                    continue
                rows.append(r)

        if len(rows) == 0:
            raise ValueError("No rows to load after split filtering (or CSV empty).")

        # Materialize the (query, contexts) tuples in the order the CSV gives us.
        # ``self.items[i]`` is what __getitem__(i) will resolve.
        self.items: List[Dict[str, Any]] = []
        for r in rows:
            qidx = int(r["query_image_index"])
            ctx_list_raw = r["context_image_indices"]
            # accept either comma- or whitespace-separated indices in the CSV cell
            ctx_indices = [int(s) for s in ctx_list_raw.replace(",", " ").split() if s.isdigit()]
            if self.k_context is not None:
                ctx_indices = ctx_indices[: self.k_context]
            # never use the query as its own in-context example
            ctx_indices = [i for i in ctx_indices if i != qidx]

            self.items.append(
                {
                    "query_index": qidx,
                    "split": r["query_split"].strip(),
                    "context_indices": ctx_indices,
                }
            )

        # palette init if needed
        self._init_base_palette()
        print(f"[VICL] task={self.task} query_dir_idx={self.query_dir_idx} target_dir_idx={self.target_dir_idx}")


    # ---------------- palette init (segmentation only) ----------------

    def _read_num_classes_from_class_names_csv(self) -> Optional[int]:
        """Parse ``class_names_csv`` and build the raw<->internal class id remap.

        Side-effects: populates ``self.class_names``, ``self.new_to_class_id``,
        ``self.class_id_to_new``. Returns the class count or ``None`` when the
        file is absent/malformed (caller falls back to a hash palette).
        """
        p = self.class_names_csv
        if p is None or not p.exists():
            return None

        try:
            with open(p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=",")
                if not reader.fieldnames or ("class_id" not in reader.fieldnames) or ("class_name" not in reader.fieldnames):
                    return None

                names: List[str] = []
                raw_ids: List[int] = []
                for row in reader:
                    cid_str = (row.get("class_id") or "").strip()
                    if cid_str == "":
                        continue
                    cid = int(cid_str)
                    cname = (row.get("class_name") or "").strip()

                    raw_ids.append(cid)
                    names.append(cname)

                if not names:
                    return None

                self.class_names = names
                self.new_to_class_id = raw_ids[:]                 # internal -> raw
                self.class_id_to_new = {cid: i for i, cid in enumerate(raw_ids)}  # raw -> internal
                return len(names)
        except Exception:
            return None

    def _remap_labels_np(self, arr: np.ndarray) -> np.ndarray:
        """LUT-remap raw class IDs in ``arr`` to internal contiguous IDs.

        Class IDs not present in the remap map to 255 (ignore index). No-op if
        no remap was loaded.
        """
        if not self.class_id_to_new:
            return arr

        lut_size = max(self.class_id_to_new.keys()) + 1
        lut = np.full(lut_size, 255, dtype=np.int64)  # 255 = ignore index

        for raw_id, new_id in self.class_id_to_new.items():
            if 0 <= raw_id < lut_size:
                lut[raw_id] = int(new_id)

        out = arr.copy()
        mask = (arr >= 0) & (arr < lut_size)
        out[mask] = lut[arr[mask]]
        return out


    def _init_base_palette(self) -> None:
        """Resolve ``num_classes`` and ``color_palette`` for segmentation.

        Resolution order: explicit ``color_palette`` arg > spread-sampled
        ``color_list_csv`` > deterministic ``hash_palette`` fallback.
        """
        if self.task != "segmentation":
            return

        # already provided
        if self.color_palette is not None:
            if self.num_classes is None:
                self.num_classes = int(self.color_palette.shape[0])
            return

        num_from_names = self._read_num_classes_from_class_names_csv()

        # use big palette list if available
        if self.color_list_csv is not None and self.color_list_csv.exists():
            full = load_color_list_csv(self.color_list_csv)  # (N,3) in [0,1]
            self.num_classes = int(num_from_names or full.shape[0])

            if full.shape[0] < self.num_classes:
                raise ValueError(
                    f"color_list_csv provides only {full.shape[0]} colors, but need {self.num_classes} classes."
                )

            idxs = select_spread_colors(base_palette=full, num_classes=self.num_classes)
            self.color_palette = full[idxs]
            return

        # fallback
        if num_from_names is not None:
            self.num_classes = int(num_from_names)
            self.color_palette = hash_palette(self.num_classes)
        else:
            self.num_classes = None
            self.color_palette = hash_palette(256)

    # ---------------- path helpers ----------------
    # File naming convention: <prefix>_<dataset_id>_<dir_idx>_<index><ext>

    def _image_path(self, index: int) -> Path:
        return self.img_dir / f"{self.image_prefix}_{self.dataset_id}_{self.query_dir_idx}_{index}{self.image_ext}"

    def _label_path(self, index: int, ext: Optional[str] = None) -> Path:
        if self.lbl_dir is None or self.target_dir_idx is None:
            raise RuntimeError("Target directory not configured (lbl_dir/target_dir_idx is None).")
        use_ext = self.label_ext if ext is None else ext
        return self.lbl_dir / f"{self.image_prefix}_{self.dataset_id}_{self.target_dir_idx}_{index}{use_ext}"

    # ----------------- inpainting helpers -----------------

    def _gen_procedural_mask(self, index: int) -> torch.Tensor:
        """Per-image deterministic procedural mask (seed mixes dataset seed + image index)."""
        seed = self._base_seed * 1000003 + index * 9176
        return generate_procedural_mask(
            image_size=self.image_size,
            seed=seed,
            mask_kind=self.proc_mask_kind,
            size_range=self.proc_mask_size_range
        )
    
    # --------------- keypoint-detection helpers ---------------
    def _get_gt_keypoints_from_meta(self, index: int) -> Optional[Dict[str, Any]]:
        """Read keypoint GT for image ``index`` out of ``image_meta_data.csv``.

        Reads columns ``present_keypoints`` (ordering), ``kp_by_part`` (JSON
        dict ``part_id -> [x, y]``) and ``kp_radius_px`` (PCK tolerance).
        Returns ``None`` if metadata is missing or unparseable -- callers fill
        in safe defaults so the rest of the pipeline still works.
        """
        if not self.image_meta:
            return None
        rec = self.image_meta.get(index)
        if rec is None:
            return None

        kp_str = (rec.get("kp_by_part") or "").strip()
        if kp_str == "":
            return None

        # Parse kp_by_part (csv.DictReader already unescapes doubled quotes)
        try:
            raw = json.loads(kp_str)  # keys become strings
            kp_by_part = {int(k): (int(v[0]), int(v[1])) for k, v in raw.items()}
        except Exception:
            return None

        # Stable order from present_keypoints (fallback: sort keys)
        pk = (rec.get("present_keypoints") or "").strip().strip('"')
        if pk == "":
            part_ids = sorted(kp_by_part.keys())
        else:
            part_ids = [int(s) for s in pk.replace(",", " ").split() if s.strip().isdigit()]

        pts_xy = [kp_by_part[pid] for pid in part_ids if pid in kp_by_part]

        try:
            radius_px = float(rec.get("kp_radius_px", 5))
        except Exception:
            radius_px = 5.0

        return {"kp_by_part": kp_by_part, "pts_xy": pts_xy, "radius_px": radius_px}
    
    def _attach_keypoint_meta(self, sample: Dict[str, Any], qidx: int) -> None:
        """Add GT keypoint fields to ``sample`` so downstream PCK evaluation has what it needs.

        Empty defaults are used when no metadata exists, which keeps the
        sample dict shape stable across batches.
        """
        kp = self._get_gt_keypoints_from_meta(qidx)
        if kp is None:
            sample["gt_keypoints_by_part"] = {}
            sample["gt_keypoints_xy"] = torch.empty((0, 2), dtype=torch.long)
            sample["kp_radius_px"] = 5.0
            return

        sample["gt_keypoints_by_part"] = kp["kp_by_part"]  # dict pid -> (x,y)
        sample["gt_keypoints_xy"] = torch.tensor(kp["pts_xy"], dtype=torch.long)  # (K,2) (x,y)
        sample["kp_radius_px"] = float(kp["radius_px"])

    # --------------- denoising helpers -------------------
    def _denoise_seed(self, index: int, is_query: bool) -> int:
        """Per-item, role-aware seed -- query and contexts get distinct but deterministic noise patterns."""
        base = self._base_seed * 1000003 + index * 9176
        return base + (1337 if is_query else 7331)

    def _apply_denoise_noise(
        self,
        img: torch.Tensor,
        index: int,
        is_query: bool,
        fixed_std: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Wrap ``apply_denoising_noise`` with this dataset's std and per-item seed."""

        # one shared std across the whole dataset call (overridable per-call)
        if fixed_std is not None:
            std = float(fixed_std)
        elif self.denoise_std is not None:
            std = float(self.denoise_std)
        else:
            raise ValueError(
                "No denoise std configured. Set denoise_std (e.g. 0.25). "
                "If you want a range, add denoise_std_range and sampling logic."
            )

        # ---- deterministic RNG for the noise pattern ----
        seed = self._denoise_seed(index, is_query)
        
        return apply_denoising_noise(
            img=img,
            seed=seed,
            noise_type=self.denoise_noise_type,
            std=std,
            clip=self.denoise_clip,
            return_noise=self.denoise_return_noise
        )

    # ---------------- load helpers ----------------

    def _load_image_raw(self, p: Path) -> torch.Tensor:
        """Read an RGB image at original resolution as a (3,H,W) float in [0,1]."""
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def _load_depth_npy_raw_resized(self, p: Path) -> torch.Tensor:
        """Load metric depth from a .npy/.npz file and nearest-resize to model resolution."""
        arr = np.load(p)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"Depth array must be 2D, got shape {arr.shape} from {p}")

        d = torch.from_numpy(arr.astype(np.float32))  # (H,W) raw units
        d = d.unsqueeze(0).unsqueeze(0)               # (1,1,H,W)
        d = F.interpolate(d, size=(self.image_size, self.image_size),
                        mode="nearest-exact", align_corners=False)
        return d.squeeze(0).squeeze(0)

    def _load_target(self, index: int) -> Optional[torch.Tensor]:
        """Resized model-ready target for image ``index`` (modality depends on task).

        Returns: (3,H,W) RGB for image-target tasks, (H,W) long for segmentation,
        (H,W) float for depth, (H,W) float in {0,1} for inpainting masks, ``None``
        when the task doesn't need a target or the file is missing.
        """
        if not self.need_labels:
            return None
        p = self._label_path(index)
        if not p.exists():
            return None
        if self.task in {"object-detection", "style-transfer", "keypoint-detection", "object-removal"}:
            with Image.open(p) as lab:
                return self.transform_img(lab.convert("RGB"))

        if self.task == "edge-detection":
            with Image.open(p) as lab:
                # max-pool downsample; PIL resize would smear single-pixel edges.
                return self.transform_edge(lab)

        if self.task == "segmentation":
            raw_lbl = self._load_target_raw(index)  # already remapped internal IDs
            if raw_lbl is None:
                return None
            t = raw_lbl.unsqueeze(0).unsqueeze(0).float()  # (1,1,H,W)
            t = F.interpolate(t, size=(self.image_size, self.image_size), mode="nearest-exact")
            return t.squeeze(0).squeeze(0).long()
        if self.task == "depth":
            if (getattr(self, "depth_source", "image") == "npy") or (p.suffix.lower() in {".npy", ".npz"}):
                return self._load_depth_npy_raw_resized(p)
            with Image.open(p) as lab:
                return self.transform_depth(lab)
        if self.task == "inpainting":
            with Image.open(p) as lab:
                return self.transform_inpaint_mask(lab)
        return None

    def _load_query_image_raw(self, index: int) -> Optional[torch.Tensor]:
        """Query image at ORIGINAL resolution -- used as a fallback ``target_raw``.

        Returns ``(3,H,W)`` float in ``[0,1]`` or ``None`` if the file is missing.
        """
        p = self._image_path(index)
        if not p.exists():
            return None
        return self._load_image_raw(p)

    def _load_target_raw(self, index: int) -> Optional[torch.Tensor]:
        """Raw GT at ORIGINAL resolution; per-task representation:
            - segmentation: (H,W) long, already remapped to internal IDs
            - depth:        (H,W) float metric (npy/npz preferred)
            - other img tasks with a target dir: (3,H,W) uint8 RGB
        Used by builders to render a high-resolution target_raw for evaluation/viz.
        """
        if not self.need_labels or self.lbl_dir is None:
            return None

        p = self._label_path(index)
        if not p.exists():
            return None

        if self.task == "segmentation":
            with Image.open(p) as lab:
                arr = np.array(lab.convert("L"), dtype=np.int64)

            # binary masks (0/255) are interpreted as foreground/background
            u = np.unique(arr)
            if set(u.tolist()).issubset({0, 255}):
                arr = (arr == 255).astype(np.int64)
                return torch.from_numpy(arr)

            # otherwise expect class IDs; remap to internal contiguous IDs
            arr = self._remap_labels_np(arr)
            return torch.from_numpy(arr)

        if self.task == "depth":
            if p.suffix.lower() in {".npy", ".npz"}:
                arr = np.load(p)
                if arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                if arr.ndim != 2:
                    raise ValueError(f"Raw depth array must be 2D, got {arr.shape} from {p}")
                return torch.from_numpy(arr.astype(np.float32))

            with Image.open(p) as lab:
                depth = lab.convert("I") if lab.mode not in ("I", "I;16", "L") else lab
                arr = np.array(depth).astype(np.float32)
            return torch.from_numpy(arr)

        # default: raw RGB target from target_dir_idx (original resolution)
        with Image.open(p) as lab:
            arr = np.array(lab.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        
    # ---------------- segmentation helpers ----------------

    def _get_present_class_ids(self, label_tensor: Optional[torch.Tensor]) -> torch.Tensor:
        """Unique in-range class IDs found in a 2D label map (used to drive evaluation scope)."""
        if label_tensor is None:
            return torch.empty(0, dtype=torch.long)

        t = label_tensor
        if t.ndim == 3 and t.shape[0] == 1:
            t = t[0]
        if t.ndim != 2:
            raise ValueError(f"_get_present_class_ids expects 2D label map, got {tuple(t.shape)}")

        u = torch.unique(t.view(-1).long())

        # keep only in-range IDs
        if self.num_classes is not None:
            u = u[(u >= 0) & (u < int(self.num_classes))]
        return u


    def get_seg_color_map(self, as_uint8: bool = True) -> Dict[int, Tuple[int, int, int]]:
        """Public accessor -- returns ``{class_id: (R,G,B)}`` for downstream visualization."""
        if self.task != "segmentation":
            raise RuntimeError("get_seg_color_map is only meaningful for segmentation.")
        if self.color_palette is None or self.num_classes is None:
            raise RuntimeError("color_palette / num_classes not initialized yet.")

        pal = self.color_palette.detach().cpu()
        if as_uint8:
            pal = (pal * 255.0).round().clamp(0, 255).to(torch.uint8)

        cmap: Dict[int, Tuple[int, int, int]] = {}
        for cid in range(int(self.num_classes)):
            r, g, b = pal[cid].tolist()
            cmap[cid] = (int(r), int(g), int(b))
        return cmap
    # ------------- Depth estimation helpers ------------
    # NOTE: ``tasks.depth.depth_raw_to_bins`` is the version actually used by
    # the dataset; these are kept as instance methods for external callers and
    # debugging notebooks.
    def depth_to_bin_labels(
        self,
        depth_raw_hw: torch.Tensor,   # (H,W) float raw units
        num_bins: int,
        depth_min: float,
        depth_max: float,
        ignore_index: int = 255,
        invalid_mask: Optional[torch.Tensor] = None,  # (H,W) bool
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Quantize metric depth into bin indices over ``[depth_min, depth_max]``."""
        d = depth_raw_hw.float()

        # invalid values: NaN/Inf or user-provided mask
        bad = ~torch.isfinite(d)
        if invalid_mask is not None:
            bad = bad | invalid_mask

        # normalize with GLOBAL range
        denom = max(depth_max - depth_min, eps)
        x = (d - depth_min) / denom
        x = x.clamp(0.0, 1.0)

        # nearest-bin (centers)
        idx = (x * (num_bins - 1)).round().long()
        idx[bad] = ignore_index
        return idx
    def bins_to_turbo_rgb(self, bin_ids: torch.Tensor, lut: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
        """Render quantized depth bins to (3,H,W) Turbo RGB; ``ignore_index`` -> black."""
        # bin_ids: (H,W) long
        H, W = bin_ids.shape
        rgb = lut[bin_ids.clamp(0, lut.shape[0]-1)]  # (H,W,3)
        if ignore_index is not None:
            rgb[bin_ids == ignore_index] = 0.0
        return rgb.permute(2, 0, 1).contiguous()     # (3,H,W)

    # ---------------- Dataset API ----------------

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Resolve one VICL sample: load images, run the task builder, attach metadata.

        Pipeline:
          1. Load + resize query image (also keep raw uint8 copy for hi-res GT).
          2. Load + resize all context images that exist on disk.
          3. Dispatch to the task-specific ``build_*_sample`` to produce
             ``query`` / ``target`` / ``contexts`` and any task extras.
          4. Backfill ``target_raw`` with raw GT, then raw query image, then
             the resized target so the field is always present.
          5. Pack the result into the stable dict consumed by ``pipeline_2.py``.
        """
        item = self.items[idx]
        qidx: int = item["query_index"]
        cidxs: List[int] = item["context_indices"]
        split: str = item["split"]

        # 1) Query image: keep both the resized model-input and an uint8 raw copy.
        q_img_path = self._image_path(qidx)

        if not q_img_path.exists():
            raise FileNotFoundError(f"Query image not found: {q_img_path}")

        with Image.open(q_img_path) as im:
            im_rgb = im.convert("RGB")

            query_rgb = self.transform_img(im_rgb)  # resized (3,H,W) float

            # original-resolution copy used by builders to construct target_raw
            arr_raw = np.array(im_rgb, dtype=np.uint8)
            query_rgb_raw = torch.from_numpy(arr_raw).permute(2, 0, 1).contiguous()


        # 2) Resized context images keyed by index so builders can look them up.
        # Missing files are dropped silently: cidxs_present below is the truth.
        context_imgs: Dict[int, torch.Tensor] = {}
        for ci in cidxs:
            p = self._image_path(ci)
            if not p.exists():
                continue
            with Image.open(p) as cim:
                context_imgs[ci] = self.transform_img(cim.convert("RGB"))

        cidxs_present = [ci for ci in cidxs if ci in context_imgs]

        # closure passed to colorization/inpainting so contexts can carry hi-res target_raw
        def load_raw_rgb(i: int) -> Optional[torch.Tensor]:
            p = self._image_path(i)
            if not p.exists():
                return None
            return self._load_image_raw(p)

        # 3) Task dispatch -- each builder lives in vicl/tasks/*.py

        if self.task == "colorization":
            out = build_colorization_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                query_rgb_raw=query_rgb_raw,
                context_imgs=context_imgs,
                load_context_raw_rgb=load_raw_rgb,
            )

        elif self.task == "inpainting":
            out = build_inpainting_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                query_rgb_raw=query_rgb_raw,
                context_imgs=context_imgs,
                gen_mask=self._gen_procedural_mask,
                same_context_mask=self.same_context_mask,
                inpaint_fill_value=self.inpaint_fill_value,
                load_context_raw_rgb=load_raw_rgb,
            )

        elif self.task == "flip":
            out = build_flip_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                flip_mode=self.flip_mode,
                seed=self._base_seed,
                query_rgb_raw=query_rgb_raw
            )

        elif self.task == "depth":
            out = build_depth_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                load_target_resized=self._load_target,
                load_target_raw=self._load_target_raw,
                invalid_value=self.depth_invalid_value,
                num_bins=self.depth_num_bins, 
                depth_min=self.depth_min,
                depth_max=self.depth_max,
            )

        elif self.task in {"object-detection", "edge-detection", "style-transfer", "keypoint-detection", "object-removal"}:
            out = build_img2img_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                load_target_resized=self._load_target,
                load_target_raw=self._load_target_raw,
            )


        elif self.task == "segmentation":
            if self.color_palette is None:
                # should not happen (init runs), but safe fallback
                self.color_palette = hash_palette(256)
                self.num_classes = self.num_classes or int(self.color_palette.shape[0])

            out = build_segmentation_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                load_target_resized=self._load_target,
                load_target_raw=self._load_target_raw,
                get_present_class_ids=self._get_present_class_ids,
                color_palette=self.color_palette,
                num_classes=self.num_classes,
                target_mode=self.segmentation_target_mode,
            )
            out["seg_num_classes"] = int(self.num_classes) if self.num_classes is not None else 256
        
        elif self.task == "denoising":
            fixed_std = self.denoise_std
            if fixed_std is None:
                raise ValueError("denoise_std is None. Set a fixed denoise_std (e.g. 0.25).")

            def apply_noise(img: torch.Tensor, index: int, is_query: bool):
                return self._apply_denoise_noise(
                    img=img,
                    index=index,
                    is_query=is_query,
                    fixed_std=fixed_std,   # SAME std for query + all contexts + all samples
                )

            out = build_denoising_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                apply_noise=apply_noise,
                query_rgb_raw=query_rgb_raw, 
            )
        
        elif self.task == "rotation":
            out = build_rotation_sample(
                qidx=qidx,
                cidxs=cidxs_present,
                query_rgb=query_rgb,
                context_imgs=context_imgs,
                angle_deg=self.rotation_angle,          # same for query + all contexts
                query_rgb_raw=query_rgb_raw
            )

        else:
            # Unknown task -- return a minimal sample so the pipeline doesn't crash.
            out = {
                "query": query_rgb,
                "target": self._load_target(qidx),
                "target_raw": None,
                "target_raw_shape": None,
                "contexts": [
                    {
                        "index": ci,
                        "image": context_imgs[ci],
                        "target": self._load_target(ci),
                        "target_raw": None,
                        "target_raw_shape": None,
                    }
                    for ci in cidxs_present
                ],
                "label_map": self._load_target_raw(qidx),
                "target_classes": None,
                "context_classes": None,
            }
        
        # 4) Make sure target_raw is always populated with *something* sensible.
        #    Priority: real raw GT -> raw query image -> resized model target.
        if out.get("target_raw") is None:
            tr = self._load_target_raw(qidx)
            if tr is None:
                tr = self._load_query_image_raw(qidx)
            if tr is None:
                tr = out.get("target")

            out["target_raw"] = tr
            if out.get("target_raw_shape") is None and torch.is_tensor(tr):
                out["target_raw_shape"] = tuple(tr.shape[-2:])

        # Same backfill for context target_raw so consumers see a uniform schema.
        for c in out.get("contexts", []):
            if c.get("target_raw") is None:
                cr = self._load_target_raw(c["index"])
                if cr is None:
                    cr = self._load_query_image_raw(c["index"])
                if cr is None:
                    cr = c.get("target")

                c["target_raw"] = cr
                if c.get("target_raw_shape") is None and torch.is_tensor(cr):
                    c["target_raw_shape"] = tuple(cr.shape[-2:])

        # 5) Stable schema returned to pipeline_2.py. Tasks that don't produce a
        #    given field (e.g. depth_*) leave it as None so the dict shape stays
        #    consistent across tasks/batches.
        sample: Dict[str, Any] = {
            "task": self.task,
            "split": split,
            "query_index": qidx,
            "query": out["query"],
            "target": out["target"],
            "target_raw": out.get("target_raw"),
            "target_raw_shape": out.get("target_raw_shape"),
            "contexts": out["contexts"],
            "context_indices": [c["index"] for c in out["contexts"]],
            "label_map": out.get("label_map"),
            "target_classes": out.get("target_classes"),
            "context_classes": out.get("context_classes"),
            # Depth only
            "depth_bin_centers": out.get("depth_bin_centers"),
            "depth_turbo_lut": out.get("depth_turbo_lut"),
            "target_raw_resized": out.get("target_raw_resized"),
            "target_depth_center": out.get("target_depth_center"),
            "noise": out.get("noise"),
            "noise_std": out.get("noise_std"),
        }
        if self.task == "keypoint-detection":
            self._attach_keypoint_meta(sample, qidx)
        if self.task == "segmentation":
            sample["seg_target_mode"] = self.segmentation_target_mode  # "rgb" or "grayscale"
            sample["seg_num_classes"] = int(self.num_classes) if self.num_classes is not None else 256
        return sample
