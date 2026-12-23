"""
Cached cosine-similarity retrieval engine (Module 2 of UnsupPR retrieval).

Usage pattern:

    engine = RetrievalEngine(
        easy_split_csv=Path("dataset_4/easy_split.csv"),
        encoder=encoder,                 # shared CLIPEncoder instance
        task_type="dense",               # routed from the dataset class
        cache_dir=Path("dataset_4/retrieval_cache"),
        image_root=Path("dataset_4"),    # base for relative image_path values
    )

    pairs = engine.retrieve(query_image, k=4)
    # → [(PIL.Image, label), ..., (PIL.Image, label)]   len == k, desc similarity

The easy_split.csv must contain at least two columns:
  image_path  — path to the candidate image (absolute, or relative to image_root)
  label       — arbitrary label string carried through unchanged to the output
                (class name for classification tasks; mask-image path for
                dense tasks — the caller decides how to interpret it)

Cache invalidation
------------------
The on-disk embedding tensor is named:
  <cache_dir>/emb_<encoder_id>_<task_type>_<csv_hash>.pt

Any change to the encoder identity (model_name + pretrained tag) or to the
CSV file content (detected via SHA-256 of the raw file bytes) automatically
produces a new file name, so stale caches are bypassed without manual cleanup.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .encoder import CLIPEncoder, TaskType


class RetrievalEngine:
    """Build-once, retrieve-many cosine-similarity index over an easy-split pool.

    Parameters
    ----------
    easy_split_csv:
        CSV that defines the candidate pool D = {(x_n, y_n)}.
        Required columns: ``image_path``, ``label``.
    encoder:
        A ``CLIPEncoder`` instance (shared across datasets to avoid loading
        the backbone multiple times).
    task_type:
        ``"global"`` or ``"dense"`` — passed straight to ``encoder.encode``.
        Supplied by the calling dataset class, never inferred here.
    cache_dir:
        Directory where the embedding tensor ``.pt`` file is stored.
        Created automatically on first use.
    image_root:
        Optional base directory prepended to *relative* ``image_path`` values
        in the CSV.  Has no effect on absolute paths.
    """

    _IMAGE_COL = "image_path"
    _LABEL_COL = "label"

    def __init__(
        self,
        easy_split_csv: Path,
        encoder: CLIPEncoder,
        task_type: TaskType,
        cache_dir: Path,
        image_root: Path | None = None,
    ) -> None:
        self.easy_split_csv = Path(easy_split_csv)
        self.encoder = encoder
        self.task_type = task_type
        self.cache_dir = Path(cache_dir)
        self.image_root = Path(image_root) if image_root is not None else None

        # Parsed candidate pool: list of (resolved_image_path, label_str).
        self._pool: list[tuple[Path, str]] = self._load_pool()

        # Resolved only once; path encodes all cache-invalidation keys.
        self._cache_path: Path = self._make_cache_path()

        # Embedding matrix [N, D_feat]; loaded/built lazily on first retrieve.
        self._embeddings: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query_image: Image.Image,
        k: int,
    ) -> list[tuple[Image.Image, str]]:
        """Return the *k* most visually similar (image, label) pairs.

        Scores are computed as batched cosine similarity between the
        query embedding z_q and the pre-built candidate matrix Z:

            f_θ(x_n, x_q) = z_n · z_q / (||z_n|| ||z_q||)

        Both z_q and each row of Z are already L2-normalised by
        ``CLIPEncoder.encode``, so the dot product IS the cosine similarity.

        Parameters
        ----------
        query_image:
            The query image (any PIL mode; converted to RGB internally).
        k:
            Number of support examples to return.  Clamped to pool size.

        Returns
        -------
        List of ``(PIL.Image [RGB], label_str)`` tuples ordered by
        *descending* cosine similarity.  Each image is a fresh in-memory
        copy (the file is not held open).
        """
        self._ensure_embeddings()

        z_q = self.encoder.encode(query_image, self.task_type)  # [D_feat], L2-normed

        # Batched dot product = cosine similarity (embeddings are pre-normed).
        scores: torch.Tensor = self._embeddings @ z_q           # [N]

        k_eff = min(k, len(self._pool))
        top_indices: list[int] = scores.topk(k_eff).indices.tolist()

        pairs: list[tuple[Image.Image, str]] = []
        for idx in top_indices:
            img_path, label = self._pool[idx]
            with Image.open(img_path) as im:
                pairs.append((im.convert("RGB").copy(), label))

        return pairs

    # ------------------------------------------------------------------
    # Pool loading
    # ------------------------------------------------------------------

    def _load_pool(self) -> list[tuple[Path, str]]:
        """Parse ``easy_split.csv`` into a list of ``(image_path, label)`` tuples."""
        if not self.easy_split_csv.exists():
            raise FileNotFoundError(
                f"easy-split CSV not found: {self.easy_split_csv}"
            )

        pool: list[tuple[Path, str]] = []
        with open(self.easy_split_csv, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)

            if reader.fieldnames is None:
                raise ValueError(f"easy-split CSV appears to be empty: {self.easy_split_csv}")

            missing = {self._IMAGE_COL, self._LABEL_COL} - set(reader.fieldnames)
            if missing:
                raise ValueError(
                    f"easy-split CSV is missing required columns {sorted(missing)}. "
                    f"Found: {reader.fieldnames}.  "
                    f"Required: '{self._IMAGE_COL}', '{self._LABEL_COL}'."
                )

            for row in reader:
                raw_path = row[self._IMAGE_COL].strip()
                img_path = Path(raw_path)
                if self.image_root is not None and not img_path.is_absolute():
                    img_path = self.image_root / img_path
                label = row[self._LABEL_COL].strip()
                pool.append((img_path, label))

        if not pool:
            raise ValueError(
                f"easy-split CSV contains no data rows: {self.easy_split_csv}"
            )

        return pool

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def _make_cache_path(self) -> Path:
        """Build a cache filename that encodes the encoder identity and CSV content.

        Two keys drive invalidation:
        1. Encoder identity (model name + pretrained tag) → changes when the
           backbone or its weights change.
        2. SHA-256 of the raw CSV bytes → changes when the candidate pool
           is updated (new rows, different paths, relabelled entries).
        """
        csv_hash = hashlib.sha256(self.easy_split_csv.read_bytes()).hexdigest()[:16]
        enc_id = self.encoder.encoder_id.replace("/", "-").replace("\\", "-")
        filename = f"emb_{enc_id}_{self.task_type}_{csv_hash}.pt"
        return self.cache_dir / filename

    def _ensure_embeddings(self) -> None:
        """Populate ``self._embeddings`` from cache or by running the encoder."""
        if self._embeddings is not None:
            return

        if self._cache_path.exists():
            # weights_only=True is safer but was added in PyTorch 1.13;
            # fall back gracefully so older environments still work.
            try:
                self._embeddings = torch.load(
                    self._cache_path, map_location="cpu", weights_only=True
                )
            except TypeError:
                self._embeddings = torch.load(self._cache_path, map_location="cpu")
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings = self._build_embeddings()
        torch.save(self._embeddings, self._cache_path)

    def _build_embeddings(self) -> torch.Tensor:
        """Encode every candidate image and stack into ``[N, D_feat]``."""
        try:
            from tqdm import tqdm
            iterable = tqdm(
                self._pool,
                desc=f"[UnsupPR] Building embedding cache ({self.task_type})",
                unit="img",
            )
        except ImportError:
            iterable = self._pool

        vecs: list[torch.Tensor] = []
        for img_path, _ in iterable:
            if not img_path.exists():
                raise FileNotFoundError(
                    f"Candidate image not found while building embedding cache: {img_path}"
                )
            with Image.open(img_path) as im:
                vec = self.encoder.encode(im, self.task_type)   # [D_feat]
            vecs.append(vec)

        return torch.stack(vecs, dim=0)   # [N, D_feat]
