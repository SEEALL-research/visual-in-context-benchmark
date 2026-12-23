"""
Task-dependent CLIP feature extractor (Module 1 of UnsupPR retrieval).

All encoder parameters stay strictly frozen — no gradient steps, no projection
or adaptation layers.

Routing:
  "global"  — standard global pooled visual token (CLS after projection).
               Used for classification and other global-prediction tasks.
  "dense"   — intermediate, unpooled patch tokens from the last transformer
               block, before the projection head.  Returned as a flattened
               1-D vector so the cosine formula in retrieval.py applies
               directly without any further spatial pooling.
               Used for segmentation and object-detection tasks where
               preserving spatial/localization information matters.

Dependency:
  pip install open-clip-torch

Tested against open_clip_torch >= 2.20 (ViT-B-32 "openai" weights).
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image

TaskType = Literal["dense", "global"]


def download_clip_weights(
    dest_dir: "str | Path",
    model_name: str = "ViT-B-32-quickgelu",
    pretrained: str = "openai",
    *,
    force: bool = False,
) -> Path:
    """Download CLIP weights once to *dest_dir* and return the local path.

    Uses the URL registered in open_clip's pretrained config, so no
    HuggingFace token is required (OpenAI weights come from Azure CDN).

    Parameters
    ----------
    dest_dir:
        Directory to store the weights file.  Created if it does not exist.
    model_name:
        open_clip model name (must match what you pass to ``CLIPEncoder``).
    pretrained:
        open_clip pretrained tag, e.g. ``"openai"``.
    force:
        Re-download even if the file already exists.

    Returns
    -------
    Path to the local weights file — pass this as ``weights_path`` to
    ``CLIPEncoder`` to load offline.
    """
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError(
            "open-clip-torch is required.  Install with:  pip install open-clip-torch"
        ) from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    cfg = open_clip.get_pretrained_cfg(model_name, pretrained)
    if not cfg:
        raise ValueError(
            f"No pretrained config found for model={model_name!r}, pretrained={pretrained!r}. "
            "Run open_clip.list_pretrained() to see available options."
        )

    url = cfg.get("url", "")
    if not url:
        raise ValueError(
            f"Pretrained config for {model_name!r}/{pretrained!r} has no direct URL. "
            "Only configs with a 'url' field are supported by this downloader."
        )

    filename = url.split("/")[-1]
    local_path = dest_dir / filename

    if local_path.exists() and not force:
        print(f"[CLIPEncoder] Weights already cached: {local_path}")
        return local_path

    print(f"[CLIPEncoder] Downloading {model_name} ({pretrained}) weights ...")
    print(f"  Source : {url}")
    print(f"  Dest   : {local_path}")

    tmp_path = local_path.with_suffix(".tmp")
    try:
        def _progress(block_num: int, block_size: int, total: int) -> None:
            if total > 0:
                pct = min(100.0, block_num * block_size / total * 100)
                print(f"\r  {pct:5.1f}%", end="", flush=True)

        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
        print()  # newline after progress

        # Verify SHA-256 if the URL embeds the hash (OpenAI CDN URLs do).
        url_parts = url.split("/")
        for part in url_parts:
            if len(part) == 64 and all(c in "0123456789abcdef" for c in part):
                actual = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
                if actual != part:
                    raise RuntimeError(
                        f"SHA-256 mismatch after download.\n"
                        f"  Expected : {part}\n"
                        f"  Got      : {actual}\n"
                        "Delete the .tmp file and retry."
                    )
                print(f"  SHA-256 verified.")
                break

        shutil.move(str(tmp_path), str(local_path))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(f"[CLIPEncoder] Weights saved to {local_path}")
    return local_path


class CLIPEncoder:
    """Frozen CLIP ViT encoder with task-driven dense/global routing.

    Parameters
    ----------
    model_name:
        open_clip model name.  The default ``"ViT-B-32-quickgelu"`` matches
        the activation function used when OpenAI trained these weights; using
        plain ``"ViT-B-32"`` with ``pretrained="openai"`` produces a
        QuickGELU mismatch warning and subtly wrong embeddings.  For LAION
        weights (e.g. ``pretrained="laion2b_s34b_b79k"``) use ``"ViT-B-32"``
        instead.
    pretrained:
        open_clip pretrained weights tag, e.g. ``"openai"`` or ``"laion2b_s34b_b79k"``.
    device:
        Target device string.  Defaults to CUDA when available, else CPU.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | None = None,
        weights_path: "str | Path | None" = None,
    ) -> None:
        import logging
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

        try:
            import open_clip
        except ImportError as exc:
            raise ImportError(
                "open-clip-torch is required for UnsupPR retrieval. "
                "Install it with:  pip install open-clip-torch"
            ) from exc

        self._model_name = model_name
        self._pretrained = pretrained
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # If a local weights file is supplied, pass it directly to open_clip
        # so no network access is needed at all.
        pretrained_arg = str(weights_path) if weights_path is not None else pretrained
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained_arg
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.device)

        self.model = model
        self.preprocess = preprocess

        # Storage populated by the forward hook registered below.
        self._hook_output: dict[str, torch.Tensor] = {}
        self._hook_handle = self._register_patch_hook()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def encoder_id(self) -> str:
        """Opaque string used to key the on-disk embedding cache."""
        return f"{self._model_name}__{self._pretrained}"

    @torch.no_grad()
    def encode(
        self,
        image: Image.Image,
        task_type: TaskType,
        modality: str = "rgb",
    ) -> torch.Tensor:
        """Embed *image* and return a 1-D L2-normalised float32 CPU tensor.

        Shape:
          - ``"global"`` → ``[D]``  (projected CLS token)
          - ``"dense"``  → ``[N * D]``  (flattened intermediate patch tokens,
            where N = number of patches, D = hidden dimension)

        Parameters
        ----------
        image:
            Input image (any mode; converted to RGB internally).
        task_type:
            ``"global"`` for classification-style tasks;
            ``"dense"`` for segmentation / detection tasks.
        modality:
            ``"rgb"`` (default) embeds the image as-is.
            ``"grayscale"`` converts to luminance only (L → RGB replicated)
            before encoding — use for colorization to avoid embedding color
            information that is the task label.
        """
        if modality == "grayscale":
            image = image.convert("L").convert("RGB")
        if task_type == "global":
            return self._encode_global(image)
        elif task_type == "dense":
            return self._encode_dense(image)
        else:
            raise ValueError(
                f"Unknown task_type '{task_type}'. Expected 'global' or 'dense'."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Apply CLIP preprocessing; returns ``[1, C, H, W]`` on the target device."""
        return self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)

    def _encode_global(self, image: Image.Image) -> torch.Tensor:
        """Standard projected+pooled CLS token → L2-normalised ``[D]`` vector."""
        x = self._preprocess(image)
        feat = self.model.encode_image(x)      # [1, D]
        feat = F.normalize(feat, dim=-1)
        return feat.squeeze(0).cpu().float()

    def _encode_dense(self, image: Image.Image) -> torch.Tensor:
        """Intermediate patch tokens → L2-normalised flattened ``[N*D]`` vector.

        Extracts the output of the *last* ViT transformer block (before the
        projection head) so that spatial / localisation information is
        preserved.  The CLS token is discarded; only the N patch tokens are
        kept and independently L2-normalised before flattening.
        """
        self._hook_output.clear()
        x = self._preprocess(image)
        self.model.encode_image(x)             # triggers the registered hook

        raw = self._hook_output.get("patch_tokens")
        if raw is None:
            raise RuntimeError(
                "Patch-token hook did not fire.  "
                "The visual encoder may use an unsupported architecture.  "
                "Check _register_patch_hook() for supported attribute paths."
            )

        # raw may be seq-first [L, B, D] (classic open_clip ViT convention)
        # or batch-first [B, L, D] (some newer variants / timm-backed models).
        # With B=1 we distinguish by checking which of dim-0 / dim-1 equals 1.
        if raw.ndim != 3:
            raise RuntimeError(
                f"Expected 3-D hook output [L, B, D] or [B, L, D], got shape {tuple(raw.shape)}"
            )

        if raw.shape[1] == 1 and raw.shape[0] > 1:
            # seq-first: [L, 1, D] → [1, L, D]
            raw = raw.permute(1, 0, 2)

        # raw is now [1, N+1, D]; index 0 along dim-1 is the CLS token.
        patch_feats = raw[0, 1:, :]            # [N, D]

        # Per-patch L2 normalisation preserves the direction of each local
        # feature; the subsequent flatten + global normalise makes the full
        # vector suitable for cosine scoring.
        patch_feats = F.normalize(patch_feats, dim=-1)   # [N, D]
        flat = patch_feats.flatten()                      # [N*D]
        flat = F.normalize(flat, dim=0)
        return flat.cpu().float()

    def _register_patch_hook(self):
        """Attach a forward hook to the last transformer block of the visual encoder.

        Tries several common attribute paths used by different open_clip ViT
        variants.  Raises ``RuntimeError`` if none are found.
        """
        visual = self.model.visual

        # Ordered from most- to least-common in open_clip ViT implementations.
        candidates = [
            lambda v: v.transformer.resblocks,   # classic VisionTransformer
            lambda v: v.blocks,                  # some timm-backed ViTs
            lambda v: v.trunk.blocks,            # TimmModel wrapper
        ]

        resblocks = None
        for getter in candidates:
            try:
                resblocks = getter(visual)
                if resblocks is not None and len(resblocks) > 0:
                    break
            except AttributeError:
                continue

        if resblocks is None:
            raise RuntimeError(
                f"Cannot locate transformer blocks in the visual encoder for "
                f"model '{self._model_name}'.  "
                "Dense feature extraction requires an open_clip ViT with "
                "one of: visual.transformer.resblocks, visual.blocks, "
                "or visual.trunk.blocks."
            )

        def _hook(module, inp, out):
            # Detach immediately; we never need gradients here.
            self._hook_output["patch_tokens"] = out.detach()

        return resblocks[-1].register_forward_hook(_hook)

    def __del__(self) -> None:
        try:
            if self._hook_handle is not None:
                self._hook_handle.remove()
        except Exception:
            pass
