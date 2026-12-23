"""Painter setup helpers ("Images Speak in Images", BAAI). Registry key ``"painter"``.

Painter is a 2-panel masked image model and is intrinsically 1-shot: only
``contexts[context_idx]`` is used regardless of ``num_support``.
"""
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
from .painter_wrapper import PainterWrapper


ROOT = Path.cwd()


def load_painter(
    ckpt_path: str,
    arch: str = "painter_vit_large_patch16_input896x448_win_dec64_8glb_sl1",
    device: str = "cuda",
):
    """Load a Painter checkpoint into the requested architecture.

    The checkpoint is expected to be a dict containing a ``"model"`` key
    (matches the official BAAI release). Returns the model in eval mode on
    ``device`` (cuda with cpu fallback).
    """
    PAINTER_ROOT = (ROOT / "models" / "painter" / "Painter" / "Painter").resolve()
    if PAINTER_ROOT.exists():
        sys.path.insert(0, str(PAINTER_ROOT))
    sys.path.append(".")

    import models_painter

    model = getattr(models_painter, arch)()
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    msg = model.load_state_dict(checkpoint["model"], strict=False)
    print(msg)

    model.eval()
    device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = model.to(device)
    return model


PAINTER_MAX_CONTEXT_EXAMPLES = 1  # intrinsically 1-shot (2-panel architecture)


def setup_painter(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: str | Path,
) -> Tuple[object, Dict[str, Any]]:
    """Build ``PainterWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["PAINTER"]``. Downloads the checkpoint
    from HuggingFace via ``download_weights_for_painter``. ``res`` is the
    per-tile resolution (default 448; the full 2-panel input is
    ``2*res`` high). Painter is intrinsically 1-shot and asserts
    ``context_examples == 1``.
    """
    from model_utils.painter_utils.painter_wrapper import PainterWrapper
    from model_utils.download_model_weight import download_weights_for_painter

    all_models_cfg_dict = config_data.get("models", {})
    painter_cfg = all_models_cfg_dict["PAINTER"]

    context_examples = int(painter_cfg.get("context_examples", 1))
    assert 1 <= context_examples <= PAINTER_MAX_CONTEXT_EXAMPLES, (
        f"[PAINTER] context_examples={context_examples} is unsupported: "
        f"Painter is intrinsically 1-shot and only supports context_examples=1."
    )

    runner_cfg = {
        "batch_size": int(painter_cfg.get("batch_size", 4)),
        "max_batches": painter_cfg.get("max_batches", 10),
        "num_workers": int(painter_cfg.get("num_workers", 4)),
        "qualitative_max": int(painter_cfg.get("qualitative_max", 20)),
        "qualitative_prob": float(painter_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": painter_cfg.get("qualitative_seed", 0),
        "context_examples": context_examples,
        "max_support": context_examples,
        "res": int(painter_cfg.get("res", 448)),
        "image_size": int(painter_cfg.get("res", 448)),
        # Painter does not support true-batch inference (kept False in both shipped configs).
        "try_true_batch": bool(painter_cfg.get("try_true_batch", False)),
    }

    device = str(painter_cfg.get("device", "cuda"))
    arch = str(
        painter_cfg.get(
            "arch",
            "painter_vit_large_patch16_input896x448_win_dec64_8glb_sl1",
        )
    )

    repo_id = str(painter_cfg.get("repo_id", "BAAI/Painter"))
    filename = str(painter_cfg.get("filename", "painter_vit_large.pth"))
    revision = str(painter_cfg.get("revision", "main"))
    use_hf_cache_path = bool(painter_cfg.get("use_hf_cache_path", False))

    print("[PAINTER] Downloading model weights...")
    model_weight_downloads_dir = Path(model_weight_downloads_dir)
    painter_paths = download_weights_for_painter(
        out_dir=model_weight_downloads_dir,
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        use_hf_cache_path=use_hf_cache_path,
    )
    ckpt_path = painter_paths["painter"]
    print(f"[PAINTER] Using checkpoint: {ckpt_path}")

    model = load_painter(
        ckpt_path=ckpt_path,
        arch=arch,
        device=device,
    )

    wrapper = PainterWrapper(
        model=model,
        device=device,
        res=int(runner_cfg["res"]),
    )

    print("[PAINTER] Wrapper initialized.")
    return wrapper, runner_cfg
