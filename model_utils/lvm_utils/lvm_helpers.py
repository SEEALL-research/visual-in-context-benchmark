"""LVM (Large Vision Model) setup helpers. Registry key ``"lvm"``."""
from typing import Dict, Any, Tuple
from pathlib import Path
import torch
from model_utils.download_model_weight import download_weights_for_lvm


LVM_MAX_CONTEXT_FRAMES = 16  # 4096-token sequence / 256 tokens per frame (max 7 context pairs)


def setup_lvm(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: str | Path,
) -> Tuple["LvmWrapper", Dict[str, Any]]:
    """Build ``LvmWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["LVM"]``. The checkpoint is downloaded
    via ``download_weights_for_lvm`` into ``LVM.repo_root``;
    ``model_weight_downloads_dir`` is unused (kept for registry signature
    parity).

    Backend selection:
      - ``multiprocess: True`` -> ``MultiProcessInferenceModel`` sharded
        across the devices listed in ``torch_devices``.
      - else -> ``LocalInferenceModel`` on a single device (cuda with cpu
        fallback).

    Important config keys: ``context_frames`` (LVM frame budget, default
    16; bounds context pairs to ``(context_frames - 2) // 2``),
    ``lvm_side`` (input resolution, default 256), ``temperature``,
    ``top_p``, ``n_candidates``, ``seed`` (generation knobs forwarded to
    ``run_vicl_batched``), ``context_examples`` (single int = number of
    in-context (image, target) pairs).
    """
    all_models_cfg = config_data.get("models", {})
    lvm_cfg = all_models_cfg["LVM"]

    repo_root = lvm_cfg.get("repo_root", None)
    repo_id = lvm_cfg.get("repo_id", "Emma02/LVM_ckpts")
    revision = lvm_cfg.get("revision", None)

    context_frames = int(lvm_cfg.get("context_frames", 16))
    lvm_side = int(lvm_cfg.get("lvm_side", 256))

    device = lvm_cfg.get("device", "cuda")
    device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    dtype = lvm_cfg.get("dtype", "float16" if device.startswith("cuda") else "float32")

    multiprocess = bool(lvm_cfg.get("multiprocess", False))
    torch_devices = lvm_cfg.get("torch_devices", None)

    temperature = float(lvm_cfg.get("temperature", 1.0))
    top_p = float(lvm_cfg.get("top_p", 1.0))
    n_candidates = int(lvm_cfg.get("n_candidates", 1))
    seed = int(lvm_cfg.get("seed", 123))

    context_examples = int(lvm_cfg.get("context_examples", 1))
    assert 4 <= context_frames <= LVM_MAX_CONTEXT_FRAMES, (
        f"[LVM] context_frames={context_frames} is out of range: "
        f"expected 4 <= context_frames <= {LVM_MAX_CONTEXT_FRAMES}."
    )
    max_context_examples = (context_frames - 2) // 2
    assert 1 <= context_examples <= max_context_examples, (
        f"[LVM] context_examples={context_examples} exceeds maximum {max_context_examples} "
        f"for context_frames={context_frames} (formula: (context_frames - 2) // 2; "
        f"2*K context frames + 1 query + 1 target)."
    )

    runner_cfg = {
        "batch_size": int(lvm_cfg.get("batch_size", 1)),
        "max_batches": lvm_cfg.get("max_batches", 10),
        "num_workers": int(lvm_cfg.get("num_workers", 4)),

        "image_size": lvm_side,
        "qualitative_max": int(lvm_cfg.get("qualitative_max", 2)),
        "qualitative_prob": float(lvm_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": lvm_cfg.get("qualitative_seed", 0),

        "context_frames": context_frames,
        "lvm_side": lvm_side,

        "temperature": temperature,
        "top_p": top_p,
        "n_candidates": n_candidates,
        "seed": seed,

        "context_examples": context_examples,
    }

    print("[LVM] Downloading model weights...")
    repo_root = Path(repo_root).expanduser().resolve()

    paths = download_weights_for_lvm(
        lvm_repo_id=repo_id,
        repo_root=repo_root,
        lvm_revision=revision,
        force_download=bool(lvm_cfg.get("force_download", False))
    )
    ckpt_dir = paths["lvm_checkpoint_dir"]
    print(f"[LVM] Weights available at: {ckpt_dir}")

    from .lvm_wrapper import LvmWrapper
    from models.lvm.LVM.evaluation.vqlm_demo.inference import LocalInferenceModel, MultiProcessInferenceModel

    if multiprocess:
        backend = MultiProcessInferenceModel(
            checkpoint=ckpt_dir,
            torch_devices=list(torch_devices) if torch_devices else None,
            dtype=dtype,
            context_frames=context_frames,
            use_lock=False,
        )

    else:
        backend = LocalInferenceModel(
            checkpoint=ckpt_dir,
            dtype=dtype,
            torch_device=device,
            context_frames=context_frames,
            use_lock=False,
        )
        if hasattr(backend, "model"):
            backend.model.eval()

    wrapper = LvmWrapper(
        backend=backend,
        lvm_side=lvm_side,
        context_frames=context_frames,
    )

    print("[LVM] Wrapper initialized.")
    return wrapper, runner_cfg
