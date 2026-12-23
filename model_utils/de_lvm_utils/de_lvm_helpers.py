"""DeLVM (decoder-only LVM) setup helpers. Registry key ``"delvm"``."""
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from transformers import AutoModel, GenerationConfig


def load_delvm(
    *,
    lvm_path: str | Path,
    vqgan_path: str | Path,
    device: str = "cuda",
):
    """Load the DeLVM autoregressive model and its VQGAN tokenizer.

    ``lvm_path`` is prepended to ``sys.path`` because the 1B variant ships
    its own modeling script next to the weights and must override any older
    copy already on the path. Both modules are returned in eval mode on
    ``device`` (with cuda fallback to cpu).
    """
    device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    lvm_path_abs = str(Path(lvm_path).resolve())
    if lvm_path_abs not in sys.path:
        sys.path.insert(0, lvm_path_abs)

    print(f"[DeLVM] Loading AutoModel from {lvm_path_abs} (trust_remote_code=True)...")
    model = AutoModel.from_pretrained(
        str(lvm_path),
        trust_remote_code=True,
    ).to(device).eval()

    print(f"[DeLVM] Model class: {model.__class__.__name__}")
    print(f"[DeLVM] Model module: {model.__class__.__module__}")

    from model_hf.muse import VQGANModel  # type: ignore

    vq_model = VQGANModel.from_pretrained(str(vqgan_path)).to(device).eval()
    return model, vq_model


DELVM_MAX_CONTEXT_EXAMPLES = 3  # 2048-token sequence / 256 tokens per image = 8 frames (2*K + query + target)


def setup_delvm(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: str | Path,
) -> Tuple[object, Dict[str, Any]]:
    """Build ``DeLVMWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["DELVM"]``. Supported variants:
    ``"300m"`` (downloaded from HF) and ``"1b"`` (user-provided weights).
    The VQGAN tokenizer must always be user-provided under
    ``vqgan_folder`` inside ``model_weight_downloads_dir``.

    ``context_examples`` is the number of in-context (image, target) pairs
    consumed for each query (1..3; bounded by the 2048-token sequence length).
    ``runner_cfg["model_tag"]`` is set to
    ``f"delvm_{variant}"`` so output folders are split per variant.
    ``try_true_batch`` is forced to ``False``: DeLVM consumes the batch
    dimension via the VQ token sequence, so true mini-batching is not
    available beyond what ``model.generate`` already does internally.
    """
    from model_utils.de_lvm_utils.de_lvm_wrapper import DeLVMWrapper
    from model_utils.download_model_weight import (
        download_weights_for_delvm_300m,
        prepare_weights_for_delvm_1b,
        prepare_vqgan_weights_user_provided,
    )

    all_models_cfg_dict = config_data.get("models", {})
    delvm_cfg = all_models_cfg_dict["DELVM"]

    variant = str(delvm_cfg.get("variant", "300m")).lower()
    vqgan_folder = str(delvm_cfg.get("vqgan_folder", "vqgan-f16-8192-laion"))
    image_size = int(delvm_cfg.get("image_size", 256))
    context_examples = int(delvm_cfg.get("context_examples", 1))
    assert 1 <= context_examples <= DELVM_MAX_CONTEXT_EXAMPLES, (
        f"[DeLVM] context_examples={context_examples} is out of range: "
        f"DeLVM supports at most {DELVM_MAX_CONTEXT_EXAMPLES} context examples "
        f"(2048-token context = 8 images = 2*K + query + target)."
    )

    gen_cfg = delvm_cfg.get("generation", {}) or {}
    generation_config = GenerationConfig(
        temperature=float(gen_cfg.get("temperature", 0.1)),
        top_p=float(gen_cfg.get("top_p", 0.75)),
        num_beams=int(gen_cfg.get("num_beams", 1)),
        do_sample=bool(gen_cfg.get("do_sample", True)),
        early_stopping=bool(gen_cfg.get("early_stopping", True)),
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
    )

    runner_cfg = {
        "batch_size": int(delvm_cfg.get("batch_size", 2)),
        "max_batches": delvm_cfg.get("max_batches", 10),
        "num_workers": int(delvm_cfg.get("num_workers", 4)),
        "qualitative_max": int(delvm_cfg.get("qualitative_max", 10)),
        "qualitative_prob": float(delvm_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": delvm_cfg.get("qualitative_seed", 0),
        "max_support": context_examples,
        "image_size": image_size,
        "try_true_batch": False,
        "seed": delvm_cfg.get("seed", 0),
        "model_tag": f"delvm_{variant}",
        "context_examples": context_examples,
        # Resume a partial run by skipping query ids already present in the
        # task's metrics CSV (pipeline_2 also opens the logger in append mode).
        "continue_inference": bool(delvm_cfg.get("continue_inference", False)),
    }

    # Vendored DeLVM ships VQGANModel under InternLM/tools/model_hf/muse;
    # make it importable before load_delvm() is called.
    ROOT = Path.cwd()
    tools_root = (ROOT / "models" / "de_lvm" / "DeLVM" / "InternLM" / "tools").resolve()
    if not tools_root.exists():
        raise FileNotFoundError(f"[DeLVM] InternLM tools folder not found: {tools_root}")
    if str(tools_root) not in sys.path:
        sys.path.insert(0, str(tools_root))

    weights_dir = Path(model_weight_downloads_dir).expanduser().resolve()

    if variant in ("300m", "llama_300m", "llama_300m_hf"):
        lvm_paths = download_weights_for_delvm_300m(weights_dir)
    elif variant == "1b":
        lvm_paths = prepare_weights_for_delvm_1b(weights_dir)
    else:
        raise ValueError(
            f"[DeLVM] Unsupported variant={variant}. Use variant: '300m' or '1b'."
        )

    vq_paths = prepare_vqgan_weights_user_provided(weights_dir, folder_name=vqgan_folder)

    lvm_path = lvm_paths["delvm_path"]
    vqgan_path = vq_paths["vqgan_path"]

    print(f"[DeLVM] Using lvm_path={lvm_path}")
    print(f"[DeLVM] Using vqgan_path={vqgan_path}")

    model, vq_model = load_delvm(lvm_path=lvm_path, vqgan_path=vqgan_path, device="cuda")

    wrapper = DeLVMWrapper(
        model=model,
        vq_model=vq_model,
        generation_config=generation_config,
        device="cuda",
        image_size=image_size,
    )

    print("[DeLVM] Wrapper initialized.")
    return wrapper, runner_cfg
