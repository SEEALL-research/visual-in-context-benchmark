"""MAE-VQGAN setup helpers (Bar et al., "Visual Prompting via Image Inpainting").

Registry key ``"maevqgan"``. Adds the vendored ``visual_prompting`` repo to
``sys.path`` so its mae_utils functions are importable.
"""
import sys
from pathlib import Path
from typing import Dict, Any
from model_utils.download_model_weight import download_weights_for_mae_vqgan
ROOT = Path.cwd()


VP_ROOT = (ROOT / "models" / "mae_vqgan" / "visual_prompting").resolve()
assert VP_ROOT.exists(), f"visual_prompting folder not found: {VP_ROOT}"

sys.path.insert(0, str(VP_ROOT))

from evaluate.mae_utils import generate_mask_for_evaluation, generate_image, prepare_model


def load_mae_vqgan(
    ckpt_path: str,
    arch: str = "mae_vit_large_patch16",
    device: str = "cuda"
):
    """Build the MAE architecture and load the MAE-VQGAN checkpoint.

    ``arch`` is fixed to ``mae_vit_large_patch16`` in the pipeline (only
    architecture supported by the vendored visual_prompting code).
    Returns an ``nn.Module`` already on ``device`` and in eval mode.
    """
    model = prepare_model(chkpt_dir=ckpt_path, arch=arch, device=device)
    model.eval()
    model = model.to(device)
    return model


MAEVQGAN_MAX_CONTEXT_EXAMPLES = 1  # 1-shot only (2x2 grid)


def setup_maevqgan(
    config_data: Dict[str, Any],
    model_weight_downloads_dir: str | Path,
):
    """Build ``MaeVqganWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["MAEVQGAN"]``. Downloads MAE / VQGAN /
    VQGAN config files via ``download_weights_for_mae_vqgan`` and loads
    ``mae_vit_large_patch16``.

    ``try_true_batch`` is forced to ``False`` because ``generate_image`` is
    only stable at ``B=1`` in the vendored repo. MAE-VQGAN is 1-shot only
    (2x2 layout) and asserts ``context_examples == 1``.
    """
    from model_utils.mae_vqgan_utils.mae_vqgan_wrapper import MaeVqganWrapper

    all_models_cfg_dict = config_data.get("models", {})
    mae_cfg = all_models_cfg_dict["MAEVQGAN"]

    mae_url = mae_cfg["mae_checkpoint_url"]
    vqgan_url = mae_cfg["vqgan_checkpoint_url"]
    vqgan_yaml_url = mae_cfg["vqgan_yaml_url"]
    mae_image_size = int(mae_cfg.get("image_size", 224))

    context_examples = int(mae_cfg.get("context_examples", 1))
    assert 1 <= context_examples <= MAEVQGAN_MAX_CONTEXT_EXAMPLES, (
        f"[MAEVQGAN] context_examples={context_examples} is unsupported: "
        f"MAE-VQGAN is 1-shot only and requires context_examples=1 (2x2 grid)."
    )

    runner_cfg = {
        "batch_size": int(mae_cfg.get("batch_size", 1)),
        "max_batches": mae_cfg.get("max_batches", 10),
        "num_workers": int(mae_cfg.get("num_workers", 4)),
        "qualitative_max": int(mae_cfg.get("qualitative_max", 2)),
        "qualitative_prob": float(mae_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": mae_cfg.get("qualitative_seed", 0),
        "max_support": context_examples,
        "image_size": mae_image_size,
        "try_true_batch": False,
        "context_examples": context_examples,
    }

    print("[MAEVQGAN] Downloading model weights...")
    model_weight_maevqgan_downloads_dir = Path(model_weight_downloads_dir)
    mae_vqgan_weight_path_dict = download_weights_for_mae_vqgan(
        mae_url,
        vqgan_url,
        vqgan_yaml_url,
        model_weight_maevqgan_downloads_dir,
    )
    print(f"[MAEVQGAN] Weights downloaded to {model_weight_maevqgan_downloads_dir}")
    ckpt = mae_vqgan_weight_path_dict["mae"]
    model = load_mae_vqgan(
        ckpt_path=ckpt,
        arch="mae_vit_large_patch16",
        device="cuda",
    )
    wrapper = MaeVqganWrapper(
        model=model,
        fn_gen_mask=generate_mask_for_evaluation,
        fn_gen_image=generate_image,
        device="cuda",
        image_size=mae_image_size,
    )

    print("[MAEVQGAN] Wrapper initialized.")
    return wrapper, runner_cfg
