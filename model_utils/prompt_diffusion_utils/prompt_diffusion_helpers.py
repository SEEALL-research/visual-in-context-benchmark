"""Prompt-Diffusion setup helpers (Wang et al.). Registry key ``"promptdiffusion"``.

Prompt-Diffusion is a Stable-Diffusion / ControlNet variant that conditions
on a CLIP text prompt, an "example pair" (channel-concat of example_query
and example_target) and a "query" image. It is 1-shot only
(``context_examples == 1``).
"""
from pathlib import Path
import torch
import yaml
import sys
import os
ROOT = Path.cwd()


VP_ROOT = (ROOT / "models" / "prompt_diffusion" / "Prompt-Diffusion").resolve()
assert VP_ROOT.exists(), f"visual_prompting folder not found: {VP_ROOT}"
sys.path.insert(0, str(VP_ROOT))
# create_model must run with cwd at repo root (handled in setup_promptdiffusion).
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler


def load_prompt_diffusion_model(config_path: str, ckpt_path: str, device: str = "cuda"):
    """Build the cldm SD model from ``config_path`` and load ``ckpt_path``.

    Returns ``(model, DDIMSampler(model))`` with the model in eval mode on
    ``device`` (cuda with cpu fallback).
    """
    device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    config_path = str(Path(config_path).resolve())
    ckpt_path = str(Path(ckpt_path).resolve())

    model = create_model(config_path).cpu()
    model.load_state_dict(load_state_dict(ckpt_path, location=device))
    model = model.to(device).eval()

    sampler = DDIMSampler(model)
    return model, sampler


def _find_all_cond_stage_configs(node):
    """Recursively collect every ``cond_stage_config`` dict in a yaml tree."""
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "cond_stage_config" and isinstance(v, dict):
                found.append(v)
            found.extend(_find_all_cond_stage_configs(v))
    elif isinstance(node, list):
        for item in node:
            found.extend(_find_all_cond_stage_configs(item))
    return found


def write_clip_dir_into_yaml_version(yaml_path: str, clip_dir: str, *, update_all: bool = False) -> None:
    """Rewrite ``cond_stage_config.params.version`` to point at a local CLIP path.

    Needed because the upstream cldm yaml refers to a HuggingFace ID that
    may not be reachable offline. Only the first ``cond_stage_config`` block
    is updated by default; pass ``update_all=True`` to rewrite every block.
    """
    yaml_path = Path(yaml_path)
    clip_dir = str(Path(clip_dir).resolve())

    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cond_stage_cfgs = _find_all_cond_stage_configs(cfg)
    if not cond_stage_cfgs:
        raise KeyError("Could not find any 'cond_stage_config' blocks in the YAML.")

    targets = cond_stage_cfgs if update_all else [cond_stage_cfgs[0]]
    for csc in targets:
        params = csc.get("params")
        if not isinstance(params, dict):
            csc["params"] = params = {}
        params["version"] = clip_dir

    # Atomic replace: several jobs sharing this repo checkout rewrite the same
    # yaml at startup, and a truncated in-place write would be read as a
    # partial/empty config by a concurrently starting job.
    tmp_path = yaml_path.with_suffix(yaml_path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    os.replace(tmp_path, yaml_path)

    print(f"[OK] Wrote cond_stage_config.params.version = {clip_dir}")
    if not update_all and len(cond_stage_cfgs) > 1:
        print(f"[NOTE] There were {len(cond_stage_cfgs)} cond_stage_config blocks; only the first was updated.")


PROMPTDIFFUSION_MAX_CONTEXT_EXAMPLES = 1  # intrinsically 1-shot (single example_pair stream)


def setup_promptdiffusion(config_data, model_weight_downloads_dir):
    """Build ``PromptDiffusionWrapper`` and ``runner_cfg`` from the YAML config.

    Reads ``config_data["models"]["PromptDiffusion"]``. Downloads the SD
    checkpoint and CLIP weights, rewrites the cldm yaml to point at the
    local CLIP, and loads the model from the repo root cwd.

    Notes
    -----
    - ``batch_size`` is hard-coded to 1 (the diffusion sampler is VRAM-heavy).
    - ``max_batches`` is reinterpreted as **max samples** by
      ``run_vicl_batched`` (sequential, not batched).
    - Accepts the legacy ``scale`` key in addition to ``cfg_scale``.
    - 1-shot only: asserts ``context_examples == 1``.
    """
    pd_cfg = config_data["models"]["PromptDiffusion"]
    context_examples = int(pd_cfg.get("context_examples", 1))
    assert 1 <= context_examples <= PROMPTDIFFUSION_MAX_CONTEXT_EXAMPLES, (
        f"[PromptDiffusion] context_examples={context_examples} is unsupported: "
        f"PromptDiffusion is 1-shot only and requires context_examples=1."
    )
    print(pd_cfg["repo_root"])
    repo_root = Path(pd_cfg["repo_root"]).expanduser().resolve()

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from model_utils.prompt_diffusion_utils.prompt_diffusion_wrapper import PromptDiffusionWrapper
    from model_utils.download_model_weight import download_weights_for_prompt_diffusion
    from model_utils.prompt_diffusion_utils.prompt_diffusion_helpers import load_prompt_diffusion_model
    config_path = (repo_root / pd_cfg.get("config_relpath", "models/cldm_v15.yaml")).resolve()

    weights_dir = Path(model_weight_downloads_dir) / "promptdiffusion"
    paths = download_weights_for_prompt_diffusion(
        out_dir=str(weights_dir),
        ckpt_filename=pd_cfg.get("ckpt_filename", "network-step=04999.ckpt"),
        repo_id=pd_cfg.get("hf_repo_id", "zhendongw/prompt-diffusion"),
        config_path=str(config_path),
        download_clip=True,
        clip_repo_id=pd_cfg.get("clip_repo_id", "openai/clip-vit-large-patch14"),
        clip_dirname=pd_cfg.get("clip_dirname", "hf-clip-vit-large-patch14"),
    )

    write_clip_dir_into_yaml_version(
        config_path,
        paths["clip_dir"],
    )

    # cldm resolves paths relative to its repo root (e.g. ./hf-clip-vit-large-patch14).
    old_cwd = os.getcwd()
    os.chdir(str(repo_root))
    try:
        model, sampler = load_prompt_diffusion_model(
            config_path=paths["config"],
            ckpt_path=paths["ckpt"],
            device="cuda",
        )
    finally:
        os.chdir(old_cwd)

    wrapper = PromptDiffusionWrapper(
        model=model,
        sampler=sampler,
        device="cuda",
        image_resolution=int(pd_cfg.get("image_resolution", 512)),
        ddim_steps=int(pd_cfg.get("ddim_steps", 100)),
        eta=float(pd_cfg.get("eta", 0.0)),
        strength=float(pd_cfg.get("strength", 1.0)),
        guess_mode=bool(pd_cfg.get("guess_mode", False)),
        cfg_scale=float(pd_cfg.get("cfg_scale", pd_cfg.get("scale", 9.0))),
        save_memory=bool(pd_cfg.get("save_memory", True)),
    )
    mb = pd_cfg.get("max_batches", None)
    runner_cfg = {
        "batch_size": 1,
        "max_batches": (None if mb in (None, "max", "all") else int(mb)),
        "num_workers": int(pd_cfg.get("num_workers", 0)),
        "qualitative_max": int(pd_cfg.get("qualitative_max", 20)),
        "qualitative_prob": float(pd_cfg.get("qualitative_prob", 0.05)),
        "qualitative_seed": int(pd_cfg.get("qualitative_seed", 0)),
        "max_support": 1,
        # IMPORTANT: dataset must resize to model resolution.
        "image_size": int(pd_cfg.get("image_resolution", 512)),
        "try_true_batch": False,
        "seed": pd_cfg.get("seed", None),
        "context_examples": context_examples,
        # If True, SimpleLogger resumes (skips query ids already in the CSV).
        "continue_inference": bool(pd_cfg.get("continue_inference", False)),
    }

    return wrapper, runner_cfg
