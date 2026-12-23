import yaml
import os, re, urllib.request, pathlib
from pathlib import Path
from typing import Optional, Union, Any, Dict
import shutil
import zipfile
from zipfile import ZipFile
from huggingface_hub import hf_hub_download, snapshot_download

def _dl(url, path):
        urllib.request.urlretrieve(url, path)


def download_weights_for_sdvicl(out_dir: str) -> dict:
    # Deferred import: only load diffusers when sdvicl weights are actually needed.
    from models.sdvicl.sdvicl_reimplementation.utils.model_utils import get_stable_diffusion_model
    p = Path(out_dir).expanduser().resolve() / "SDVICL_weights"
    _ = get_stable_diffusion_model(path_to_weight_folder=p) # trigger download of SDVICL weights if not already there
    return {"sdvicl_weights_dir": str(p)}

def download_weights_for_mae_vqgan(mae_url, vq_url, yaml_url, out_dir: str)-> dict:
    import gdown
    ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
    VP_ROOT = (ROOT / "models" / "mae_vqgan" / "visual_prompting").resolve()
    assert VP_ROOT.exists(), f"visual_prompting folder not found: {VP_ROOT}"
    
    """Download MAE+VQGAN weights & config. Returns dict of local paths."""
    import os, re, urllib.request, pathlib
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    mae_path  = out / "mae_vit_large_patch16.pth"
    vq_path   = VP_ROOT / "last.ckpt"
    yaml_path = VP_ROOT / "model.yaml"
    print(mae_path.exists(), vq_path.exists(), yaml_path.exists())
    # Google Drive (requires gdown)
    if not mae_path.exists():
        print(f"DOWNLOADING MAE weights in {mae_path}")
        try:
            fid = re.search(r"/d/([^/]+)/", mae_url).group(1)
            gdown.download(id=fid, output=str(mae_path), quiet=False)
        except Exception as e:
            raise RuntimeError("gdown required for Google Drive MAE checkpoint") from e
    else:
        print("MAE weight path already exists")
    if not vq_path.exists():
        print(f"DOWNLOADING VQGAN weights in {vq_path}")
        _dl(vq_url, vq_path)
    else:
        print("VQGAN weight path already exists")
    if not yaml_path.exists():
        print(f"DOWNLOADING  MAE VQGAN model YAML configuration file to {yaml_path}")
        _dl(yaml_url, yaml_path)

    return {"mae": str(mae_path), "vqgan": str(vq_path), "vqgan_yaml": str(yaml_path)}


def download_weights_for_prompt_diffusion(
    out_dir: str,
    *,
    ckpt_filename: str = "network-step=04999.ckpt",
    repo_id: str = "zhendongw/prompt-diffusion",
    config_path: str = "./models/cldm_v15.yaml",
    download_clip: bool = True,
    clip_repo_id: str = "openai/clip-vit-large-patch14",
    clip_dirname: str = "hf-clip-vit-large-patch14",
) -> dict:
    print("Downloading weights for Prompt Diffusion...")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt_dir = out / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / ckpt_filename

    # --- checkpoint (skip if exists) ---
    if ckpt_path.exists():
        print(f"Prompt-Diffusion ckpt already exists: {ckpt_path}")
    else:
        print(f"DOWNLOADING Prompt-Diffusion ckpt -> {ckpt_path}")
        # downloads into ckpt_dir and returns local path
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=ckpt_filename,
            local_dir=str(ckpt_dir),
            local_dir_use_symlinks=False,
        )
        ckpt_path = Path(downloaded)

    # --- config (local; ensure exists) ---
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    ret = {"ckpt": str(ckpt_path.resolve()), "config": str(cfg_path)}

    # --- CLIP (skip if folder already has files) ---
    if download_clip:
        clip_dir = (out / clip_dirname).resolve()
        already = clip_dir.exists() and any(clip_dir.iterdir())
        if already:
            print(f"CLIP already exists: {clip_dir}")
        else:
            print(f"DOWNLOADING CLIP -> {clip_dir}")
            snapshot_download(
                repo_id=clip_repo_id,
                local_dir=str(clip_dir),
                local_dir_use_symlinks=False,
            )
        ret["clip_dir"] = str(clip_dir)

    return ret

def download_weights_for_lvm(
    *,
    repo_root: Union[str, Path],
    lvm_repo_id: str,
    lvm_revision: Optional[str] = None,
    vqvae_repo_id: str = "Emma02/vqvae_ckpts",
    vqvae_revision: Optional[str] = None,
    force_download: bool = False,
) -> Dict[str, Any]:
    """
    Download:
      1) LVM weights -> <repo_root>/evaluation/
      2) VQ-VAE ckpts -> <repo_root>/evaluation/vqlm_demo/vqvae_ckpts/

    Returns:
      {
        "lvm_checkpoint_dir": "<repo_root>/evaluation",
        "vqvae_ckpt_dir": "<repo_root>/evaluation/vqlm_demo/vqvae_ckpts",
      }
    """
    repo_root = Path(repo_root).expanduser().resolve()
    if not repo_root.exists():
        raise FileNotFoundError(f"repo_root does not exist: {repo_root}")
    if not repo_root.is_dir():
        raise NotADirectoryError(f"repo_root is not a directory: {repo_root}")

    # -------- LVM --------
    lvm_dir = (repo_root / "evaluation").resolve()
    lvm_dir.mkdir(parents=True, exist_ok=True)

    has_lvm_config = (lvm_dir / "config.json").exists()
    has_lvm_weights = (
        (lvm_dir / "pytorch_model.bin.index.json").exists()
        or (lvm_dir / "model.safetensors").exists()
        or (lvm_dir / "model.safetensors.index.json").exists()
        or any(lvm_dir.glob("model-*.safetensors"))
        or any(lvm_dir.glob("pytorch_model-*.bin"))
    )
    lvm_already_there = has_lvm_config and has_lvm_weights

    if force_download or not lvm_already_there:
        snapshot_download(
            repo_id=lvm_repo_id,
            revision=lvm_revision,
            local_dir=str(lvm_dir),
            local_dir_use_symlinks=False,
        )

    # -------- VQ-VAE ckpts --------
    vqvae_dir = (lvm_dir / "vqlm_demo" / "vqvae_ckpts").resolve()
    vqvae_dir.mkdir(parents=True, exist_ok=True)

    # lightweight “looks downloaded” check: any files present
    vqvae_already_there = vqvae_dir.exists() and any(vqvae_dir.iterdir())

    if force_download or not vqvae_already_there:
        snapshot_download(
            repo_id=vqvae_repo_id,
            revision=vqvae_revision,
            local_dir=str(vqvae_dir),
            local_dir_use_symlinks=False,
        )

    return {
        "lvm_checkpoint_dir": str(lvm_dir),
        "vqvae_ckpt_dir": str(vqvae_dir),
    }

def download_weights_for_painter(
    out_dir: str | Path,
    *,
    repo_id: str = "BAAI/Painter",
    filename: str = "painter_vit_large.pth",
    revision: str = "main",
    allow_patterns: Optional[list[str]] = None,
    use_hf_cache_path: bool = False,   # <- if True, return HF cache file path directly
) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if allow_patterns is None:
        allow_patterns = [filename]

    print(f"[PAINTER] snapshot_download repo_id={repo_id} revision={revision}")
    snap_dir = Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns))

    src = snap_dir / filename
    if not src.exists():
        candidates = list(snap_dir.rglob(Path(filename).name))
        if len(candidates) == 1:
            src = candidates[0]
        else:
            raise FileNotFoundError(
                f"Could not find '{filename}' in snapshot {snap_dir}. "
                f"Candidates: {[str(c) for c in candidates[:10]]}"
            )

    if use_hf_cache_path:
        # no project-local copy; path lives in HF cache
        return {"painter": str(src)}

    # stable project-local copy in out_dir
    dst = out / Path(filename).name
    if not dst.exists():
        print(f"[PAINTER] Copying weights to {dst}")
        shutil.copy2(src, dst)
    else:
        print(f"[PAINTER] Weight path already exists: {dst}")

    return {"painter": str(dst)}

###############################################################################
                ## Weights donwload script for DeLVM    ## 
###############################################################################

def _unzip_to(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def _maybe_inner_dir(base: Path, inner_name: str) -> Path:
    """
    Handle common unzip nesting:
      base/inner_name/...
    If base/inner_name exists, return it, else return base.
    """
    p = base / inner_name
    return p if p.exists() and p.is_dir() else base


def download_weights_for_delvm_300m(
    out_dir: str | Path,
    *,
    url: str = "https://github.com/ggjy/DeLVM/releases/download/hf-ckpt/llama_300m_hf.zip",
    folder_name: str = "llama_300m_hf",
) -> Dict[str, str]:
    """
    Downloads and unzips the HF-converted DeLVM 300M checkpoint.

    Layout created:
      <out_dir>/delvm/llama_300m_hf/(config.json, model files...)

    Returns:
      {"delvm_path": "<.../delvm/llama_300m_hf>"}  # pass to AutoModel.from_pretrained
    """
    out = Path(out_dir).expanduser().resolve()
    delvm_dir = out / "delvm"
    delvm_dir.mkdir(parents=True, exist_ok=True)

    zip_path = delvm_dir / f"{folder_name}.zip"
    extract_dir = delvm_dir / folder_name

    # download zip if missing
    if not zip_path.exists():
        print(f"[DeLVM] DOWNLOADING LVM 300M (DeLVM) -> {zip_path}")
        _dl(url, str(zip_path))
    else:
        print(f"[DeLVM] DeLVM (300M) zip already exists: {zip_path}")

    # unzip if not extracted
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        print(f"[DeLVM] UNZIPPING -> {extract_dir}")
        if extract_dir.exists():
            # wipe partial extraction
            for p in extract_dir.iterdir():
                if p.is_dir():
                    import shutil
                    shutil.rmtree(p)
                else:
                    p.unlink()
        _unzip_to(zip_path, extract_dir)
    else:
        print(f"[DeLVM] DeLVM (300M) already extracted: {extract_dir}")

    # handle double nesting
    lvm_root = _maybe_inner_dir(extract_dir, folder_name)

    # minimal HF sanity check
    cfg = lvm_root / "config.json"
    if not cfg.exists():
        raise FileNotFoundError(f"[DeLVM] Missing config.json in {lvm_root} (bad unzip / wrong folder)")

    return {"delvm_path": str(lvm_root)}


def prepare_weights_for_delvm_1b(
    out_dir: str | Path,
    *,
    folder_name: str = "1b",
) -> Dict[str, str]:
    """
    Checks for the pre-downloaded DeLVM 1B weights.
    Does NOT download anything.

    Layout expected:
    Manually download the following files under the out_dir / weights dir
      <out_dir>/delvm/1b/(config.json, modeling_internlm.py, pytorch_model.bin ...)

    Returns:
      {"delvm_path": "<.../delvm/1b>"}
    """
    out = Path(out_dir).expanduser().resolve()
    delvm_dir = out / "delvm"
    lvm_root = delvm_dir / folder_name

    # minimal sanity check
    cfg = lvm_root / "config.json"
    wts = lvm_root / "pytorch_model.bin"
    if not cfg.exists() or not wts.exists():
        raise FileNotFoundError(
            f"[DeLVM] DeLVM 1B weights not found in {lvm_root}. "
            "Please ensure config.json and pytorch_model.bin are present."
        )

    return {"delvm_path": str(lvm_root)}


def prepare_vqgan_weights_user_provided(
    out_dir: str | Path,
    *,
    folder_name: str = "vqgan-f16-8192-laion",
    zip_name_candidates: tuple[str, ...] = (
        "vqgan-f16-8192-laion.zip",
        "vqgan-f16-8192.zip", "vqgan-f16-8192-laion-20260222T130611Z-1-001.zip"
    ),
) -> Dict[str, str]:
    """
    User downloads VQGAN weights manually (Google Drive), places them under:
      <out_dir>/<folder_name>/

    We accept either:
      - already extracted folder containing config.json + pytorch_model.bin, OR
      - a zip in that folder (with common double nesting) downloaded from https://drive.google.com/drive/folders/1CyucT_QOArUH_Au8dfzRSwseyiCGserF

    Returns:
      {"vqgan_path": "<.../vqgan-f16-8192-laion/...>"}  # pass to VQGANModel.from_pretrained
    """
    out = Path(out_dir).expanduser().resolve()
    base = out / folder_name
    base.mkdir(parents=True, exist_ok=True)

    # if zip exists, unzip it into base
    zip_path = None
    for nm in zip_name_candidates:
        cand = base / nm
        if cand.exists():
            zip_path = cand
            break

    if zip_path is not None:
        print(f"[DeLVM] UNZIPPING VQGAN -> {base} from {zip_path}")
        _unzip_to(zip_path, base)
    else:
        print(f"[DeLVM] No VQGAN zip found in {base}; assuming already extracted.")

    # handle common double nesting: base/folder_name/*
    vq_root = _maybe_inner_dir(base, folder_name)

    # DeLVM muse loader requires these exact names
    cfg = vq_root / "config.json"
    wts = vq_root / "pytorch_model.bin"
    if not cfg.exists() or not wts.exists():
        raise FileNotFoundError(
            "[DeLVM] VQGAN weights not found / wrong layout.\n"
            f"Expected in: {vq_root}\n"
            f"Missing: {('config.json' if not cfg.exists() else '')} "
            f"{('pytorch_model.bin' if not wts.exists() else '')}\n\n"
            f"Put the downloaded zip from https://drive.google.com/drive/folders/1CyucT_QOArUH_Au8dfzRSwseyiCGserF OR extracted folder under:\n  {base}\n"
            f"And ensure the final folder contains config.json + pytorch_model.bin."
        )

    return {"vqgan_path": str(vq_root)}


def download_weights_for_improv(
    out_dir: str | Path,
    *,
    repo_id: str = "xvjiarui/IMProv-v1-0",
    revision: str = "main",
) -> Dict[str, str]:
    """Pre-fetch IMProv pipeline weights into a project-local directory.

    Optional: ``IMProvPipeline.from_pretrained`` will download and cache
    automatically on first use (into ``~/.cache/huggingface/hub/``).
    Call this explicitly to pre-fetch before inference (e.g. in Docker builds
    or on air-gapped clusters where you want weights in a known local path).

    Returns
    -------
    {"improv_dir": "<out_dir>/improv/<repo_slug>"}
        Pass this path as ``hf_dir`` in the YAML config to use the local copy
        instead of the HF Hub id.
    """
    out = Path(out_dir).expanduser().resolve()
    slug = repo_id.replace("/", "--")
    improv_dir = out / "improv" / slug
    improv_dir.mkdir(parents=True, exist_ok=True)

    already = improv_dir.exists() and any(improv_dir.iterdir())
    if already:
        print(f"[IMProv] Weights already present: {improv_dir}")
    else:
        print(f"[IMProv] DOWNLOADING {repo_id} -> {improv_dir}")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(improv_dir),
            local_dir_use_symlinks=False,
        )

    return {"improv_dir": str(improv_dir)}


def download_weights_for_analogist(
    out_dir: str | Path,
    *,
    repo_id: str = "runwayml/stable-diffusion-inpainting",
    revision: str = "main",
) -> Dict[str, str]:
    """Pre-fetch Analogist's base SD-inpainting weights into a project-local directory.

    Optional: ``Analogist.__init__`` loads ``runwayml/stable-diffusion-inpainting``
    via diffusers and caches it automatically (into ``~/.cache/huggingface/hub/``).
    Call this explicitly to pre-fetch before inference (e.g. in Docker builds
    or on air-gapped clusters where you want weights in a known local path).

    Returns
    -------
    {"analogist_dir": "<out_dir>/analogist/<repo_slug>"}
        The local snapshot path; can be passed to diffusers / Analogist if
        you want to force a local-only load.
    """
    out = Path(out_dir).expanduser().resolve()
    slug = repo_id.replace("/", "--")
    analogist_dir = out / "analogist" / slug
    analogist_dir.mkdir(parents=True, exist_ok=True)

    already = analogist_dir.exists() and any(analogist_dir.iterdir())
    if already:
        print(f"[Analogist] Weights already present: {analogist_dir}")
    else:
        print(f"[Analogist] DOWNLOADING {repo_id} -> {analogist_dir}")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(analogist_dir),
            local_dir_use_symlinks=False,
        )

    return {"analogist_dir": str(analogist_dir)}