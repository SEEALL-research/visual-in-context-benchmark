"""
Online evaluation entry point for VIBE.

This script loads a pipeline-2 YAML config, sets up one model wrapper, and
iterates over the configured datasets, tasks, and splits. For each run it
constructs a VicLDatasetFromCSV, selects the appropriate context CSV, forwards
task-specific online generation settings, and calls the wrapper's
run_vicl_batched method.

Outputs are written to:
    <output_dir>/<model>/<dataset>/<split>/<task>/<task_mode>/ctx_<N>/
"""
import yaml
from pathlib import Path
from typing import Dict, Callable
import re
import time
from dataset_utils.vicl.vicl_dataset import VicLDatasetFromCSV

from evaluation.logger import SimpleLogger
from evaluation.metrics import set_segmentation_palette, seg_cmap_to_palette

# Tasks where context examples are deliberately curated to be class-aligned
# with the query (segmentation/keypoint/object-detection). For these,
# ``non_random_context_set.csv`` is preferred unless the per-task config
# explicitly opts in to random contexts.
_NON_RANDOM_TASKS = {
    "segmentation",
    "keypoint-detection",
    "object-detection",
}

# Text-conditioned baselines -> the ``image_meta_data.csv`` column family they
# read by default (overridable via ``models.<MODEL>.prompt_column_prefix`` or
# CLI ``--prompt_column_prefix``). A model absent here never has ``ds.prompts``
# set unless its config explicitly specifies ``prompt_column_prefix``.
_PROMPT_COLUMN_PREFIX = {
    "analogist": "analogist_prompt",
    "improv": "improv_prompt",
}


def _model_cfg(config_data: dict, model_key: str) -> dict:
    """Case-insensitive lookup of ``config_data['models'][<model_key>]``."""
    for k, v in (config_data.get("models") or {}).items():
        if str(k).lower() == model_key.lower() and isinstance(v, dict):
            return v
    return {}


def _fmt_duration(seconds: float) -> str:
    """Format seconds as ``HhMMmSS.SSs`` / ``MmSS.SSs`` / ``S.SSs`` for log lines."""
    seconds = float(seconds)
    m, s = divmod(seconds, 60.0)
    h, m = divmod(m, 60.0)
    if h >= 1:
        return f"{int(h)}h{int(m):02d}m{s:05.2f}s"
    if m >= 1:
        return f"{int(m)}m{s:05.2f}s"
    return f"{seconds:.2f}s"


def _select_context_csv(
    dataset_root: Path,
    task_name: str,
    use_random_context=None,
    use_arbitrary_context: bool = False,
    arbitrary_context_csv: str | None = None,
) -> Path:
    """
    Pick the context-set CSV for one (dataset, task) pair.

    Order of precedence
    -------------------
    1. ``use_arbitrary_context == True`` -> try arbitrary/easy-split CSVs:
         a. ``arbitrary_context_csv`` (explicit filename if provided in config)
         b. ``easy_split_<task_name>_context_set.csv``   (task-specific)
         c. ``easy_split_context_set.csv``               (generic fallback)
       If none of these exist, emits a warning and falls through to the
       standard random / non-random logic below.
    2. ``use_random_context == True`` (explicit per-task override) ->
       ``random_context_set.csv``.
    3. ``task_name`` in ``_NON_RANDOM_TASKS`` ->
       ``non_random_context_set.csv`` (curated, class-aligned contexts).
    4. Otherwise -> ``random_context_set.csv``.

    If the preferred file for step 2-4 is missing the function falls back to
    the other one with a printed warning, and only raises if neither exists.
    """
    # ---- Arbitrary / easy-split context ----
    if use_arbitrary_context:
        candidates = []
        if arbitrary_context_csv:
            candidates.append(dataset_root / arbitrary_context_csv)
        candidates.append(dataset_root / f"easy_split_{task_name}_context_set.csv")
        candidates.append(dataset_root / "easy_split.csv")

        for p in candidates:
            if p.exists():
                print(f"[INFO] Using arbitrary context CSV: {p.name} for task={task_name}")
                return p

        print(
            f"[WARN] use_arbitrary_context=True but no easy_split CSV found in {dataset_root} "
            f"for task={task_name}. Checked: {[c.name for c in candidates]}. "
            f"Falling back to standard random/non-random selection."
        )

    # ---- Standard random / non-random selection ----
    if use_random_context is True:
        return dataset_root / "random_context_set.csv"

    prefer_non_random = task_name in _NON_RANDOM_TASKS

    preferred = dataset_root / ("non_random_context_set.csv" if prefer_non_random else "random_context_set.csv")
    fallback  = dataset_root / ("random_context_set.csv" if prefer_non_random else "non_random_context_set.csv")

    if preferred.exists():
        return preferred
    if fallback.exists():
        print(f"[WARN] Preferred CSV not found: {preferred.name} -> using {fallback.name} for task={task_name}")
        return fallback

    raise FileNotFoundError(
        f"Neither context CSV found in {dataset_root} for task={task_name}. "
        f"Expected {preferred.name} or {fallback.name}."
    )


def _load_analogist_prompts(
    ds, dataset_root, task_name, use_arbitrary_context, transfer_mode,
    tag="ANALOGIST-PROMPTS",
    column_prefix="analogist_prompt",
) -> None:
    """Attach precomputed text prompts to ``ds.prompts`` (Analogist / IMProv).

    Reads the task-suffixed column written by ``prompt_generation/generate_analogist_prompts.py``
    (or ``prompt_generation/generate_improv_prompts.py`` when ``column_prefix="improv_prompt"``)
    from ``image_meta_data.csv`` and builds a list indexed by ``image_index``
    (== the sample's ``query_index``), which ``AnalogistWrapper`` and
    ``IMProvWrapper`` consume via ``prompts[query_index]``. Column naming mirrors
    the generator exactly: ``analogist_prompt_{easy|random}_ctx1_{task}``; the
    ``easy`` variant is picked whenever the run uses the arbitrary/easy-split
    context CSV, and ``random`` otherwise (random or non-random split).
    style-transfer is disambiguated by corruption
    (``..._style-transfer_<corruption>``) to match CDD's per-mode columns.

    ``column_prefix`` selects the column *family*, since different text-conditioned
    baselines want different text for the same support pair: Analogist uses
    ``analogist_prompt_*`` (caption of the missing B' tile) and IMProv uses
    ``improv_prompt_*`` (grid-level caption). Other text-conditioned baselines
    can register their own family in ``_PROMPT_COLUMN_PREFIX``. Everything else --
    the easy/random choice, the style-transfer suffix, the ``image_index``-positional
    list -- is identical across families.

    No-op (leaves ``ds.prompts`` unset -> wrapper uses its default prompt) when the
    CSV or column is absent, so runs without generated prompts are unaffected.
    """
    import pandas as pd

    kind = "easy" if use_arbitrary_context else "random"
    colkey = task_name
    if task_name == "style-transfer" and transfer_mode and transfer_mode != "default":
        corr = transfer_mode.split("_to_")[0] if "_to_" in transfer_mode else transfer_mode
        colkey = f"style-transfer_{corr}"
    column = f"{column_prefix}_{kind}_ctx1_{colkey}"

    meta_path = Path(dataset_root) / "image_meta_data.csv"
    if not meta_path.exists():
        print(f"[{tag}] {meta_path} missing -> wrapper default prompt")
        return
    df = pd.read_csv(meta_path)
    if column not in df.columns or "image_index" not in df.columns:
        print(f"[{tag}] column '{column}' not in {meta_path.name} -> wrapper default prompt")
        return

    idx = df["image_index"].astype(int)
    prompts = [None] * (int(idx.max()) + 1)  # positional by image_index (may be sparse)
    n = 0
    for ii, val in zip(idx, df[column]):
        if isinstance(val, str) and val.strip():
            prompts[int(ii)] = val.strip()
            n += 1
    ds.prompts = prompts
    print(f"[{tag}] loaded {n} prompts from column '{column}' ({meta_path.name})")


# Important for reproducability, each task mode has an own folder

def _slug(s: str) -> str:
    """Filesystem-safe short tag."""
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:120] if s else "default"

def _task_mode_tag(
    task_name: str,
    *,
    flip_mode: str,
    rot_angle: int,
    denoise_noise_type: str,
    denoise_std: float | None,
    inpaint_fill_value: float,
    proc_mask_kind: str,
    depth_num_bins: int,
    target_mode: str,
    transfer_mode: str
) -> str:
    """
    Build a filesystem-safe slug describing the task variant.

    Each task family encodes the knob that distinguishes runs:
      flip          -> ``mode_<vertical|horizontal>``
      rotation      -> ``angle_<90|180|270>``
      denoising     -> ``<noise_type>_std_<std>``
      inpainting    -> ``mask_kind_<rectangle|...>_fill_value_<black|gray|white>``
      depth         -> ``bins_<N>``
      segmentation  -> ``mode_<rgb|...>``
      style-transfer-> ``transfer_mode_<...>``
      otherwise     -> ``"default"``

    Used to build the per-task output directory so two runs with different
    knobs (e.g. flip vertical vs horizontal) don't overwrite each other.
    """
    if task_name == "flip":
        return _slug(f"mode_{flip_mode}")
    if task_name == "rotation":
        return _slug(f"angle_{rot_angle}")
    if task_name == "denoising":
        return _slug(f"{denoise_noise_type}_std_{denoise_std}")
    if task_name == "inpainting":
        if inpaint_fill_value in [0, 0.0]:
            fill_value = "black"
        elif inpaint_fill_value == 0.5:
            fill_value = "gray"
        elif inpaint_fill_value in [1, 1.0]:
            fill_value = "white"
        return _slug(f"mask_kind_{proc_mask_kind}_fill_value_{fill_value}")
    if task_name == "depth":
        return _slug(f"bins_{depth_num_bins}")
    if task_name == "segmentation":
        return _slug(f"mode_{target_mode}")
    if task_name == "style-transfer":
        return _slug(f"transfer_mode_{transfer_mode}")
    return "default"

# ============================================================
#  Model Setup Functions (imports model specific functions)
# ------------------------------------------------------------
# Each ``_setup_*`` is a thin lazy import so we only pay the cost
# of (potentially heavy) model imports for the model that was chosen
# at the CLI. Each underlying ``setup_*`` returns
# ``(wrapper, runner_cfg)``; wrappers expose ``run_vicl_batched``.
# ============================================================

def _setup_maevqgan(*args, **kwargs):
    from model_utils.mae_vqgan_utils.mae_vqgan_helpers import setup_maevqgan
    return setup_maevqgan(*args, **kwargs)

def _setup_lvm(*args, **kwargs):
    from model_utils.lvm_utils.lvm_helpers import setup_lvm
    return setup_lvm(*args, **kwargs)

def _setup_promptdiffusion(*args, **kwargs):
    from model_utils.prompt_diffusion_utils.prompt_diffusion_helpers import setup_promptdiffusion
    return setup_promptdiffusion(*args, **kwargs)

def _setup_naive(config_data, weights_dir, mode_name="naive_baseline_ctx_target"):
    from model_utils.naive_baseline_utils.naive_baseline_helpers import setup_naive
    return setup_naive(config_data, weights_dir, mode=mode_name)

def _setup_painter(*args, **kwargs):
    from model_utils.painter_utils.painter_helpers import setup_painter
    return setup_painter(*args, **kwargs)

def _setup_delvm(*args, **kwargs):
    from model_utils.de_lvm_utils.de_lvm_helpers import setup_delvm
    return setup_delvm(*args, **kwargs)

def _setup_sdvicl(*args, **kwargs):
    from model_utils.sdvicl_utils.sdvicl_helpers import setup_sdvicl
    return setup_sdvicl(*args, **kwargs)

def _setup_analogist(*args, **kwargs):
    from model_utils.analogist_utils.analogist_helpers import setup_analogist
    return setup_analogist(*args, **kwargs)

def _setup_improv(*args, **kwargs):
    from model_utils.improv_utils.improv_helpers import setup_improv
    return setup_improv(*args, **kwargs)


# ============================================================
#  Model Registry (maps lowercase model_name to setup function)
# ------------------------------------------------------------
# Add a new baseline by:
#   1. Implementing model_utils/<name>_utils/<name>_helpers.py::setup_<name>
#      that returns (wrapper, runner_cfg).
#   2. Registering it here under its lowercase key.
# The "naive" entry forwards the active naive sub-mode
# (naive_baseline_ctx_target or naive_baseline_query) from
# config["models"]["NAIVE"]["mode"], so a single registry slot covers both
# naive baselines.
# ============================================================

MODEL_SETUP_REGISTRY: Dict[str, Callable] = {
    "maevqgan": _setup_maevqgan,
    "lvm": _setup_lvm,
    "promptdiffusion": _setup_promptdiffusion,
    "naive": lambda c, w: _setup_naive(c, w, mode_name=c.get("models", {}).get("NAIVE", {}).get("mode", "naive_baseline_ctx_target")),
    "painter": _setup_painter,
    "delvm": _setup_delvm,
    "sdvicl": _setup_sdvicl,
    "analogist": _setup_analogist,
    "improv": _setup_improv,
}


# ============================================================
#  MAIN PIPELINE
# ============================================================

def run_pipeline_2(
    model_name: str,
    config_yaml_path: str,
    project_root: str,
    model_weight_downloads_dir: str | Path,
    output_dir: str | Path = "./output",
    prompt_column_prefix: str | None = None,
) -> None:
    """
    End-to-end driver: load config, set up model, sweep datasets/tasks/splits.

    Parameters
    ----------
    model_name : str
        Case-insensitive registry key
        (``MAEVQGAN`` / ``LVM`` / ``PromptDiffusion`` / ``NAIVE`` /
         ``Painter`` / ``DELVM`` / ``SDVICL``).
    config_yaml_path : str
        Path to the pipeline-2 YAML. Must contain ``models`` (per-model
        config blocks) and ``datasets`` (with ``root``, ``tasks``, and
        optional ``splits``). ``task_settings`` may carry global per-task
        defaults (depth bins, denoise std, ...).
    project_root : str
        Used to resolve relative ``dataset_cfg["root"]`` paths.
    model_weight_downloads_dir : str | Path
        Where weights are cached / placed (model-specific subfolders).
    output_dir : str | Path
        Root of the prediction tree (see module docstring for layout).

    Behaviour
    ---------
    For every (dataset, task, split) tuple this function:
      1. Loads task-specific knobs from ``task_settings`` (with the special
         alias ``depth -> depth_estimation``).
      2. Picks the right context CSV (random vs non-random).
      3. Builds a ``VicLDatasetFromCSV`` with all task-specific synth knobs.
      4. For segmentation, fetches the dataset's color map and registers it
         globally via ``set_segmentation_palette`` so the metrics module
         can interpret RGB targets.
      5. Computes the output directory (incl. ``task_mode`` slug + ``ctx_<N>``).
      6. Constructs a ``SimpleLogger`` (continued-run mode is only enabled
         for SDVICL when its config opts in).
      7. Calls ``wrapper.run_vicl_batched(...)`` with model-specific kwargs
         routed only for models that actually consume them
         (LVM: temperature/top_p/seed/n_candidates;
          PromptDiffusion / DELVM: seed;
          SDVICL: continue_inference).

    The function does not return anything; everything goes to disk.
    """
    model_key = model_name.lower()
    if model_key not in MODEL_SETUP_REGISTRY:
        raise ValueError(f"Unknown model_name '{model_name}'. "
                         f"Known: {list(MODEL_SETUP_REGISTRY.keys())}")

    config_yaml_path = Path(config_yaml_path)
    project_root = Path(project_root)
    output_dir = Path(output_dir)

    print("Starting the second part of the pipeline...")
    print(f"Model: {model_name}")
    print(f"Config file: {config_yaml_path}")
    print(f"Project root (datasets): {project_root}")

    # ------------- Read config.yaml -------------
    with open(config_yaml_path, "r", newline="") as f:
        config_data = yaml.safe_load(f)

    # ------------- Optional text-prompt column-family override -------------
    # Override which precomputed text family this model reads from
    # image_meta_data.csv (e.g. --prompt_column_prefix improv_prompt) without
    # modifying the YAML on disk.
    if prompt_column_prefix:
        _blk = next((k for k in (config_data.get("models") or {})
                     if str(k).lower() == model_key), model_name.upper())
        config_data.setdefault("models", {}).setdefault(_blk, {})[
            "prompt_column_prefix"] = prompt_column_prefix
        print(f"[INFO] {_blk} prompt_column_prefix overridden from CLI: "
              f"{prompt_column_prefix}")

    # ------------- Setup chosen model (wrapper + runner_cfg) -------------
    # Setup is allowed to override the user-facing model name (e.g. naive
    # -> "naive_baseline_ctx_target", delvm -> "delvm_300m"/"delvm_1b") so
    # outputs from variants land in distinct folders.
    setup_fn = MODEL_SETUP_REGISTRY[model_key]
    wrapper, runner_cfg = setup_fn(config_data, model_weight_downloads_dir)

    # Preserve the original key for branching (model_tag may rename it for output paths).
    base_model_key = model_key
    # Use variant-specific tag if provided by the model setup
    model_key = runner_cfg.get("model_tag", model_key)

    task_settings = config_data.get("task_settings", {})
    global_settings = config_data.get("global_settings", {})
    global_use_arbitrary_context = bool(global_settings.get("use_arbitrary_context", False))

    def get_task_cfg(task_name: str) -> dict:
        """
        Look up task-specific defaults from the YAML's ``task_settings``.

        Handles the one historical naming mismatch:
        ``task_name == "depth"`` reads ``task_settings["depth_estimation"]``.
        All other task names map 1:1 to their own key.
        """
        if task_name == "depth":
            key = "depth_estimation"
        else:
            key = task_name
        return task_settings.get(key, {})

    # ------------- Loop over datasets & tasks -------------
    for dataset_name, dataset_cfg in config_data["datasets"].items():
        print(f"\n=== Dataset: {dataset_name} ===")

        dataset_root = Path(dataset_cfg["root"])
        if not dataset_root.is_absolute():
            dataset_root = Path(project_root) / dataset_root
        dataset_root = dataset_root.resolve()
        dataset_id = int(dataset_root.name.split("_")[-1])  # e.g. dataset_25 -> "25"

        tasks_cfg = dataset_cfg["tasks"]

        for task_name, t_cfg in tasks_cfg.items():
            print(f"-- Task: {task_name} --")

            # ---- Task-specific settings ----
            task_idx = t_cfg.get("task_id", 0)
            task_cfg_global = get_task_cfg(task_name)

            query_dir_idx = t_cfg.get("query_dir_idx", 0)  # None => dataset defaults to 0
            target_dir_idx = t_cfg.get("target_dir_idx", None)  # optional, if you also want it configurable
            # label extension
            label_ext = task_cfg_global.get("label_ext", ".png")
            if task_name == "depth":
                label_ext = ".npy"
            seg_target_mode = str(task_cfg_global.get("target_mode", "rgb")).strip().lower()
            transfer_mode = str(task_cfg_global.get("transfer_mode", "default"))
            depth_num_bins = int(task_cfg_global.get("num_bins", 256))
            depth_min = float(task_cfg_global.get("depth_min", 0.0))
            depth_max = float(task_cfg_global.get("depth_max", 10.0))
            _div = task_cfg_global.get("invalid_value", None)
            depth_invalid_value = None if _div is None else float(_div)
            flip_mode = str(task_cfg_global.get("mode", "vertical"))
            # inpainting-specific
            inpaint_fill_value = float(task_cfg_global.get("inpaint_fill_value", 0.0))
            proc_mask_kind_cfg = task_cfg_global.get("proc_mask_kind", "rectangle")
            if isinstance(proc_mask_kind_cfg, (list, tuple)) and len(proc_mask_kind_cfg) > 0:
                proc_mask_kind = proc_mask_kind_cfg[0]
            else:
                proc_mask_kind = proc_mask_kind_cfg
            same_context_mask = bool(task_cfg_global.get("same_context_mask", True))
                        # ---- denoising-specific ----
            denoise_noise_type = str(task_cfg_global.get("noise_type", "gaussian")).lower()
            denoise_std = task_cfg_global.get("std", None)
            denoise_std = None if denoise_std is None else float(denoise_std)

            denoise_clip = bool(task_cfg_global.get("clip", True))
            denoise_return_noise = bool(task_cfg_global.get("return_noise", False))

            rot_angle = int(task_cfg_global.get("angle", 90))
            if rot_angle not in (90, 180, 270):
                raise ValueError(f"rotation.angle must be 90/180/270, got {rot_angle}")
            # ---- Dataset (ViCL) ----
            # ``context_examples`` is the single context size for this run;
            # historical configs sometimes used a list, but this pipeline
            # expects an int. ``num_support > 1`` is what triggers
            # multi-context prompt layouts inside each wrapper.
            context_examples = runner_cfg["context_examples"]
            num_support = context_examples
            use_multi_context = num_support > 1

            splits = None

            # Splits resolution: per-task override > per-dataset override > [None].
            # ``[None]`` means "do not filter" (one pass over the whole dataset).
            if isinstance(t_cfg.get("splits", None), list):
                splits = t_cfg["splits"]
            elif isinstance(dataset_cfg.get("splits", None), list):
                splits = dataset_cfg["splits"]
            else:
                splits = [None]  # old behavior: no filtering

            # Per-task arbitrary-context settings.
            # Resolution: per-dataset-task (t_cfg) > task_settings > global_settings.
            use_arbitrary_context = bool(
                t_cfg.get("use_arbitrary_context",
                          task_cfg_global.get("use_arbitrary_context", global_use_arbitrary_context))
            )
            arbitrary_context_csv = (
                t_cfg.get("arbitrary_context_csv")
                or task_cfg_global.get("arbitrary_context_csv")
            )

            # Style-transfer: auto-derive corruption-specific CSV from transfer_mode
            # when no explicit arbitrary_context_csv is set.
            # e.g. transfer_mode="haze_to_clear" -> "easy_split_haze.csv"
            if task_name == "style-transfer" and use_arbitrary_context and not arbitrary_context_csv:
                corruption = transfer_mode.split("_to_")[0] if "_to_" in transfer_mode else transfer_mode
                arbitrary_context_csv = f"easy_split_{corruption}.csv"

            for split_name in splits:
                split_tag = split_name if split_name is not None else "ALL"
                csv_path = _select_context_csv(
                    dataset_root,
                    task_name,
                    use_random_context=task_cfg_global.get("use_random_context", None),
                    use_arbitrary_context=use_arbitrary_context,
                    arbitrary_context_csv=arbitrary_context_csv,
                )
                ds = VicLDatasetFromCSV(
                    root=dataset_root,
                    csv_path=csv_path,
                    dataset_id=dataset_id,
                    task=task_name,
                    task_idx=str(task_idx),
                    query_dir_idx=query_dir_idx,
                    target_dir_idx=target_dir_idx,
                    k_context=context_examples,
                    split_filter=split_name,
                    image_size=runner_cfg["image_size"],
                    inpaint_fill_value=inpaint_fill_value,
                    proc_mask_kind=proc_mask_kind,
                    proc_mask_size_range=(0.25, 0.25),
                    same_context_mask=same_context_mask,
                    label_ext=label_ext,
                    class_names_csv=dataset_root / "class_names.csv",
                    color_list_csv="./configs/color_list.csv",
                    depth_num_bins=depth_num_bins,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    depth_invalid_value=depth_invalid_value,
                    flip_mode=flip_mode,
                    denoise_noise_type=denoise_noise_type,
                    denoise_std=denoise_std,
                    denoise_clip=denoise_clip,
                    denoise_return_noise=denoise_return_noise,
                    rotation_angle=rot_angle,
                    segmentation_target_mode=seg_target_mode,
                )

                # ---- Segmentation: global palette for metrics.py ----
                # For RGB-target segmentation, the metrics module needs the
                # per-class color palette to round model outputs back to
                # class ids. Registering it globally avoids threading the
                # palette through every wrapper.
                if task_name == "segmentation":
                    seg_cmap = ds.get_seg_color_map(as_uint8=True)
                    palette_255 = seg_cmap_to_palette(seg_cmap)
                    set_segmentation_palette(palette_255)

                # Analogist / IMProv: load precomputed text prompts (if present)
                # into ds.prompts so the wrapper conditions on them instead of
                # its hardcoded default. ``models.<NAME>.prompt_column_prefix``
                # (or CLI ``--prompt_column_prefix``) overrides the default
                # family (e.g. ``improv_prompt`` from
                # ``prompt_generation/generate_improv_prompts.py``).
                _mcfg = _model_cfg(config_data, base_model_key)
                _pfx = (_mcfg.get("prompt_column_prefix")
                        or _PROMPT_COLUMN_PREFIX.get(base_model_key))
                if _pfx:
                    _load_analogist_prompts(
                        ds, dataset_root, task_name, use_arbitrary_context, transfer_mode,
                        tag=f"{base_model_key.upper()}-PROMPTS",
                        column_prefix=_pfx,
                    )

                print(
                    f"  -> {model_name} with num_support={num_support} "
                    f"(use_multi_context={use_multi_context})"
                )

                task_mode = _task_mode_tag(
                    task_name,
                    flip_mode=flip_mode,
                    rot_angle=rot_angle,
                    denoise_noise_type=denoise_noise_type,
                    denoise_std=denoise_std,
                    inpaint_fill_value=inpaint_fill_value,
                    proc_mask_kind=proc_mask_kind,
                    depth_num_bins=depth_num_bins,
                    target_mode=seg_target_mode,
                    transfer_mode=transfer_mode
                )
                task_out_dir = (
                    output_dir
                    / model_key
                    / dataset_name
                    / split_tag
                    / task_name
                    / task_mode
                    / f"ctx_{num_support}"
                )
                task_out_dir.mkdir(parents=True, exist_ok=True)

                metrics_csv_name = f"{dataset_name}_{split_tag}_{task_name}_{task_mode}_ctx{num_support}_metrics.csv"
                logger = SimpleLogger(
                    out_dir=task_out_dir,
                    name=metrics_csv_name,
                    continued_run=runner_cfg.get("continue_inference", False) if base_model_key in ("sdvicl", "promptdiffusion", "delvm") else False,  # SDVICL, PromptDiffusion and DeLVM support continued runs, and it must be enabled in the config
                )
                run_id = (
                    f"model={model_key} | dataset={dataset_name} | split={split_tag} | "
                    f"task={task_name} | mode={task_mode} | ctx={num_support}"
                )

                t0 = time.perf_counter()
                print(f"[TIME][START] {run_id}")

                # ---- Generic call: every wrapper exposes run_vicl_batched ----
                # Each wrapper defines its own batching (or sequential)
                # strategy; pipeline_2 only forwards generic runner knobs
                # plus a small per-model kwarg dict for generation knobs
                # that don't generalise.
                model_specific_kwargs = {}
                if base_model_key == "lvm":
                    model_specific_kwargs = {
                        "seed": runner_cfg.get("seed", None),
                        "temperature": runner_cfg.get("temperature", 1.0),
                        "top_p": runner_cfg.get("top_p", 1.0),
                        "n_candidates": runner_cfg.get("n_candidates", 1),
                    }
                elif base_model_key in ["promptdiffusion", "delvm"]:
                    model_specific_kwargs = {
                        "seed": runner_cfg.get("seed", None),
                        "continue_inference": runner_cfg.get("continue_inference", False),
                    }
                elif base_model_key == "sdvicl":
                    model_specific_kwargs = {
                        "continue_inference": runner_cfg.get("continue_inference", False),
                    }
                elif base_model_key == "improv":
                    model_specific_kwargs = {
                        "guidance_scale": runner_cfg.get("guidance_scale", 1.0),
                        "num_inference_steps": runner_cfg.get("num_inference_steps", 1),
                        "choice_temperature": runner_cfg.get("choice_temperature", 0.0),
                        "seed": runner_cfg.get("seed", 42),
                        "context_idx": runner_cfg.get("context_idx", 0),
                    }

                wrapper.run_vicl_batched(
                    ds=ds,
                    output_dir=task_out_dir,
                    batch_size=runner_cfg["batch_size"],
                    max_batches=runner_cfg["max_batches"],
                    try_true_batch=runner_cfg.get("try_true_batch", False),
                    num_workers=runner_cfg["num_workers"],
                    num_support=num_support,
                    use_multi_context=use_multi_context,
                    qualitative_seed=runner_cfg["qualitative_seed"],
                    qualitative_max=runner_cfg["qualitative_max"],
                    qualitative_prob=runner_cfg["qualitative_prob"],
                    logger=logger,
                    # prompt="Left - input image, right - Depth map of indoor scene.",
                    **model_specific_kwargs,
                )
                dt = time.perf_counter() - t0
                print(f"[TIME][DONE ] {run_id} | wall={_fmt_duration(dt)}")
                logger.close()
            print("===============================================")
            print(f"DONE with {task_name} in dataset {dataset_name}")
            print("===============================================")

    print("\nAll done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="MAEVQGAN",
                        help="Which model to run: MAEVQGAN, LVM, PromptDiffusion")
    parser.add_argument("--config", type=str,
                        default="./configs/pipeline_2_config.yaml")
    parser.add_argument("--project_root", type=str,
                        default="./")
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prompt_column_prefix", type=str, default=None,
                        help="override models.<MODEL>.prompt_column_prefix, i.e. "
                             "which precomputed text family this run reads from "
                             "image_meta_data.csv (e.g. analogist_prompt | "
                             "improv_prompt).")

    args = parser.parse_args()

    run_pipeline_2(
        model_name=args.model,
        config_yaml_path=args.config,
        project_root=args.project_root,
        model_weight_downloads_dir=args.weights_dir,
        output_dir=args.output_dir,
        prompt_column_prefix=args.prompt_column_prefix,
    )
