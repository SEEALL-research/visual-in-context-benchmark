import argparse
import csv
import yaml
import os
import shutil
from pathlib import Path
from dataset_utils.datasets import load_all_datasets
from dataset_utils.datasets.registry import get_dataset
from dataset_utils.context_utils import (
    get_contexts_for_all_rows_same_split,
    get_random_contexts_for_all_rows_same_split,
    get_detection_contexts_overlap_first_same_split,
    write_non_random_context_set_csv,
    write_random_context_set_csv,
)

DATASET_NAME_MAPPING = {
    "ap_10k": "AP10K",
    "atlantis": "ATLANTIS",
    "deep_crack": "DeepCrack",
    "caltech_birds": "CaltechBirds",
    "cdd": "CDD",
    "dme_duke_seg": "DME Duke (Seg)",
    "dme_duke_edge": "DME Duke (Edge)",
    "dram": "DRAM",
    "ixi_axial": "IXI Axial",
    "ixi_coronal": "IXI Coronal",
    "ixi_sagittal": "IXI Sagittal",
    "llvip": "LLVIP",
    "nyu_depth_v2": "NYU Depth V2",
    "open_thermal_pose": "OpenThermalPose",
    "sea_thru": "SeaThru",
    "rord_mini": "RORD Mini",
    "seathru": "SeaThru",
    "suim": "SUIM",
}


def csv_has_column(csv_path: Path, col: str) -> bool:
    """Return True if the CSV at *csv_path* contains a column named *col*."""
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    return col in header


def create_dataset_from_config(dataset_name: str, config: dict):
    """Instantiate a registered dataset class from a config dict entry.

    Args:
        dataset_name: Registry key for the dataset (e.g. ``"ap_10k"``).
        config: Dict from the YAML ``datasets`` block containing at least
            ``url`` and optionally ``tasks``.

    Returns:
        An initialised dataset instance ready for ``.download()`` and
        ``.preprocess()``.
    """
    DatasetClass = get_dataset(dataset_name)

    init_kwargs = {
        "name": dataset_name,
        "url": config["url"],
        "tasks": config.get("tasks", []),
    }

    pretty_name = DATASET_NAME_MAPPING.get(dataset_name, dataset_name)
    print(f"\n[{pretty_name}] Initializing with the following arguments:")
    print(f"{init_kwargs}\n")

    return DatasetClass(**init_kwargs)


def create_project_structure(project_root: Path, num_tasks: int, dataset_name: str = "") -> Path:
    """Create a new ``dataset_N`` directory under *project_root* with per-task image subdirectories.

    The counter N is chosen as the lowest non-existing index so that
    multiple datasets can be processed in a single run without collisions.

    Args:
        project_root: Root directory of the benchmark project.
        num_tasks: Number of task sub-folders to create (e.g. 2 for RGB + depth).
        dataset_name: Optional display name used in the progress log prefix.

    Returns:
        Path to the newly created ``dataset_N`` directory.
    """
    dataset_counter = 0
    while True:
        base_dir = project_root / f"dataset_{dataset_counter}"
        if not base_dir.exists():
            base_dir.mkdir(parents=True)
            break
        dataset_counter += 1

    # Create one images sub-folder per task (e.g. images_0_0 for RGB, images_0_1 for depth).
    for i in range(num_tasks):
        (base_dir / f"images_{dataset_counter}_{i}").mkdir()

    prefix = f"[{dataset_name}] " if dataset_name else ""
    print(f"{prefix}Successfully created dataset directory: {base_dir}")
    return base_dir


def move_source_data(source: Path, raw_data_dest: Path, dataset_name: str = "") -> Path:
    """Move downloaded source data into the benchmark directory structure.

    If a file or directory already exists at the destination, it is removed
    before the move so the operation is idempotent.

    Args:
        source: Path to the downloaded file or directory.
        raw_data_dest: Target directory (created if it does not exist).
        dataset_name: Optional display name used in the progress log prefix.

    Returns:
        Final path of the moved source (``raw_data_dest / source.name``).
    """
    raw_data_dest.mkdir(parents=True, exist_ok=True)

    final_path = raw_data_dest / source.name

    if final_path.exists():
        if final_path.is_dir():
            shutil.rmtree(final_path)
        else:
            final_path.unlink()

    shutil.move(str(source), str(final_path))

    prefix = f"[{dataset_name}] " if dataset_name else ""
    print(f"{prefix}Successfully moved source data to {final_path}")
    return final_path


def getcfg(cfg: dict, section: str, key: str, default=None):
    """Safely retrieve a nested value from a two-level config dict.

    Returns *default* when either *section* or *key* is absent.
    """
    return cfg.get(section, {}).get(key, default)


DATASET_ID_FILE = "dataset_id.txt"


def write_dataset_manifest(base_dir: Path, raw_dataset_name: str) -> None:
    """Record the registry key this ``dataset_N`` directory was built from.

    Writing the key to ``dataset_id.txt`` lets a later resume run map the
    directory back to its dataset even if ``raw_dataset/`` has been deleted to
    save disk space.
    """
    (base_dir / DATASET_ID_FILE).write_text(raw_dataset_name.strip() + "\n", encoding="utf-8")


def _identify_dataset_dir(dataset_dir: Path, known_names: set) -> str | None:
    """Return the registry key a ``dataset_N`` directory belongs to, or ``None``.

    Two signals are used, in priority order:

    1. ``dataset_id.txt`` — the manifest written at creation time.
    2. ``raw_dataset/<registry_key>`` — the moved download folder, whose name
       equals the dataset instance's ``name`` (its registry key).

    Only keys present in *known_names* (the configured datasets) are accepted so
    that stray folders never masquerade as a dataset.
    """
    manifest = dataset_dir / DATASET_ID_FILE
    if manifest.is_file():
        key = manifest.read_text(encoding="utf-8").strip()
        if key in known_names:
            return key

    raw_dataset = dataset_dir / "raw_dataset"
    if raw_dataset.is_dir():
        for sub in sorted(raw_dataset.iterdir()):
            if sub.is_dir() and sub.name in known_names:
                return sub.name

    return None


def discover_existing_datasets(project_root: Path, known_names: set) -> dict:
    """Map each already-processed dataset's registry key to its ``dataset_N`` path.

    Scans ``project_root`` for ``dataset_N`` directories and identifies each via
    :func:`_identify_dataset_dir`. When two directories claim the same dataset,
    the one with the lowest index wins.

    Args:
        project_root: Root directory that holds the ``dataset_N`` folders.
        known_names: Set of configured registry keys to accept.

    Returns:
        Dict mapping ``registry_key -> Path(dataset_N)``.
    """
    def _index(p: Path) -> int:
        try:
            return int(p.name.split("_")[-1])
        except ValueError:
            return 1 << 30

    mapping: dict = {}
    for child in sorted(project_root.glob("dataset_*"), key=_index):
        if not child.is_dir():
            continue
        key = _identify_dataset_dir(child, known_names)
        if key and key not in mapping:
            mapping[key] = child
    return mapping


def easy_split_jobs(dataset_config: dict, task_clip_modality: dict, task_render_settings: dict) -> list:
    """Build the full list of easy-split CSVs a dataset should have.

    Each job is a ``(out_name, write_kwargs)`` pair, where *write_kwargs* are
    passed straight to ``Dataset.write_easy_split_csv``. The set is derived from
    the same config keys used during a full run, so the resume path and the full
    path can never disagree about which files should exist:

    * ``easy_split.csv`` — always (clean RGB fallback).
    * ``easy_split_<task>.csv`` — one per ``vicl_tasks`` entry.
    * ``easy_split_<corruption>.csv`` — one per ``corruption_easy_splits`` entry.
    """
    jobs: list = [("easy_split.csv", {"task": "", "modality": "rgb"})]

    vicl_task_query_dirs: dict = dataset_config.get("vicl_task_query_dirs", {})
    for task in dataset_config.get("vicl_tasks", []):
        jobs.append((
            f"easy_split_{task}.csv",
            {
                "task": task,
                "modality": task_clip_modality.get(task, "rgb"),
                "task_idx_override": vicl_task_query_dirs.get(task),
                "task_render_settings": task_render_settings,
            },
        ))

    for corruption, task_idx in dataset_config.get("corruption_easy_splits", {}).items():
        jobs.append((
            f"easy_split_{corruption}.csv",
            {"task": corruption, "modality": "rgb", "task_idx_override": task_idx},
        ))

    return jobs


def write_easy_splits(
    dataset_instance,
    base_dir: Path,
    meta_data_csv_path: Path,
    jobs: list,
    k: int,
    dataset_name: str,
    *,
    skip_existing: bool,
) -> tuple:
    """Write easy-split CSVs from *jobs*, optionally skipping ones already present.

    Args:
        dataset_instance: Dataset instance providing the retrieval attributes and
            ``write_easy_split_csv`` (no download/preprocess is needed here).
        base_dir: The ``dataset_N`` directory.
        meta_data_csv_path: Path to that directory's ``image_meta_data.csv``.
        jobs: Output of :func:`easy_split_jobs`.
        k: Number of context neighbours per query.
        dataset_name: Display name for log lines.
        skip_existing: When True, jobs whose CSV already exists are left untouched.

    Returns:
        ``(created, skipped)`` lists of CSV file names.
    """
    created: list = []
    skipped: list = []
    for out_name, write_kwargs in jobs:
        if skip_existing and (base_dir / out_name).exists():
            skipped.append(out_name)
            continue
        dataset_instance.write_easy_split_csv(
            base_dir=base_dir,
            meta_data_csv_path=meta_data_csv_path,
            k=k,
            dataset_name=dataset_name,
            **write_kwargs,
        )
        created.append(out_name)
    return created, skipped


def run_pipeline(config_yaml_path: str, project_root: str, downloads_dir: str | None = None, resume_only: bool = False) -> None:
    """Run the full dataset download, preprocessing, and context-selection pipeline.

    This function loads dataset classes, reads the YAML config, downloads and
    preprocesses datasets, writes metadata, and generates random and
    metadata-aware context-set CSVs.

    Args:
        config_yaml_path: Path to the YAML configuration file.
        project_root: Root directory where benchmark dataset folders are created.
        downloads_dir: Directory for raw downloads. Defaults to
            ``<project_root>/downloads/`` when not specified.
        resume_only: When True, only backfill missing easy-split CSVs for datasets
            already present in *project_root*. Datasets not found on disk are
            skipped with a warning instead of being downloaded/preprocessed, so no
            new ``dataset_N`` directory or download is ever created. Use this to
            add easy splits to a shared/read-mostly processed tree without
            otherwise touching it.

    Side effects:
        Creates the following files inside each ``dataset_N/`` directory:

        * ``image_meta_data.csv`` — per-image metadata including split
          assignment and optional presence columns.
        * ``random_context_set.csv`` — randomly sampled context sets.
        * ``non_random_context_set.csv`` — class- or overlap-aware context sets
          (omitted when ``only_random=True`` or no suitable presence column is
          found).
        * Class-name CSVs (dataset-specific, if supported).

    Raises:
        FileNotFoundError: If *config_yaml_path* does not exist.
    """
    config_yaml_path = Path(config_yaml_path)
    project_root = Path(project_root)

    load_all_datasets()

    if downloads_dir is None:
        downloads_dir = project_root / "downloads"
    downloads_dir = Path(downloads_dir)

    project_root.mkdir(exist_ok=True)
    # In resume-only mode nothing is downloaded, so avoid creating a downloads/
    # directory inside what may be a shared, read-mostly processed tree.
    if not resume_only:
        downloads_dir.mkdir(exist_ok=True)

    print("Starting pipeline...")
    print(f"Using config file: {config_yaml_path}")
    print(f"Using output directory: {project_root}")

    if not config_yaml_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_yaml_path}")

    with open(config_yaml_path, "r", newline="") as f:
        config_data = yaml.safe_load(f)

    datasets_to_process = getcfg(config_data, "download_and_preprocessing", "datasets", {})
    train_val_test_split = getcfg(config_data, "download_and_preprocessing", "train_val_test_split")

    num_examples = int(getcfg(config_data, "context_set_selection", "k", 0))
    only_random = bool(getcfg(config_data, "context_set_selection", "only_random", False))
    seed = int(getcfg(config_data, "context_set_selection", "seed", 42))
    task_clip_modality: dict = getcfg(config_data, "context_set_selection", "task_clip_modality", {})
    task_render_settings: dict = getcfg(config_data, "context_set_selection", "task_render_settings", {})

    # Map already-processed datasets to their dataset_N directories so a re-run
    # resumes (only the missing easy-split CSVs are created) instead of building
    # a duplicate dataset_N from scratch.
    existing_datasets = discover_existing_datasets(project_root, set(datasets_to_process.keys()))
    if existing_datasets:
        print("\nFound existing dataset directories:")
        for key, path in existing_datasets.items():
            print(f"  {path.name} -> {DATASET_NAME_MAPPING.get(key, key)}")

    for raw_dataset_name, dataset_config in datasets_to_process.items():
        dataset_name = DATASET_NAME_MAPPING.get(raw_dataset_name, raw_dataset_name)

        try:
            jobs = easy_split_jobs(dataset_config, task_clip_modality, task_render_settings)

            # --- Resume path: dataset already processed on disk ---
            # Skip download/preprocess entirely; only fill in easy-split CSVs
            # that are missing (or skip the dataset when they all exist).
            if raw_dataset_name in existing_datasets:
                base_dir = existing_datasets[raw_dataset_name]
                meta_data_csv_path = base_dir / "image_meta_data.csv"
                missing = [name for name, _ in jobs if not (base_dir / name).exists()]

                print(f"\n\n[{dataset_name}] Found existing directory {base_dir.name}")
                if not missing:
                    print(f"[{dataset_name}] All {len(jobs)} easy-split CSVs present -> skipping")
                    continue
                if not meta_data_csv_path.exists():
                    print(f"[{dataset_name}] Cannot create easy splits: {meta_data_csv_path.name} missing -> skipping")
                    continue

                print(f"[{dataset_name}] Missing easy-split CSVs {missing} -> creating")
                dataset_instance = create_dataset_from_config(raw_dataset_name, dataset_config)
                created, _ = write_easy_splits(
                    dataset_instance, base_dir, meta_data_csv_path, jobs,
                    k=num_examples, dataset_name=dataset_name, skip_existing=True,
                )
                print(f"[{dataset_name}] Created {created} -> {base_dir}")
                continue

            # Not on disk. In resume-only mode we never download or create a new
            # dataset_N — just note it and move on so the existing tree is left
            # exactly as it was (apart from easy splits added above).
            if resume_only:
                print(f"\n\n[{dataset_name}] Not found on disk and --resume_only set -> skipping (no download)")
                continue

            print(f"\n\n[{dataset_name}] Starting pipeline")

            dataset_instance = create_dataset_from_config(raw_dataset_name, dataset_config)

            download_dest = downloads_dir / dataset_instance.name
            dataset_instance.download(download_dest)

            base_dir = create_project_structure(project_root, len(dataset_instance.tasks), dataset_name=dataset_name)
            write_dataset_manifest(base_dir, raw_dataset_name)
            existing_datasets[raw_dataset_name] = base_dir
            raw_dataset_path = base_dir / "raw_dataset"
            final_source_in_project = move_source_data(download_dest, raw_dataset_path, dataset_name=dataset_name)

            print(f"[{dataset_name}] Starting preprocessing using data from: {final_source_in_project}")
            dataset_instance.preprocess(base_dir, final_source_in_project)

            # Metadata must be written before context selection: the context
            # utilities read `split` and `image_index` from image_meta_data.csv.
            dataset_instance.write_image_meta_data_csv(base_dir, final_source_in_project, train_val_test_split)
            meta_data_csv_path = base_dir / "image_meta_data.csv"

            # --- Easy-split CSVs (UnsupPR CLIP-similarity context sets) ---
            # Built from the same job list the resume path checks against, so the
            # set of files a full run produces and the set a resume run expects
            # can never drift apart. Covers easy_split.csv (clean RGB fallback),
            # per-vicl-task CSVs (modality/render/folder from config), and
            # per-corruption CSVs.
            write_easy_splits(
                dataset_instance, base_dir, meta_data_csv_path, jobs,
                k=num_examples, dataset_name=dataset_name, skip_existing=False,
            )

            # --- Random context set ---
            random_context_path = base_dir / "random_context_set.csv"
            print(f"[{dataset_name}] Building random context sets: k={num_examples}, seed={seed}")
            rand_results = get_random_contexts_for_all_rows_same_split(
                csv_path=str(meta_data_csv_path),
                k=num_examples,
                include_target=False,
                seed=seed,
                show_progress=True,
                progress_desc=f"[{dataset_name}] Selecting random context set",
            )
            write_random_context_set_csv(rand_results, str(random_context_path), dataset_name=dataset_name)

            # --- Non-random context set ---
            if meta_data_csv_path.exists() and not only_random:
                non_random_context_path = base_dir / "non_random_context_set.csv"

                has_overlap_metadata = csv_has_column(meta_data_csv_path, "max_overlap")
                has_keypoint_metadata = csv_has_column(meta_data_csv_path, "present_keypoints")
                has_class_metadata = csv_has_column(meta_data_csv_path, "present_classes")

                # For detection-style tasks, overlap metadata helps select a context example
                # whose rendered target better demonstrates the expected task encoding.
                if has_overlap_metadata:
                    print(f"[{dataset_name}] Building overlap-first contexts: k={num_examples}, seed={seed}")
                    nonrand_results = get_detection_contexts_overlap_first_same_split(
                        csv_path=str(meta_data_csv_path),
                        k=num_examples,
                        include_target=False,
                        seed=seed,
                        show_progress=True,
                        progress_desc=f"[{dataset_name}] Selecting overlap-first contexts",
                        overlap_min=3,
                    )
                    write_non_random_context_set_csv(nonrand_results, str(non_random_context_path), dataset_name=dataset_name)

                # Keypoint metadata is used next because shared visible keypoints help
                # demonstrate the keypoint-rendering task encoding across query/context pairs.
                elif has_keypoint_metadata:
                    print(f"[{dataset_name}] Building keypoint-aware contexts: k={num_examples}, seed={seed}")
                    nonrand_results = get_contexts_for_all_rows_same_split(
                        csv_path=str(meta_data_csv_path),
                        k=num_examples,
                        include_target=False,
                        seed=seed,
                        show_progress=True,
                        progress_desc=f"[{dataset_name}] Selecting keypoint same-split contexts",
                        presence_col="present_keypoints",
                    )
                    write_non_random_context_set_csv(nonrand_results, str(non_random_context_path), dataset_name=dataset_name)

                # Class metadata selects contexts with shared present classes, so the model
                # has seen how those classes should be represented in the target encoding.
                elif has_class_metadata:
                    print(f"[{dataset_name}] Building class-aware contexts: k={num_examples}, seed={seed}")
                    nonrand_results = get_contexts_for_all_rows_same_split(
                        csv_path=str(meta_data_csv_path),
                        k=num_examples,
                        include_target=False,
                        seed=seed,
                        show_progress=True,
                        progress_desc=f"[{dataset_name}] Selecting non-random same-split contexts",
                        presence_col="present_classes",
                    )
                    write_non_random_context_set_csv(nonrand_results, str(non_random_context_path), dataset_name=dataset_name)

                else:
                    print(f"[{dataset_name}] Skipped non-random contexts (missing max_overlap/present_classes)")

            else:
                print(f"[{dataset_name}] Skipped non-random contexts (missing metadata or only_random=True)")

            # Class-name CSVs are optional; not all datasets expose class names,
            # so failures are caught here to avoid aborting the rest of the run.
            try:
                dataset_instance.write_class_names_csv(base_dir, final_source_in_project)
            except Exception as e:
                print(f"[{dataset_name}] write_class_names_csv failed (continuing): {e}")

            print(f"[{dataset_name}] FINISHED PIPELINE -> {base_dir}")

        except Exception as e:
            print(f"[{dataset_name}] Error processing: {e}")

def main() -> None:
    """CLI entry point for the dataset preprocessing pipeline.
 
    Parses command-line arguments and delegates to :func:`run_pipeline`.
    """
    parser = argparse.ArgumentParser(description="Run the dataset preprocessing pipeline")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="The root directory where all processed datasets will be stored.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/pipeline_config.yaml",
        help="Path to the pipeline configuration YAML file.",
    )
    parser.add_argument(
        "--download_dir",
        type=str,
        default=None,
        help="Optional: Specify a custom directory for downloads. Defaults to <output_dir>/downloads.",
    )
    parser.add_argument(
        "--resume_only",
        action="store_true",
        help=(
            "Only backfill missing easy-split CSVs for datasets already present in "
            "--output_dir. Datasets not found on disk are skipped (never downloaded), "
            "and no new dataset_N directory or downloads/ folder is created. Use when "
            "adding easy splits to a shared processed tree you don't want to modify otherwise."
        ),
    )

    args = parser.parse_args()

    print("--- Starting Benchmark Preprocessing ---\n")

    run_pipeline(
        config_yaml_path=Path(args.config),
        project_root=Path(args.output_dir),
        downloads_dir=Path(args.download_dir) if args.download_dir else None,
        resume_only=args.resume_only,
    )
 
    print("\n--- Preprocessing finished ---")
 
 
if __name__ == "__main__":
    main()