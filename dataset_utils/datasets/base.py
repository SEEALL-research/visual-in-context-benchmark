from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Retrieval mixin
# ---------------------------------------------------------------------------

class RetrievalMixin:
    """Shared UnsupPR retrieval behaviour injected into every dataset class.

    Subclasses declare their task type and query-image task index:

        class MySegDataset(Dataset):
            retrieval_task_type      = "dense"   # segmentation / detection
            retrieval_query_task_idx = 0         # task-0 = input image (default)

        class MyClsDataset(Dataset):
            retrieval_task_type = "global"  # classification (default)

    The benchmark loop then calls:

        dataset.write_easy_split_csv(base_dir, meta_csv, dataset_name=name)
        dataset.setup_retrieval(easy_split_csv, base_dir, encoder=shared_enc)
        pairs = dataset.retrieve_incontext(query_image, k)
        # → [(PIL.Image, label), ..., (PIL.Image, label)]   len == k

    setup_retrieval() must be called once before retrieve_incontext().
    """

    # Subclasses override this to select dense (segmentation / detection)
    # vs. global (classification) feature extraction.
    retrieval_task_type: Literal["dense", "global"] = "global"

    # Task index whose image directory holds the *input* images to embed.
    # Task 0 is the query/input image for virtually all current datasets.
    # Override in dataset classes where the input lives in a different slot
    # (e.g. a restoration dataset where task 0 is the mask and task 1 is RGB).
    retrieval_query_task_idx: int = 0

    # Per-task override of retrieval_query_task_idx.  Only needed for datasets
    # where different ViCL tasks read from different image folders (e.g. CDD:
    # style-transfer reads folder 1 / haze, colorization reads folder 0 / clear).
    # Keys are ViCL task names; values are the folder task_idx to embed.
    # Falls back to retrieval_query_task_idx for tasks not listed here.
    retrieval_query_task_idx_by_task: "dict[str, int]" = {}

    def write_easy_split_csv(
        self,
        base_dir: "str | Path",
        meta_data_csv_path: "str | Path",
        k: int,
        *,
        task: str = "",
        modality: str = "rgb",
        task_idx_override: "int | None" = None,
        task_render_settings: "dict | None" = None,
        encoder: Any = None,
        cache_dir: "Path | None" = None,
        dataset_name: str = "",
    ) -> "Path | None":
        """Write a per-task ``easy_split_<task>.csv`` — UnsupPR CLIP-similarity context set.

        For every image, encodes it with a frozen CLIP ViT and writes the k
        most similar images from the same split (self excluded), ranked by
        cosine similarity descending.

        Output format mirrors ``non_random_context_set.csv``:
            ``query_image_index``, ``query_split``, ``context_image_indices``

        Parameters
        ----------
        task:
            ViCL task name (e.g. ``"colorization"``).  Used as the file-name
            suffix so each task gets its own CSV (``easy_split_colorization.csv``).
            Pass an empty string to write the legacy ``easy_split.csv``.
        modality:
            ``"rgb"`` (default) or ``"grayscale"``.  Grayscale encodes the
            luminance-only version of each image to avoid embedding color
            information that is the colorization label.
        """
        from ..context_utils import (
            get_unsuppr_contexts_for_all_rows_same_split,
            write_context_set_csv,
            _make_inpainting_render_fn,
            _make_denoising_render_fn,
        )

        base_dir = Path(base_dir)
        meta_data_csv_path = Path(meta_data_csv_path)
        out_name = f"easy_split_{task}.csv" if task else "easy_split.csv"
        prefix = f"[{dataset_name}] " if dataset_name else ""

        if not meta_data_csv_path.exists():
            print(f"{prefix}Skipping {out_name} (image_meta_data.csv not found).")
            return None

        # Priority: explicit YAML override > per-task class attribute > base class attribute
        if task_idx_override is not None:
            task_idx = task_idx_override
        else:
            task_idx = self.retrieval_query_task_idx_by_task.get(task, self.retrieval_query_task_idx)

        # Build a task-specific render function so CLIP embeds the actual model
        # input rather than the clean image.  Seeds mirror VicLDatasetFromCSV
        # exactly so the retrieved neighbours reflect inference-time degradation.
        _rs: dict = task_render_settings or {}
        render_fn = None
        render_tag = ""
        if task == "inpainting":
            s = _rs.get("inpainting", {})
            render_fn = _make_inpainting_render_fn(
                image_size=int(s.get("image_size", 224)),
                base_seed=int(s.get("base_seed", 0)),
                mask_kind=str(s.get("mask_kind", "rectangle")),
                size_range=tuple(s.get("size_range", (0.25, 0.25))),
                fill_value=float(s.get("fill_value", 0.0)),
            )
            render_tag = "inpainting"
        elif task == "denoising":
            s = _rs.get("denoising", {})
            render_fn = _make_denoising_render_fn(
                image_size=int(s.get("image_size", 224)),
                base_seed=int(s.get("base_seed", 0)),
                noise_type=str(s.get("noise_type", "gaussian")),
                std=float(s.get("std", 0.15)),
                clip=bool(s.get("clip", True)),
            )
            render_tag = "denoising"

        results = get_unsuppr_contexts_for_all_rows_same_split(
            csv_path=str(meta_data_csv_path),
            base_dir=base_dir,
            k=k,
            task_idx=task_idx,
            task_type=self.retrieval_task_type,
            modality=modality,
            render_fn=render_fn,
            render_tag=render_tag,
            encoder=encoder,
            cache_dir=cache_dir if cache_dir is not None else base_dir / "retrieval_cache",
            show_progress=True,
            progress_desc=f"{prefix}UnsupPR context set [{task or 'default'}, {modality}]",
        )

        out_path = base_dir / out_name
        write_context_set_csv(results, str(out_path), dataset_name=dataset_name)
        return out_path

    def write_task_easy_split_csvs(
        self,
        vicl_tasks: "list[str]",
        task_clip_modality: "dict[str, str]",
        base_dir: "str | Path",
        meta_data_csv_path: "str | Path",
        k: int,
        *,
        task_query_dir_overrides: "dict[str, int] | None" = None,
        task_render_settings: "dict | None" = None,
        encoder: Any = None,
        cache_dir: "Path | None" = None,
        dataset_name: str = "",
    ) -> "list[Path]":
        """Write one ``easy_split_<task>.csv`` per entry in *vicl_tasks*.

        The embedding modality for each task is looked up from
        *task_clip_modality* (``"rgb"`` fallback when the key is absent).
        The per-task image directory is resolved — in priority order — from
        *task_query_dir_overrides* (set via ``vicl_task_query_dirs`` in
        ``pipeline_config.yaml``), then ``retrieval_query_task_idx_by_task``,
        then the base ``retrieval_query_task_idx``.

        Parameters
        ----------
        vicl_tasks:
            Ordered list of ViCL task names to generate CSVs for
            (e.g. ``["colorization", "denoising", "inpainting"]``).
        task_clip_modality:
            Maps task name → ``"rgb"`` or ``"grayscale"``.  Keys absent from
            this dict default to ``"rgb"``.
        task_query_dir_overrides:
            Maps task name → folder index to embed.  Populated from the
            ``vicl_task_query_dirs`` key in ``pipeline_config.yaml``; takes
            precedence over the class-level ``retrieval_query_task_idx_by_task``.
            ``None`` (default) means no YAML-level override — fall through to the
            class attribute.
        task_render_settings:
            Passed through to ``write_easy_split_csv`` to construct task-specific
            render functions (inpainting mask, denoising noise) that match
            ``VicLDatasetFromCSV`` inference behaviour exactly.
        """
        _overrides: "dict[str, int]" = task_query_dir_overrides or {}
        out_paths: "list[Path]" = []
        for task in vicl_tasks:
            modality = task_clip_modality.get(task, "rgb")
            override = _overrides.get(task)  # None when not set → class attr fallback
            out_path = self.write_easy_split_csv(
                base_dir=base_dir,
                meta_data_csv_path=meta_data_csv_path,
                k=k,
                task=task,
                modality=modality,
                task_idx_override=override,
                task_render_settings=task_render_settings,
                encoder=encoder,
                cache_dir=cache_dir,
                dataset_name=dataset_name,
            )
            if out_path is not None:
                out_paths.append(out_path)
        return out_paths

    def write_corruption_easy_split_csvs(
        self,
        corruption_easy_splits: "dict[str, int]",
        base_dir: "str | Path",
        meta_data_csv_path: "str | Path",
        k: int,
        *,
        encoder: Any = None,
        cache_dir: "Path | None" = None,
        dataset_name: str = "",
    ) -> "list[Path]":
        """Write one ``easy_split_<corruption>.csv`` per entry in *corruption_easy_splits*.

        Intended for restoration datasets (e.g. CDD) where each corruption type
        lives in a dedicated image folder. CLIP encodes images from the specified
        folder so that retrieved neighbours share the same degradation as the query,
        matching the ``query_dir_idx`` used in the per-corruption pipeline_2 configs.

        Output filenames match the ``transfer_mode`` prefix convention so that
        ``pipeline_2.py`` auto-resolves them (e.g. ``transfer_mode="haze_to_clear"``
        -> ``easy_split_haze.csv``).

        Parameters
        ----------
        corruption_easy_splits:
            Maps corruption name -> folder index to embed, e.g.
            ``{"haze": 1, "snow": 11}``.
        base_dir:
            Root directory of the processed dataset (``dataset_N/``).
        meta_data_csv_path:
            Path to ``image_meta_data.csv`` for this dataset.
        k:
            Number of context neighbours per query.
        encoder:
            Shared ``CLIPEncoder`` instance; a new one is built if ``None``.
        cache_dir:
            On-disk embedding cache directory.
            Defaults to ``<base_dir>/retrieval_cache/``.
        dataset_name:
            Short label used in log lines.
        """
        out_paths: "list[Path]" = []
        for corruption, task_idx in corruption_easy_splits.items():
            out_path = self.write_easy_split_csv(
                base_dir=base_dir,
                meta_data_csv_path=meta_data_csv_path,
                k=k,
                task=corruption,
                modality="rgb",
                task_idx_override=task_idx,
                encoder=encoder,
                cache_dir=cache_dir,
                dataset_name=dataset_name,
            )
            if out_path is not None:
                out_paths.append(out_path)
        return out_paths

    def setup_retrieval(
        self,
        easy_split_csv: Path,
        base_dir: Path,
        *,
        encoder=None,
        cache_dir: Path | None = None,
        image_root: Path | None = None,
        # CLIPEncoder constructor kwargs — used only when encoder is None.
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | None = None,
    ) -> None:
        """Initialise the retrieval engine for this dataset.

        Parameters
        ----------
        easy_split_csv:
            Path to the easy-split CSV that defines the candidate pool
            D = {(x_n, y_n)}.  Required columns: ``image_path``, ``label``.
        base_dir:
            Root directory of the processed dataset (``dataset_N/``).
            Used as the default for *cache_dir* and *image_root*.
        encoder:
            A pre-built ``CLIPEncoder`` instance.  Pass a single shared
            encoder to avoid loading the CLIP backbone once per dataset.
            When ``None``, a new encoder is created using *model_name*,
            *pretrained*, and *device*.
        cache_dir:
            Directory for the on-disk embedding cache.
            Defaults to ``<base_dir>/retrieval_cache/``.
        image_root:
            Base directory prepended to relative ``image_path`` values in
            the CSV.  Defaults to ``base_dir``.
        model_name:
            open_clip model name (ignored when *encoder* is provided).
        pretrained:
            open_clip pretrained weights tag (ignored when *encoder* is provided).
        device:
            Target device string (ignored when *encoder* is provided).
        """
        from ..retrieval.encoder import CLIPEncoder
        from ..retrieval.retrieval import RetrievalEngine

        base_dir = Path(base_dir)

        if encoder is None:
            encoder = CLIPEncoder(
                model_name=model_name,
                pretrained=pretrained,
                device=device,
            )

        self._retrieval_engine: "RetrievalEngine" = RetrievalEngine(
            easy_split_csv=Path(easy_split_csv),
            encoder=encoder,
            task_type=self.retrieval_task_type,
            cache_dir=cache_dir if cache_dir is not None else base_dir / "retrieval_cache",
            image_root=image_root if image_root is not None else base_dir,
        )

    def retrieve_incontext(
        self,
        query_image: Any,
        k: int,
    ) -> list[tuple[Any, str]]:
        """Return the *k* most similar (image, label) pairs for *query_image*.

        The ordering is descending cosine similarity:

            f_θ(x_n, x_q) = z_n · z_q / (||z_n|| ||z_q||)

        where z_n and z_q are L2-normalised CLIP embeddings routed
        through the task type declared by ``retrieval_task_type``.

        Parameters
        ----------
        query_image:
            A ``PIL.Image.Image`` query; any mode is accepted (converted
            to RGB internally).
        k:
            Number of in-context support examples to return.

        Returns
        -------
        List of ``(PIL.Image [RGB], label_str)`` pairs of length *k*
        (or pool size if smaller), ordered by descending similarity.
        No grid construction, no tensor batching, no model forward pass
        on the downstream VICL model is performed here.

        Raises
        ------
        RuntimeError
            If ``setup_retrieval()`` has not been called yet.
        """
        if not hasattr(self, "_retrieval_engine") or self._retrieval_engine is None:
            raise RuntimeError(
                f"{type(self).__name__}.setup_retrieval() must be called before "
                "retrieve_incontext()."
            )
        return self._retrieval_engine.retrieve(query_image, k)


# ---------------------------------------------------------------------------
# Abstract base dataset
# ---------------------------------------------------------------------------

class Dataset(RetrievalMixin, ABC):
    """Abstract base class for all benchmark datasets.

    Every concrete dataset class inherits ``retrieve_incontext`` and
    ``setup_retrieval`` from ``RetrievalMixin``.  Subclasses that require
    dense (spatial) CLIP features — e.g. segmentation or detection datasets —
    should override the class attribute::

        retrieval_task_type = "dense"

    The default is ``"global"`` (classification-style pooled embedding).
    """

    def __init__(self, name: str, url: str | None, tasks: list):
        self.name = name
        self.url = url
        self.tasks = tasks

    @abstractmethod
    def download(self, dest_dir: str | Path) -> None:
        ...

    @abstractmethod
    def preprocess(self, base_dir: str | Path, source_path: str | Path) -> None:
        ...

    @abstractmethod
    def write_class_names_csv(self, base_dir: str | Path, source_path: str | Path) -> None:
        ...

    @abstractmethod
    def write_image_meta_data_csv(
        self, base_dir: str | Path, source_path: str | Path, train_val_test_split: str
    ) -> None:
        ...
