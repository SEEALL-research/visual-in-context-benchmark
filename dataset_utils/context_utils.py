import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Any
from tqdm.auto import tqdm

def _join_list_for_csv(v):
    """
    Convert a scalar or sequence value into a CSV-friendly string.

    Lists, tuples, and NumPy arrays are serialized as comma-separated values.
    NumPy integer types are converted to Python integers to avoid verbose dtype
    representations in the output CSV. Missing values are written as an empty
    string.
    """
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = [int(x) if isinstance(x, (np.integer,)) else x for x in v]
        return ", ".join(map(str, vals))
    return str(v)

def _parse_classes(s):
    """
    Parse a comma-separated class-presence string into a list of integer IDs.
    Empty or missing values are interpreted as samples with no present classes.
    """
    if pd.isna(s) or str(s).strip() == "":
        return []
    return [int(x.strip()) for x in str(s).split(",")]

def build_multi_hot(csv_path: str, presence_col: str = "present_classes"):
    """
    Builds a multi-hot encoded matrix of class presences from a dataset CSV.
    
    Args:
        csv_path: Path to the dataset metadata CSV.
        presence_col: The column containing comma-separated lists of present class IDs.
        
    Returns:
        X: An (n_rows, n_classes) integer numpy array representing multi-hot labels, where `X[i, j]`
        is 1 if class `j` is present in row `i`, and 0 otherwise. The actual
        class ID for each column is given by `col_map`.
        df: The parsed DataFrame (with reset index), containing 'image_index' and 'split'.
        col_map: A dictionary mapping class_id to its column index in X.
        
    Raises:
        AssertionError: If required columns ('image_index', 'split' or presence_col) are missing.
    """
    df = pd.read_csv(csv_path)

    assert "image_index" in df.columns and df["image_index"].is_unique and df["image_index"].notna().all()
    assert presence_col in df.columns, f"CSV must have a '{presence_col}' column."
    assert "split" in df.columns, "CSV must have a 'split' column."

    df = df.copy().reset_index(drop=True)
    df["class_list"] = df[presence_col].apply(_parse_classes)

    all_classes = sorted({c for lst in df["class_list"] for c in lst})
    col_map = {c: i for i, c in enumerate(all_classes)}

    X = np.zeros((len(df), len(all_classes)), dtype=int)
    for i, lst in enumerate(df["class_list"]):
        for c in lst:
            X[i, col_map[c]] = 1

    return X, df, col_map



def _select_context_with_pool(
    X: np.ndarray,
    target_idx: int,
    pool_indices: np.ndarray,
    num_context_images: int,
    include_target: bool,
    seed: Optional[int],
) -> List[int]:
    """
    Selects a diverse set of context images from a restricted candidate pool to maximize class coverage.
    
    This function implements a greedy coverage algorithm across three phases:
    1. Phase A: Greedily selects candidates covering unseen classes, penalizing overrepresented ones.
    2. Phase B: Fills remaining slots fairly to balance class representation.
    3. Phase C: Randomly resamples from the already selected context if the pool is exhausted.
    
    Args:
        X: The (n_rows, n_classes) multi-hot label matrix.
        target_idx: The row index of the target/query image.
        pool_indices: An array of allowable row indices to select from.
        num_context_images: The desired number of context images (k).
        include_target: Whether to allow the target image in the context set.
        seed: Random seed for reproducibility.
        
    Returns:
        A list of selected row indices of length `num_context_images`.
    """
    rng = np.random.default_rng(seed)
    n_samples, _ = X.shape
    assert 0 <= target_idx < n_samples

    # Build candidates from the explicit pool and include/exclude target
    if include_target:
        candidates = pool_indices
    else:
        candidates = pool_indices[pool_indices != target_idx]

    if candidates.size == 0:
        return ([-1] * num_context_images)

    U_cols = np.flatnonzero(X[target_idx] == 1)
    U_size = len(U_cols)

    X_bool = X.astype(bool, copy=False)
    XU_bool = X_bool[:, U_cols] if U_size > 0 else X_bool

    # Coverage trackers
    uncovered = np.ones(U_size, dtype=bool) if U_size > 0 else None
    class_counts = np.zeros(U_size, dtype=int) if U_size > 0 else None

    # Candidate pool mgmt (O(1) swap-remove)
    remaining = candidates.copy()
    pos_in_remaining = -np.ones(n_samples, int)
    pos_in_remaining[remaining] = np.arange(len(remaining))
    selected_abs: List[int] = []

    def remove_from_remaining(abs_idx: int):
        pos = pos_in_remaining[abs_idx]
        if pos == -1:
            return
        last_pos = len(remaining) - 1
        last_abs = remaining[last_pos]
        remaining[pos], remaining[last_pos] = remaining[last_pos], remaining[pos]
        pos_in_remaining[last_abs] = pos
        pos_in_remaining[abs_idx] = -1
        remaining.resize(last_pos, refcheck=False)

    # Phase A: greedy new coverage
    if U_size > 0:
        while len(selected_abs) < num_context_images and len(remaining) > 0:
            R = XU_bool[remaining]
            gains = (R & uncovered).sum(axis=1)
            if gains.max(initial=0) == 0:
                break

            weights = 1.0 / (1.0 + class_counts)
            fair = R @ weights
            tiebreak = rng.random(len(remaining))
            order = np.lexsort((tiebreak, -fair, -gains))
            best_abs = remaining[order[0]]
            selected_abs.append(best_abs)

            row_u = XU_bool[best_abs]
            if uncovered is not None and uncovered.any() and row_u.any():
                newly = row_u & uncovered
                uncovered[newly] = False
            if class_counts is not None:
                class_counts[row_u] += 1

            remove_from_remaining(best_abs)
            if uncovered is not None and not uncovered.any():
                break
    else:
        # No universe: pick rows with most ones
        while len(selected_abs) < num_context_images and len(remaining) > 0:
            R = X_bool[remaining]
            cov = R.sum(axis=1)
            tiebreak = rng.random(len(remaining))
            order = np.lexsort((tiebreak, -cov))
            best_abs = remaining[order[0]]
            selected_abs.append(best_abs)
            remove_from_remaining(best_abs)

    # Phase B: fair padding
    while len(selected_abs) < num_context_images and len(remaining) > 0:
        R = XU_bool[remaining] if U_size > 0 else X_bool[remaining]
        tiebreak = rng.random(len(remaining))
        if U_size > 0:
            weights = 1.0 / (1.0 + class_counts)
            fair = R @ weights
            cov = R.sum(axis=1)
            order = np.lexsort((tiebreak, -cov, -fair))
        else:
            cov = R.sum(axis=1)
            order = np.lexsort((tiebreak, -cov))
        best_abs = remaining[order[0]]
        selected_abs.append(best_abs)
        if U_size > 0:
            class_counts[R[order[0]].astype(bool)] += 1
        remove_from_remaining(best_abs)

    # Phase C: repeat from selected if still short
    while len(selected_abs) < num_context_images:
        if len(selected_abs) == 0:
            selected_abs.append(int(rng.integers(0, len(X))))
            continue
        cand = np.array(selected_abs, dtype=int)
        R = XU_bool[cand] if U_size > 0 else X_bool[cand]
        tiebreak = rng.random(len(cand))
        if U_size > 0:
            weights = 1.0 / (1.0 + class_counts)
            fair = R @ weights
            cov = R.sum(axis=1)
            order = np.lexsort((tiebreak, -cov, -fair))
        else:
            cov = R.sum(axis=1)
            order = np.lexsort((tiebreak, -cov))
        best_abs = cand[order[0]]
        selected_abs.append(best_abs)
        if U_size > 0:
            class_counts[R[order[0]].astype(bool)] += 1

    return selected_abs[:num_context_images]


def get_contexts_for_all_rows_same_split(
    csv_path: str,
    k: int,
    include_target: bool = False,
    seed: Optional[int] = None,
    show_progress: bool = True,
    progress_desc: str = "Building context sets (same split)",
    include_context_splits: bool = False,
    presence_col: str = "present_classes"
) -> List[Dict[str, Any]]:
    """
    Generates class-aware context sets for all rows, restricting selection to the same split.
    
    Args:
        csv_path: Path to the dataset metadata CSV.
        k: The number of context images to select per query.
        include_target: Whether to include the query image itself in its context set.
        seed: Random seed for reproducibility.
        show_progress: Whether to display a tqdm progress bar.
        progress_desc: Description for the progress bar.
        include_context_splits: Whether to include the split labels of the context images in the output.
        presence_col: The column containing comma-separated lists of present class IDs.
        
    Returns:
        A list of dictionaries, where each dictionary contains query and context indices assigned to that query.
    """
    X, df, _ = build_multi_hot(csv_path, presence_col=presence_col)
    n = len(df)

    # Precompute pools per split
    split_to_indices: Dict[str, np.ndarray] = {
        s: np.asarray(idx, dtype=int)
        for s, idx in df.groupby("split").indices.items()
    }

    results: List[Dict[str, Any]] = []
    iterator = range(n)
    if show_progress:
        iterator = tqdm(iterator, total=n, desc=progress_desc, leave=True)

    for row_idx in iterator:
        s = str(df.loc[row_idx, "split"])
        pool = split_to_indices[s]

        selected_rows = _select_context_with_pool(
            X=X,
            target_idx=row_idx,
            pool_indices=pool,
            num_context_images=k,
            include_target=include_target,
            seed=seed,
        )

        selected_image_indices = df["image_index"].iloc[selected_rows].astype(int).tolist()
        out = {
            "query_row_idx": row_idx,
            "query_image_index": int(df.loc[row_idx, "image_index"]),
            "query_split": s,
            "context_row_indices": selected_rows,
            "context_image_indices": selected_image_indices,
        }
        if include_context_splits:
            out["context_splits"] = df["split"].iloc[selected_rows].astype(str).tolist()

        results.append(out)

    return results

def get_random_contexts_for_all_rows_same_split(
    csv_path: str,
    k: int,
    include_target: bool = False,
    seed: Optional[int] = None,
    show_progress: bool = True,
    progress_desc: str = "Building RANDOM context sets (same split)",
    include_context_splits: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generates random context sets for all rows, restricting selection to the same split.
    
    Args:
        csv_path: Path to the dataset metadata CSV.
        k: The number of context images to select per query.
        include_target: Whether to include the query image itself in its context set.
        seed: Random seed for reproducibility.
        show_progress: Whether to display a tqdm progress bar.
        progress_desc: Description for the progress bar.
        include_context_splits: Whether to include the split labels of the context images in the output.
        
    Returns:
        A list of dictionaries, where each dictionary contains query and context indices assigned to that query.
    """
    df = pd.read_csv(csv_path)

    assert "image_index" in df.columns and df["image_index"].is_unique and df["image_index"].notna().all(), \
        "image_index must exist, be unique, and non-null."
    assert "split" in df.columns, "CSV must have a 'split' column."

    df = df.copy().reset_index(drop=True)
    n = len(df)
    rng = np.random.default_rng(seed)

    split_to_indices: Dict[str, np.ndarray] = {
        s: np.asarray(idx, dtype=int)
        for s, idx in df.groupby("split").indices.items()
    }

    results: List[Dict[str, Any]] = []
    iterator = range(n)
    if show_progress:
        iterator = tqdm(iterator, total=n, desc=progress_desc, leave=True)

    for row_idx in iterator:
        s = str(df.loc[row_idx, "split"])
        pool = split_to_indices[s]

        if include_target:
            cand = pool
        else:
            cand = pool[pool != row_idx]

        if cand.size == 0:
            selected_rows = []
        elif k >= cand.size:
            cand = cand.copy()
            rng.shuffle(cand)
            selected_rows = cand.tolist()
        else:
            selected_rows = rng.choice(cand, size=k, replace=False).tolist()

        selected_image_indices = df["image_index"].iloc[selected_rows].astype(int).tolist()

        out = {
            "query_row_idx": row_idx,
            "query_image_index": int(df.loc[row_idx, "image_index"]),
            "query_split": s,
            "context_row_indices": selected_rows,
            "context_image_indices": selected_image_indices,
        }
        if include_context_splits:
            out["context_splits"] = df["split"].iloc[selected_rows].astype(str).tolist()

        results.append(out)

    return results

def get_detection_contexts_overlap_first_same_split(
    csv_path: str,
    k: int,
    include_target: bool = False,
    seed: Optional[int] = None,
    show_progress: bool = True,
    progress_desc: str = "Building detection-specific contexts (overlap-first, same split)",
    overlap_min: int = 2,
) -> List[Dict[str, Any]]:
    """
    Generates context sets for detection tasks, ensuring the first context image contains overlapping boxes.
    
    Args:
        csv_path: Path to the dataset metadata CSV.
        k: The number of context images to select per query.
        include_target: Whether to include the query image itself in its context set.
        seed: Random seed for reproducibility.
        show_progress: Whether to display a tqdm progress bar.
        progress_desc: Description for the progress bar.
        overlap_min: The minimum 'max_overlap' required for the first context image.
        
    Returns:
        A list of dictionaries, where each dictionary contains query and context indices assigned to that query.
    """
    df = pd.read_csv(csv_path)

    assert "image_index" in df.columns and df["image_index"].is_unique and df["image_index"].notna().all()
    assert "split" in df.columns
    assert "max_overlap" in df.columns, "Need max_overlap in image_meta_data.csv for overlap-first selection."

    df = df.copy().reset_index(drop=True)
    n = len(df)
    rng = np.random.default_rng(seed)

    split_to_indices: Dict[str, np.ndarray] = {
        s: np.asarray(idx, dtype=int)
        for s, idx in df.groupby("split").indices.items()
    }

    results: List[Dict[str, Any]] = []
    iterator = range(n)
    if show_progress:
        iterator = tqdm(iterator, total=n, desc=progress_desc, leave=True)

    for row_idx in iterator:
        rng_row = np.random.default_rng(None if seed is None else (int(seed) + int(row_idx)))
        s = str(df.loc[row_idx, "split"])
        pool = split_to_indices[s]

        if include_target:
            cand = pool
        else:
            cand = pool[pool != row_idx]

        selected_rows: List[int] = []

        overlap_pool = pool[df.loc[pool, "max_overlap"].fillna(0).astype(int).values >= int(overlap_min)]
        if not include_target:
            overlap_pool = overlap_pool[overlap_pool != row_idx]

        if k > 0 and overlap_pool.size > 0:
            first = int(rng_row.choice(overlap_pool, size=1, replace=False)[0])
            selected_rows.append(first)

        remaining = k - len(selected_rows)
        if remaining > 0:
            if cand.size == 0:
                selected_rows.extend([-1] * remaining)
            else:
                cand2 = cand[~np.isin(cand, np.array(selected_rows, dtype=int))]
                if cand2.size == 0:
                    chosen = rng_row.choice(cand, size=remaining, replace=True).tolist()
                else:
                    replace = remaining > cand2.size
                    chosen = rng_row.choice(cand2, size=remaining, replace=replace).tolist()
                selected_rows.extend([int(x) for x in chosen])

        selected_image_indices = [
            (-1 if r == -1 else int(df.loc[r, "image_index"]))
            for r in selected_rows
        ]

        results.append({
            "query_row_idx": row_idx,
            "query_image_index": int(df.loc[row_idx, "image_index"]),
            "query_split": s,
            "context_row_indices": selected_rows,
            "context_image_indices": selected_image_indices,
        })

    return results

def write_context_set_csv(
    context_results: List[Dict[str, Any]],
    output_csv_path: str,
    include_context_splits: bool = False,
    dataset_name: Optional[str] = None,
) -> None:
    """
    Writes generated context sets to a CSV file.
    
    Args:
        context_results: A list of dictionaries containing query and context mapping.
        output_csv_path: The file path to write the CSV to.
        include_context_splits: Whether to serialize and write context split labels.
        dataset_name: Optional prefix for logging output.
    """
    df = pd.DataFrame(context_results)
    df["context_image_indices"] = df["context_image_indices"].apply(_join_list_for_csv)
    if include_context_splits and "context_splits" in df.columns:
        df["context_splits"] = df["context_splits"].apply(_join_list_for_csv)

    cols = ["query_image_index", "query_split", "context_image_indices"]
    if include_context_splits and "context_splits" in df.columns:
        cols.append("context_splits")

    out = df[cols].copy()
    out.to_csv(output_csv_path, index=False)
    prefix = f"[{dataset_name}] " if dataset_name else ""
    print(f"{prefix}Wrote context set to {output_csv_path}")


def write_non_random_context_set_csv(context_results: List[Dict[str, Any]], out_path: str, dataset_name: Optional[str] = None) -> None:
    """Convenience wrapper to write non-random context sets."""
    write_context_set_csv(context_results, out_path, include_context_splits=False, dataset_name=dataset_name)

def write_random_context_set_csv(random_context_results: List[Dict[str, Any]], out_path: str, dataset_name: Optional[str] = None) -> None:
    """Convenience wrapper to write random context sets."""
    write_context_set_csv(random_context_results, out_path, include_context_splits=False, dataset_name=dataset_name)


def _make_inpainting_render_fn(
    image_size: int = 224,
    base_seed: int = 0,
    mask_kind: str = "rectangle",
    size_range: tuple = (0.25, 0.5),
    fill_value: float = 0.0,
):
    """Return a ``(image_index, PIL) -> PIL`` function that applies the same
    deterministic mask as ``VicLDatasetFromCSV._gen_procedural_mask``.

    Seed formula mirrors the dataset class:
        seed = base_seed * 1_000_003 + image_index * 9_176
    """
    def render(image_index: int, pil_image) -> "Any":
        import numpy as _np
        import torch as _torch
        from PIL import Image as _PILImage
        from .vicl.vicl_dataset import generate_procedural_mask

        rgb = pil_image.convert("RGB").resize((image_size, image_size), _PILImage.BICUBIC)
        img_t = _torch.from_numpy(_np.array(rgb, dtype=_np.float32) / 255.0).permute(2, 0, 1)

        seed = base_seed * 1_000_003 + image_index * 9_176
        mask = generate_procedural_mask(
            image_size=image_size,
            seed=seed,
            mask_kind=mask_kind,
            size_range=tuple(size_range),
        )
        masked = img_t * (1.0 - mask.unsqueeze(0)) + float(fill_value) * mask.unsqueeze(0)
        arr = (masked.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255).astype(_np.uint8)
        return _PILImage.fromarray(arr)

    return render


def _make_denoising_render_fn(
    image_size: int = 224,
    base_seed: int = 0,
    noise_type: str = "gaussian",
    std: float = 0.15,
    clip: bool = True,
):
    """Return a ``(image_index, PIL) -> PIL`` function that applies the same
    deterministic noise as ``VicLDatasetFromCSV._apply_denoise_noise`` for the
    query role (``is_query=True``).

    Seed formula mirrors the dataset class:
        seed = base_seed * 1_000_003 + image_index * 9_176 + 1_337
    """
    def render(image_index: int, pil_image) -> "Any":
        import numpy as _np
        import torch as _torch
        from PIL import Image as _PILImage
        from .vicl.vicl_dataset import apply_denoising_noise

        rgb = pil_image.convert("RGB").resize((image_size, image_size), _PILImage.BICUBIC)
        img_t = _torch.from_numpy(_np.array(rgb, dtype=_np.float32) / 255.0).permute(2, 0, 1)

        seed = base_seed * 1_000_003 + image_index * 9_176 + 1_337
        result = apply_denoising_noise(
            img=img_t, seed=seed, noise_type=noise_type,
            std=std, clip=clip, return_noise=False,
        )
        arr = (result["noisy"].clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255).astype(_np.uint8)
        return _PILImage.fromarray(arr)

    return render


def get_unsuppr_contexts_for_all_rows_same_split(
    csv_path: str,
    base_dir: Any,
    k: int,
    *,
    task_idx: int = 0,
    task_type: str = "global",
    modality: str = "rgb",
    render_fn: Any = None,
    render_tag: str = "",
    encoder: Any = None,
    model_name: str = "ViT-B-32-quickgelu",
    pretrained: str = "openai",
    device: Optional[str] = None,
    cache_dir: Any = None,
    show_progress: bool = True,
    progress_desc: str = "Building UnsupPR context sets (same split)",
) -> List[Dict[str, Any]]:
    """Generate CLIP-similarity (UnsupPR) context sets for all rows, same-split only.

    Encodes every image in the dataset once with a frozen CLIP ViT, then for
    each query returns the k most similar images from the same split (self
    excluded), ranked by cosine similarity descending.

    Return schema is identical to ``get_random_contexts_for_all_rows_same_split``:
    ``query_row_idx``, ``query_image_index``, ``query_split``,
    ``context_row_indices``, ``context_image_indices``.

    Args:
        csv_path: Path to ``image_meta_data.csv``.
        base_dir: Root dataset directory (e.g. ``dataset_4/``).  Image files are
            resolved as
            ``{base_dir}/images_{counter}_{task_idx}/image_{counter}_{task_idx}_{idx}.png``.
        k: Number of context images per query.
        task_idx: Task-directory index whose images are encoded for retrieval.
            Default 0 (the input/query image for virtually all datasets).
        task_type: ``"global"`` for pooled CLS token; ``"dense"`` for
            intermediate patch tokens.  Passed straight to ``CLIPEncoder.encode``.
        modality: ``"rgb"`` (default) or ``"grayscale"``.  Grayscale converts
            each image to luminance before encoding so that color information
            (the label in colorization) is not embedded into the index.
        render_fn: Optional ``(image_index: int, pil_image: PIL.Image) -> PIL.Image``
            callable applied to each image *before* CLIP encoding.  Use
            ``_make_inpainting_render_fn`` / ``_make_denoising_render_fn`` to
            produce deterministic task-rendered inputs that match what
            ``VicLDatasetFromCSV`` will present to the model at inference time.
            When ``None`` (default) images are encoded directly from disk.
        render_tag: Short string appended to the cache filename when *render_fn*
            is set (e.g. ``"inpainting"``).  Prevents stale cache hits when
            the same image directory is encoded with different render functions.
        encoder: Pre-built ``CLIPEncoder`` instance shared across datasets.
            When ``None``, a new encoder is created with *model_name*, *pretrained*,
            and *device*.
        model_name: open_clip model name (ignored when *encoder* is provided).
        pretrained: open_clip pretrained tag (ignored when *encoder* is provided).
        device: Target device string (ignored when *encoder* is provided).
        cache_dir: Directory for the on-disk ``[N, D]`` embedding tensor.
            When ``None`` embeddings are recomputed on every call.
        show_progress: Whether to display tqdm progress bars.
        progress_desc: Label for the context-building progress bar.
    """
    import hashlib
    import torch
    from pathlib import Path as _Path
    from PIL import Image as _Image

    try:
        from .retrieval.encoder import CLIPEncoder
    except ImportError:
        raise ImportError(
            "open-clip-torch is required for UnsupPR context generation. "
            "Install it with:  pip install open-clip-torch"
        )

    base_dir = _Path(base_dir)
    parts = base_dir.name.split("_")
    if len(parts) < 2 or not parts[-1].isdigit():
        raise ValueError(
            f"Cannot parse dataset counter from '{base_dir.name}'. "
            "Expected a directory named e.g. 'dataset_4'."
        )
    counter = parts[-1]

    img_dir = base_dir / f"images_{counter}_{task_idx}"
    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory for task {task_idx} not found: {img_dir}"
        )

    df = pd.read_csv(csv_path)
    assert "image_index" in df.columns and df["image_index"].is_unique and df["image_index"].notna().all(), \
        "image_index must exist, be unique, and non-null."
    assert "split" in df.columns, "CSV must have a 'split' column."
    df = df.copy().reset_index(drop=True)
    n = len(df)

    if encoder is None:
        encoder = CLIPEncoder(model_name=model_name, pretrained=pretrained, device=device)

    # --- Build or load full embedding matrix [N, D] ---
    cache_path: Optional[Any] = None
    if cache_dir is not None:
        cache_dir = _Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        csv_hash = hashlib.sha256(_Path(csv_path).read_bytes()).hexdigest()[:16]
        enc_id = encoder.encoder_id.replace("/", "-").replace("\\", "-")
        render_suffix = f"_{render_tag}" if render_tag else ""
        cache_path = cache_dir / f"emb_{enc_id}_{task_type}_{modality}{render_suffix}_{counter}_{task_idx}_{csv_hash}.pt"

    if cache_path is not None and cache_path.exists():
        try:
            all_embeddings = torch.load(cache_path, map_location="cpu", weights_only=True)
        except TypeError:
            all_embeddings = torch.load(cache_path, map_location="cpu")
    else:
        vecs: list = []
        row_iter: Any = range(n)
        if show_progress:
            row_iter = tqdm(
                row_iter, total=n,
                desc=f"[UnsupPR] Encoding ({task_type})", unit="img",
            )
        for row_idx in row_iter:
            idx_str = str(int(df.loc[row_idx, "image_index"]))
            img_path: Optional[_Path] = None
            for ext in (".png", ".jpg", ".jpeg"):
                p = img_dir / f"image_{counter}_{task_idx}_{idx_str}{ext}"
                if p.exists():
                    img_path = p
                    break
            if img_path is None:
                raise FileNotFoundError(
                    f"Image not found for index {idx_str} in {img_dir}"
                )
            image_index = int(df.loc[row_idx, "image_index"])
            with _Image.open(img_path) as im:
                pil_for_clip = render_fn(image_index, im) if render_fn is not None else im
                vecs.append(encoder.encode(pil_for_clip, task_type, modality=modality))

        all_embeddings = torch.stack(vecs, dim=0)  # [N, D]
        if cache_path is not None:
            torch.save(all_embeddings, cache_path)

    # Embeddings are L2-normalised; dot product == cosine similarity.
    sim_matrix: Any = all_embeddings @ all_embeddings.T  # [N, N]

    # --- Rank context images per query (same split, self excluded) ---
    split_to_row_indices: Dict[str, np.ndarray] = {
        s: np.asarray(idx_list, dtype=int)
        for s, idx_list in df.groupby("split").indices.items()
    }

    results: List[Dict[str, Any]] = []
    ctx_iter: Any = range(n)
    if show_progress:
        ctx_iter = tqdm(ctx_iter, total=n, desc=progress_desc, leave=True)

    for row_idx in ctx_iter:
        s = str(df.loc[row_idx, "split"])
        split_rows = split_to_row_indices[s]          # row indices in this split
        candidates = split_rows[split_rows != row_idx]  # exclude self
        k_eff = min(k, len(candidates))

        if k_eff == 0:
            top_context_rows: list = []
        else:
            cand_scores = sim_matrix[row_idx][candidates.tolist()]  # [|candidates|]
            top_local = torch.topk(cand_scores, k_eff).indices.tolist()
            top_context_rows = [int(candidates[li]) for li in top_local]

        top_context_rows.extend([-1] * (k - len(top_context_rows)))

        selected_image_indices = [
            (-1 if r == -1 else int(df.loc[r, "image_index"]))
            for r in top_context_rows
        ]

        results.append({
            "query_row_idx": row_idx,
            "query_image_index": int(df.loc[row_idx, "image_index"]),
            "query_split": s,
            "context_row_indices": top_context_rows,
            "context_image_indices": selected_image_indices,
        })

    return results
