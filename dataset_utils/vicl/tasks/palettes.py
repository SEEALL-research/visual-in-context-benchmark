"""
Palette utilities. Segmentation targets are rendered as RGB images, so a
deterministic per-class color is needed. Fixing the palette across query and
contexts is what makes class identity readable from the visual target.
"""

from pathlib import Path
import csv
import torch

def hash_palette(n: int = 256) -> torch.Tensor:
    """Deterministic fallback palette (no external file needed) generated from class id."""
    ids = torch.arange(n, dtype=torch.float32)
    r = ((ids * 37) % 255) / 255.0
    g = ((ids * 17 + 53) % 255) / 255.0
    b = ((ids * 29 + 199) % 255) / 255.0
    return torch.stack([r, g, b], dim=1)

def select_spread_colors(base_palette: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Pick ``num_classes`` colors from ``base_palette`` that are maximally distant in RGB.

    Greedy farthest-point sampling seeded with the darkest entry; gives visually
    distinguishable per-class colors so segmentation targets stay readable even
    with many classes.
    """
    if base_palette.ndim != 2 or base_palette.shape[1] != 3:
        raise ValueError(f"base_palette must have shape (N,3), got {tuple(base_palette.shape)}")

    N = base_palette.shape[0]
    if num_classes > N:
        raise ValueError(f"Cannot select {num_classes} colors from only {N} base colors")

    base = base_palette.detach().cpu()
    r, g, b = base[:, 0], base[:, 1], base[:, 2]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    first_idx = int(torch.argmin(luminance).item())

    selected = [first_idx]
    dist = torch.full((N,), float("inf"))

    for _ in range(1, num_classes):
        last = selected[-1]
        d = torch.norm(base - base[last], dim=1)
        dist = torch.minimum(dist, d)
        dist[selected] = -1.0
        next_idx = int(torch.argmax(dist).item())
        selected.append(next_idx)

    return torch.tensor(selected, dtype=torch.long)

def load_color_list_csv(path: Path) -> torch.Tensor:
    """Load a semicolon-separated color list (columns ``Idx`` + ``Color_Code_R-G-B``).

    The dataset uses this to source a large reference palette from which
    ``select_spread_colors`` then picks one color per class.
    """
    entries = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            idx_str = row.get("Idx") or row.get("ID") or row.get("index")
            rgb_str = row.get("Color_Code_R-G-B") or row.get("Color_Code_R_G_B")
            if not idx_str or not rgb_str:
                continue
            try:
                idx = int(idx_str)
            except ValueError:
                continue
            parts = [p.strip() for p in rgb_str.split("-")]
            if len(parts) != 3:
                continue
            try:
                r, g, b = (int(p) for p in parts)
            except ValueError:
                continue
            entries.append((idx, r, g, b))

    if not entries:
        raise ValueError(f"No usable colors found in color_list_csv: {path}")

    max_idx = max(e[0] for e in entries)
    palette = torch.zeros((max_idx, 3), dtype=torch.float32)
    for idx, r, g, b in entries:
        palette[idx - 1] = torch.tensor([r / 255.0, g / 255.0, b / 255.0])

    return palette
