"""2D crease-pattern rendering (headless Agg).

The dataset has no mountain/valley labels, so creases are never coloured by fold type.
Colour modes only encode quantities computed from the geometry/graph:
    "plain"      all creases black (the original representation)
    "degree"     vertices coloured by degree
    "component"  creases coloured by connected component
    "edge_length" creases coloured by normalised length
Invalid patterns are drawn as a labelled placeholder instead of raising."""
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

MODES = ("plain", "degree", "component", "edge_length")


def _drawable(p) -> bool:
    v, e = np.asarray(p.vertices), np.asarray(p.edges)
    return (v.ndim == 2 and v.shape[1:] == (2,) and len(v) > 0 and np.all(np.isfinite(v))
            and e.ndim == 2 and e.shape[1:] == (2,) and len(e) > 0
            and np.issubdtype(e.dtype, np.integer) and e.min() >= 0 and e.max() < len(v))


def draw_pattern(ax, p, lw: float = 1.0, show_vertices: bool = True, mode: str = "plain",
                 normalise: bool = False, label: Optional[str] = None) -> bool:
    """Draw `p` on `ax`. Returns False (and draws a placeholder) if `p` cannot be drawn."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    ax.set_aspect("equal")
    ax.axis("off")
    if label:
        ax.set_title(label, fontsize=7)
    if not _drawable(p):
        ax.text(0.5, 0.5, "invalid\npattern", ha="center", va="center", fontsize=8, color="tab:red",
                transform=ax.transAxes)
        return False
    v, e = np.asarray(p.vertices, dtype=float), np.asarray(p.edges)
    if normalise:  # consistent scaling across a grid
        from .graph import normalise_coords
        v = normalise_coords(v)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
    segs = v[e]
    colors = "black"
    if mode == "edge_length":
        L = np.linalg.norm(segs[:, 0] - segs[:, 1], axis=1)
        colors = plt.cm.viridis(L / L.max() if L.max() > 0 else L)
    elif mode == "component":
        from .validate import _components
        comp = _components(len(v), e)
        _, cid = np.unique(comp[e[:, 0]], return_inverse=True)
        colors = plt.cm.tab10(cid % 10)
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=lw))
    if not normalise:
        ax.autoscale_view()
    if show_vertices:
        if mode == "degree":
            deg = np.bincount(e.ravel(), minlength=len(v))
            sc = ax.scatter(v[:, 0], v[:, 1], s=14, c=deg, cmap="plasma", vmin=0, vmax=max(6, deg.max()), zorder=3)
            ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        else:
            ax.scatter(v[:, 0], v[:, 1], s=8, color="tab:red", zorder=3)
    return True


def render_to_array(p, size: int = 256) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(1, 1), dpi=size)
    try:
        if not draw_pattern(ax, p):
            raise ValueError("pattern is not drawable")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        return buf.mean(axis=2)
    finally:
        plt.close(fig)


def save_pattern(p, path, mode: str = "plain", annotate: bool = True) -> None:
    """Single pattern to PNG, optionally annotated with id and basic counts."""
    fig, ax = plt.subplots(figsize=(4, 4))
    label = f"#{p.idx}  V={len(p.vertices)} E={len(p.edges)}" if annotate else None
    draw_pattern(ax, p, mode=mode, label=label)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_grid(patterns: Sequence, path, cols: int = 5, title: Optional[str] = None,
              mode: str = "plain", labels: Optional[Sequence[str]] = None, normalise: bool = False) -> None:
    """Grid of patterns to PNG. `labels` defaults to '#<source index>'."""
    rows = max(1, int(np.ceil(len(patterns) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows), squeeze=False)
    flat = axes.ravel()
    for ax in flat:
        ax.axis("off")
    for k, (ax, p) in enumerate(zip(flat, patterns)):
        draw_pattern(ax, p, mode=mode, normalise=normalise,
                     label=labels[k] if labels is not None else f"#{p.idx}")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_comparison(pairs: Sequence, path, title: Optional[str] = None,
                    labels: Optional[Sequence[str]] = None) -> None:
    """Side-by-side rows of patterns (e.g. a duplicate and its original), same scaling per row."""
    flat = [p for pair in pairs for p in pair]
    cols = max(len(pair) for pair in pairs) if pairs else 1
    save_grid(flat, path, cols=cols, title=title, labels=labels, normalise=True)
