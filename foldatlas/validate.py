"""Validation checks (O1.3/O1.4).

Every code has a severity: ERROR codes exclude the record, WARN codes are recorded only.
Validation never raises on malformed input: an unexpected failure becomes the
``validation_exception`` error so the record is excluded and its index logged.

Geometric tolerances are relative to the pattern's own size (largest |coordinate - centroid|),
so they do not depend on the dataset's coordinate units."""
from typing import Dict, List, Tuple

import numpy as np

from .features import _sector_angles
from .loader import Pattern

ERROR, WARN = "error", "warning"

CODES: Dict[str, Tuple[str, str]] = {
    # loader-level
    "read_error": (ERROR, "HDF5 read failed for this record"),
    "missing_record": (ERROR, "record's dataset is absent from its subgroup (grouped layout)"),
    "bad_count": (ERROR, "vertex/edge count or offsets outside the stored array bounds"),
    "nonint_edge_values": (ERROR, "edge indices are non-integral or non-finite"),
    # structure
    "bad_shape": (ERROR, "vertices not (V,2) or edges not (E,2)"),
    "empty": (ERROR, "no vertices or no edges"),
    "too_many_vertices": (ERROR, "more vertices than SchemaConfig.max_vertices"),
    "nonfinite_coords": (ERROR, "NaN or infinite vertex coordinate"),
    "index_out_of_range": (ERROR, "edge references a vertex index < 0 or >= V"),
    "self_loop": (ERROR, "edge joins a vertex to itself"),
    "duplicate_edge": (ERROR, "the same undirected edge appears twice"),
    "zero_length_edge": (ERROR, "edge endpoints coincide (relative tolerance)"),
    "zero_extent": (ERROR, "all vertices coincide: nothing to render"),
    "render_failed": (ERROR, "matplotlib rendering produced no ink or raised"),
    "validation_exception": (ERROR, "validator raised unexpectedly on this record"),
    # warnings: unusual but possibly valid origami
    "isolated_vertex": (WARN, "vertex with no incident crease"),
    "coincident_vertices": (WARN, "two distinct vertices at the same position (relative tolerance)"),
    "collinear_vertices": (WARN, "all vertices lie on one line"),
    "edge_crossing": (WARN, "two creases cross away from a shared vertex"),
    "vertex_on_edge": (WARN, "a vertex lies on the interior of a crease it is not an endpoint of"),
    "disconnected": (WARN, "crease graph has more than one connected component"),
    "tiny_sector_angle": (WARN, "two creases at a vertex are nearly overlapping (sector angle < MIN_SECTOR_RAD)"),
}
MIN_SECTOR_RAD = 1e-3  # ~0.06 degrees; the 10k real pilot had sector angles down to ~1e-5
ERRORS = {c for c, (s, _) in CODES.items() if s == ERROR}
WARNS = {c for c, (s, _) in CODES.items() if s == WARN}


def _scale(v: np.ndarray) -> float:
    return float(np.abs(v - v.mean(axis=0)).max())


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def geometry_warnings(v: np.ndarray, e: np.ndarray, tol: float) -> List[str]:
    """Crossing creases and vertices lying on creases, vectorised over all edge pairs.
    O(E^2 + V*E); E is small (tens) for this dataset."""
    out = []
    p, q = v[e[:, 0]], v[e[:, 1]]
    # edge-edge proper crossings (edges sharing an endpoint are skipped)
    i, j = np.triu_indices(len(e), 1)
    share = (e[i, :, None] == e[j, None, :]).any(axis=(1, 2))
    i, j = i[~share], j[~share]
    if len(i):
        d1, d2 = _cross(p[i], q[i], p[j]), _cross(p[i], q[i], q[j])
        d3, d4 = _cross(p[j], q[j], p[i]), _cross(p[j], q[j], q[i])
        if np.any((d1 * d2 < -tol ** 2) & (d3 * d4 < -tol ** 2)):
            out.append("edge_crossing")
    # vertex strictly inside an edge it is not an endpoint of
    seg = q - p
    L2 = np.einsum("ij,ij->i", seg, seg)
    rel = v[:, None, :] - p[None, :, :]                       # (V, E, 2)
    t = np.einsum("vej,ej->ve", rel, seg) / np.where(L2 > 0, L2, 1)
    dist = np.abs(seg[None, :, 0] * rel[..., 1] - seg[None, :, 1] * rel[..., 0]) / np.sqrt(np.where(L2 > 0, L2, 1))
    endpoint = (np.arange(len(v))[:, None] == e[None, :, 0]) | (np.arange(len(v))[:, None] == e[None, :, 1])
    if np.any((t > 1e-9) & (t < 1 - 1e-9) & (dist <= tol) & ~endpoint):
        out.append("vertex_on_edge")
    return out


def _components(n: int, e: np.ndarray) -> np.ndarray:
    """Connected-component label per vertex (union-find)."""
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in e:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(x) for x in range(n)])


def _validate(p: Pattern, max_vertices: int, rel_tol: float) -> List[str]:
    if p.load_issues:
        return list(p.load_issues)
    v, e = np.asarray(p.vertices), np.asarray(p.edges)
    if v.ndim != 2 or v.shape[1:] != (2,) or e.ndim != 2 or e.shape[1:] != (2,):
        return ["bad_shape"]
    if len(v) == 0 or len(e) == 0:
        return ["empty"]
    issues = []
    if len(v) > max_vertices:
        issues.append("too_many_vertices")
    finite = bool(np.all(np.isfinite(v)))
    if not finite:
        issues.append("nonfinite_coords")
    if e.min() < 0 or e.max() >= len(v):
        issues.append("index_out_of_range")
        return issues  # later checks would index out of bounds
    if np.any(e[:, 0] == e[:, 1]):
        issues.append("self_loop")
    und = np.sort(e, axis=1)
    if len(np.unique(und, axis=0)) != len(und):
        issues.append("duplicate_edge")
    if len(np.unique(e)) != len(v):
        issues.append("isolated_vertex")
    if len(np.unique(_components(len(v), e))) > 1:
        issues.append("disconnected")
    if not finite:
        return issues
    s = _scale(v)
    if s == 0:
        issues.append("zero_extent")
        return issues
    tol = rel_tol * s
    lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    if np.any(lengths <= tol):
        issues.append("zero_length_edge")
    d = np.linalg.norm(v[:, None] - v[None], axis=2)
    if np.any(d[np.triu_indices(len(v), 1)] <= tol):
        issues.append("coincident_vertices")
    c = v - v.mean(axis=0)
    if len(v) >= 3 and np.linalg.svd(c, compute_uv=False)[-1] <= tol:
        issues.append("collinear_vertices")
    good = e[e[:, 0] != e[:, 1]]
    if len(good):
        issues.extend(geometry_warnings(v, good, tol))
        sec = _sector_angles(v, good, np.bincount(good.ravel(), minlength=len(v)))
        if any(s.min() < MIN_SECTOR_RAD for s in sec.values()):
            issues.append("tiny_sector_angle")
    return issues


def validate_pattern(p: Pattern, max_vertices: int = 23, tol: float = 1e-9) -> List[str]:
    """Return the list of issue codes for `p` (empty list = clean). `tol` is relative to the
    pattern's size. Never raises."""
    try:
        return _validate(p, max_vertices, tol)
    except Exception:  # malformed input must not stop the pipeline; the record is excluded
        return ["validation_exception"]


def is_excluded(issues) -> bool:
    return any(i in ERRORS for i in issues)


def render_check(p: Pattern) -> bool:
    """Rendering integrity: figure draws and produces non-background pixels."""
    from .render import render_to_array
    try:
        img = render_to_array(p, size=128)
    except Exception:
        return False
    return bool(img.size) and bool(np.any(img < 250))
