"""Interpretable baseline descriptors (O2.1).

All geometric features are computed on normalise_coords() output (centroid at 0, largest
|coordinate| = 1), so they are invariant to translation and uniform scale and comparable
across patterns. Every feature is finite for any pattern that passes validation; values
that are undefined for a pattern (e.g. no degree-4 vertices) use the documented fill value
0.0, and a companion count feature tells the model when that happened.

FEATURE_SPEC documents each feature: (name, definition, origami relevance)."""
from typing import Dict, List, Tuple

import numpy as np

from .graph import degrees, normalise_coords
from .loader import Pattern

FEATURE_SPEC: List[Tuple[str, str, str]] = [
    # --- stage-1 descriptors (kept unchanged) ---
    ("n_vertices", "V", "pattern size"),
    ("n_edges", "E (creases)", "pattern size"),
    ("mean_degree", "2E/V", "crease density per vertex"),
    ("max_degree", "max_v deg(v)", "most complex vertex"),
    ("frac_deg4", "fraction of vertices with degree 4", "degree-4 vertices are the classic rigid-foldable vertex type"),
    ("edge_len_mean", "mean crease length (normalised coords)", "crease scale"),
    ("edge_len_std", "std of crease length", "crease length spread"),
    ("edge_len_min", "min crease length", "smallest feature; tiny creases are hard to fold"),
    ("edge_len_max", "max crease length", "largest crease"),
    ("bbox_aspect", "min(width,height)/max(width,height), 0 if degenerate", "sheet shape"),
    ("mean_radius", "mean |v| from centroid", "spatial spread"),
    # --- graph features ---
    ("min_degree", "min_v deg(v)", "boundary/leaf vertices have low degree"),
    ("degree_var", "variance of deg(v)", "vertex-type irregularity"),
    ("frac_deg1", "fraction of degree-1 vertices", "crease ends on the boundary or dangling"),
    ("frac_deg3", "fraction of degree-3 vertices", "degree-3 vertices cannot fold flat; may matter for rigidity"),
    ("frac_deg_ge5", "fraction of vertices with degree >= 5", "high-degree vertices"),
    ("n_components", "connected components of the crease graph", "connectivity"),
    ("density", "2E / (V(V-1)), 0 if V<2", "graph density"),
    ("cycle_rank", "E - V + C (independent cycles); faces of a planar crease graph", "number of enclosed facets"),
    ("n_triangles", "number of 3-cycles = trace(A^3)/6", "triangulated regions"),
    ("avg_shortest_path", "mean hop distance over connected vertex pairs, 0 if none", "graph compactness"),
    ("diameter", "max finite hop distance", "longest crease chain"),
    # --- geometric features ---
    ("bbox_width", "x extent (normalised coords)", "sheet shape"),
    ("bbox_height", "y extent (normalised coords)", "sheet shape"),
    ("centroid_offset", "|vertex centroid - bbox centre|", "spatial asymmetry"),
    ("max_radius", "max |v| from centroid", "spatial spread"),
    ("radius_std", "std of |v|", "radial uniformity"),
    ("hull_fill", "convex-hull area / bbox area, 0 if degenerate", "compactness of the vertex cloud"),
    ("edge_len_cv", "edge_len_std / edge_len_mean", "scale-free geometric irregularity"),
    ("sector_angle_min", "min angle between consecutive creases around a vertex (rad)", "sharp sectors are hard to fold"),
    ("sector_angle_std", "std of all sector angles (rad)", "angular irregularity"),
    ("n_deg4_interior", "degree-4 vertices not on the outer face of the planar crease graph", "count backing the next feature"),
    ("kawasaki_residual_mean", "mean |a1-a2+a3-a4| over interior degree-4 vertices, 0 if none",
     "0 means Kawasaki flat-foldability condition holds; dataset is rigid-foldable, not necessarily flat-foldable"),
]
FEATURE_NAMES = [n for n, _, _ in FEATURE_SPEC]


def _hop_distances(n: int, edges: np.ndarray) -> np.ndarray:
    """All-pairs hop distance by BFS frontier expansion with boolean matrices; inf if unreachable.
    O(D * V^3) with D the diameter; V <= ~23 here."""
    A = np.zeros((n, n), dtype=bool)
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = True
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0)
    reach = np.eye(n, dtype=bool)
    frontier = reach.copy()
    for d in range(1, n):
        frontier = (frontier.astype(np.uint8) @ A.astype(np.uint8) > 0) & ~reach
        if not frontier.any():
            break
        dist[frontier] = d
        reach |= frontier
    return dist


def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _hull_area(pts: np.ndarray) -> float:
    """Convex-hull area (Andrew's monotone chain + shoelace)."""
    p = np.unique(pts, axis=0)
    if len(p) < 3:
        return 0.0

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h

    hull = np.array(half(p)[:-1] + half(p[::-1])[:-1])
    x, y = hull[:, 0], hull[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _sector_angles(v: np.ndarray, edges: np.ndarray, deg: np.ndarray):
    """Per vertex with degree >= 2: sorted angular gaps between incident creases (sum to 2*pi)."""
    out = {}
    both = np.concatenate([edges, edges[:, ::-1]])
    for i in np.flatnonzero(deg >= 2):
        nb = both[both[:, 0] == i, 1]
        d = v[nb] - v[i]
        ang = np.sort(np.arctan2(d[:, 1], d[:, 0]))
        out[i] = np.diff(np.append(ang, ang[0] + 2 * np.pi))  # cyclic order preserved
    return out


def boundary_vertices(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Boolean mask of vertices on the outer face of the planar crease graph (the paper edge).
    Traces every face (turn to the next crease clockwise at each vertex); faces with
    non-positive signed area are outer faces (one per connected component).
    Assumes no crossing creases (validation warns on those)."""
    n = len(v)
    nbrs = [[] for _ in range(n)]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    for i in range(n):  # counter-clockwise order around each vertex
        nbrs[i].sort(key=lambda j: np.arctan2(v[j, 1] - v[i, 1], v[j, 0] - v[i, 0]))
    on = np.zeros(n, dtype=bool)
    seen = set()
    for a, b in edges:
        for start in ((int(a), int(b)), (int(b), int(a))):
            if start in seen:
                continue
            face, he = [], start
            while he not in seen:
                seen.add(he)
                u, w = he
                face.append(u)
                k = nbrs[w].index(u)
                he = (w, nbrs[w][(k - 1) % len(nbrs[w])])
            x, y = v[face, 0], v[face, 1]
            if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) <= 0:
                on[face] = True
    return on


def describe(p: Pattern) -> Dict[str, float]:
    v = normalise_coords(np.asarray(p.vertices, dtype=np.float64))
    e = np.asarray(p.edges)
    n, m = len(v), len(e)
    d = degrees(p)
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    r = np.linalg.norm(v, axis=1)

    dist = _hop_distances(n, e)
    finite = np.isfinite(dist) & ~np.eye(n, dtype=bool)
    reach = (np.isfinite(dist)).astype(np.int8)
    n_comp = len({row.tobytes() for row in reach})  # identical reachability rows = same component
    A = np.zeros((n, n))
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1

    sectors = _sector_angles(v, e, d)
    all_sec = np.concatenate(list(sectors.values())) if sectors else np.zeros(0)
    outer = boundary_vertices(v, e)
    kaw = [abs(s[0] - s[1] + s[2] - s[3]) for i, s in sectors.items() if d[i] == 4 and not outer[i]]
    bbox_area = float(ext[0] * ext[1])

    f = {
        "n_vertices": n, "n_edges": m,
        "mean_degree": float(d.mean()), "max_degree": int(d.max()),
        "frac_deg4": float(np.mean(d == 4)),
        "edge_len_mean": float(L.mean()), "edge_len_std": float(L.std()),
        "edge_len_min": float(L.min()), "edge_len_max": float(L.max()),
        "bbox_aspect": float(ext.min() / ext.max()) if ext.max() > 0 else 0.0,
        "mean_radius": float(r.mean()),
        "min_degree": int(d.min()), "degree_var": float(d.var()),
        "frac_deg1": float(np.mean(d == 1)), "frac_deg3": float(np.mean(d == 3)),
        "frac_deg_ge5": float(np.mean(d >= 5)),
        "n_components": n_comp,
        "density": 2 * m / (n * (n - 1)) if n > 1 else 0.0,
        "cycle_rank": m - n + n_comp,
        "n_triangles": int(round(np.trace(A @ A @ A) / 6)),
        "avg_shortest_path": float(dist[finite].mean()) if finite.any() else 0.0,
        "diameter": float(dist[finite].max()) if finite.any() else 0.0,
        "bbox_width": float(ext[0]), "bbox_height": float(ext[1]),
        "centroid_offset": float(np.linalg.norm((lo + hi) / 2)),
        "max_radius": float(r.max()), "radius_std": float(r.std()),
        "hull_fill": _hull_area(v) / bbox_area if bbox_area > 0 else 0.0,
        "edge_len_cv": float(L.std() / L.mean()) if L.mean() > 0 else 0.0,
        "sector_angle_min": float(all_sec.min()) if all_sec.size else 0.0,
        "sector_angle_std": float(all_sec.std()) if all_sec.size else 0.0,
        "n_deg4_interior": len(kaw),
        "kawasaki_residual_mean": float(np.mean(kaw)) if kaw else 0.0,
    }
    return f


def vector(p: Pattern) -> np.ndarray:
    d = describe(p)
    x = np.array([d[k] for k in FEATURE_NAMES], dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)  # belt and braces; tested to be no-op


def feature_schema() -> List[dict]:
    """Machine-readable feature documentation (written to the run directory)."""
    counts = {"n_vertices", "n_edges", "max_degree", "min_degree", "n_components", "cycle_rank",
              "n_triangles", "n_deg4_interior"}
    return [{"name": n, "dtype": "float64 (integer-valued)" if n in counts else "float64",
             "definition": dfn, "relevance": rel,
             "invariance": "translation, uniform scale, vertex order",
             "missing_value": "0.0 when undefined (see definition)",
             "normalisation": "counts: consider log1p; others already scale-free; standardise per training split only"}
            for n, dfn, rel in FEATURE_SPEC]
