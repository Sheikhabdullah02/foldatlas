"""Synthetic data in the padded (and optionally ragged) layout, for tests, demos and benchmarks.

NOT real origami: jittered grid graphs, some with diagonal creases, plus injected
duplicates and corruption whose ground truth is returned in `truth`. Nothing measured on
this data says anything about the real ETH dataset."""
from typing import Dict

import numpy as np


def _grid(rng, w: int, h: int, diag_p: float):
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    pts = np.c_[xs.ravel(), ys.ravel()].astype(float) + rng.normal(0, 0.1, (w * h, 2))
    edges = []
    for y in range(h):
        for x in range(w):
            a = y * w + x
            if x + 1 < w:
                edges.append((a, a + 1))
            if y + 1 < h:
                edges.append((a, a + w))
            if x + 1 < w and y + 1 < h and rng.random() < diag_p:
                edges.append((a, a + w + 1))
    return pts, np.array(edges, dtype=np.int64)


def make_arrays(n: int = 500, vmax: int = 23, emax: int = 60, seed: int = 0, corrupt_frac: float = 0.05,
                dup_frac: float = 0.03, diag_p: float = 0.0, with_truth: bool = False) -> Dict[str, np.ndarray]:
    """Padded arrays {vertices, edges, n_vertices, n_edges}. With diag_p > 0 some grid cells get a
    diagonal crease (more topologies). With with_truth=True a 'truth' entry records per record:
    0 clean, 1 corrupted, 2 raw duplicate, 3 translated+scaled duplicate, 4 permuted+rotated copy
    (structurally equivalent, geometrically different)."""
    rng = np.random.default_rng(seed)
    V = np.full((n, vmax, 2), np.nan)
    E = np.full((n, emax, 2), -1, dtype=np.int64)
    NV = np.zeros(n, dtype=np.int64)
    NE = np.zeros(n, dtype=np.int64)
    truth = np.zeros(n, dtype=np.int8)
    clean = []  # records safe to copy
    for i in range(n):
        if clean and rng.random() < dup_frac:
            j = clean[int(rng.integers(0, len(clean)))]
            k, m = NV[j], NE[j]
            kind = int(rng.integers(2, 5)) if diag_p > 0 else 3  # stage-1 behaviour when diag_p == 0
            v, e = V[j, :k].copy(), E[j, :m].copy()
            if kind == 3:
                v = v * 2.0 + 1.0
            elif kind == 4:
                perm = rng.permutation(k)
                inv = np.argsort(perm)
                v = (v @ np.array([[0.0, -1.0], [1.0, 0.0]]))[perm] * 1.3  # rotate 90 deg, reorder, scale
                e = inv[e][rng.permutation(m)]
            V[i, :k], E[i, :m], NV[i], NE[i], truth[i] = v, e, k, m, kind
            continue
        w, h = int(rng.integers(2, 5)), int(rng.integers(2, 6))
        pts, edges = _grid(rng, w, h, diag_p)
        k, m = len(pts), len(edges)
        V[i, :k], E[i, :m], NV[i], NE[i] = pts, edges, k, m
        if rng.random() < corrupt_frac:
            truth[i] = 1
            kind = int(rng.integers(0, 4))
            if kind == 0:
                V[i, 0, 0] = np.nan
            elif kind == 1:
                E[i, 0, 1] = k + 5
            elif kind == 2:
                E[i, 1] = E[i, 0]
            else:
                E[i, 0, 1] = E[i, 0, 0]
        else:
            clean.append(i)
    out = {"vertices": V, "edges": E, "n_vertices": NV, "n_edges": NE}
    if with_truth:
        out["truth"] = truth
    return out


def to_ragged(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Convert padded arrays (with count datasets) to the ragged CSR layout."""
    NV, NE = arrays["n_vertices"], arrays["n_edges"]
    vo = np.concatenate([[0], np.cumsum(NV)]).astype(np.int64)
    eo = np.concatenate([[0], np.cumsum(NE)]).astype(np.int64)
    v = np.concatenate([arrays["vertices"][i, :NV[i]] for i in range(len(NV))])
    e = np.concatenate([arrays["edges"][i, :NE[i]] for i in range(len(NE))])
    return {"vertices": v, "edges": e, "vertex_offsets": vo, "edge_offsets": eo}


def to_grouped(arrays: Dict[str, np.ndarray], group_size: int, local_names: bool = True) -> dict:
    """Convert padded arrays to the grouped layout of the real ETH file:
    {"vertex_coords": {"<g>": {"<k>": (V,2)}}, "edge_lists": {...}}."""
    NV, NE = arrays["n_vertices"], arrays["n_edges"]
    out: dict = {"vertex_coords": {}, "edge_lists": {}}
    for i in range(len(NV)):
        g, k = str(i // group_size), str(i % group_size if local_names else i)
        out["vertex_coords"].setdefault(g, {})[k] = arrays["vertices"][i, :NV[i]]
        out["edge_lists"].setdefault(g, {})[k] = arrays["edges"][i, :NE[i]]
    return out


def write_h5(path, arrays, chunks=True) -> None:
    """Write a (possibly nested) dict of arrays; nested dicts become HDF5 groups."""
    import h5py

    def put(grp, d):
        for k, a in d.items():
            if isinstance(a, dict):
                put(grp.create_group(k), a)
            else:
                grp.create_dataset(k, data=a, chunks=chunks if np.asarray(a).size else None)

    with h5py.File(path, "w") as f:
        put(f, arrays)
