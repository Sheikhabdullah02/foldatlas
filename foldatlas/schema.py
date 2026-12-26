"""HDF5 layout configuration and schema checks.

The real ETH Zurich file's key names and layout are NOT verified (the dataset was not
available when this was written). Run scripts/inspect_h5.py on the real file, then set
the keys with SchemaConfig or the build_subset.py flags.

Two layouts are supported:

``padded`` (default) - one row per pattern
    vertices: (N, Vmax, 2) float   padding = trailing NaN rows (or rows beyond n_vertices)
    edges:    (N, Emax, 2) int     padding = trailing rows of edge_pad_value (or rows beyond n_edges)
    optional count datasets n_vertices (N,), n_edges (N,)

``ragged`` - flat arrays plus offsets (CSR style)
    vertices:        (sumV, 2) float
    edges:           (sumE, 2) int, vertex indices local to each pattern
    vertex_offsets:  (N+1,) int, pattern i owns vertices[vo[i]:vo[i+1]]
    edge_offsets:    (N+1,) int

``grouped`` - one small dataset per pattern, in numbered subgroups (the real ETH file, per its README)
    vertex_coords/<g>/<k>: (V, 2) float     g = 0..G-1, each subgroup holds group_size patterns
    edge_lists/<g>/<k>:    (E, 2) int
    record i lives in subgroup i // group_size; k is its position in the subgroup
    (or its global index; check_schema detects which naming the file uses).
    Set vertices_key="vertex_coords", edges_key="edge_lists".
"""
from dataclasses import asdict, dataclass
from typing import Optional

LAYOUTS = ("padded", "ragged", "grouped")


class SchemaError(ValueError):
    """The source does not match the configured schema (missing key, wrong shape...)."""


@dataclass(frozen=True)
class SchemaConfig:
    vertices_key: str = "vertices"
    edges_key: str = "edges"
    n_vertices_key: Optional[str] = None
    n_edges_key: Optional[str] = None
    edge_pad_value: int = -1
    max_vertices: int = 23  # dataset description: "up to 23 vertices"
    layout: str = "padded"
    vertex_offsets_key: str = "vertex_offsets"
    edge_offsets_key: str = "edge_offsets"
    group_size: int = 20000

    def as_dict(self) -> dict:
        return asdict(self)


def _get(source, key: str):
    try:
        return source[key]
    except KeyError:
        keys = sorted(source.keys()) if hasattr(source, "keys") else "?"
        raise SchemaError(f"dataset '{key}' not found in source; top-level keys: {keys}. "
                          "Run scripts/inspect_h5.py and pass the right --*-key flags.") from None


def check_schema(source, cfg: SchemaConfig) -> int:
    """Check that the configured datasets exist and agree in shape; return the record count.
    Reads only metadata (shape/dtype), never data."""
    if cfg.layout not in LAYOUTS:
        raise SchemaError(f"unknown layout '{cfg.layout}', expected one of {LAYOUTS}")
    V, E = _get(source, cfg.vertices_key), _get(source, cfg.edges_key)
    if cfg.layout == "grouped":
        return _check_grouped(V, E, cfg)
    if cfg.layout == "ragged":
        if len(V.shape) != 2 or V.shape[1] != 2 or len(E.shape) != 2 or E.shape[1] != 2:
            raise SchemaError(f"ragged layout needs vertices (S,2) and edges (S,2); got {V.shape}, {E.shape}")
        vo, eo = _get(source, cfg.vertex_offsets_key), _get(source, cfg.edge_offsets_key)
        if len(vo.shape) != 1 or vo.shape != eo.shape or vo.shape[0] < 1:
            raise SchemaError(f"offset arrays must be 1-D and equal length; got {vo.shape}, {eo.shape}")
        return int(vo.shape[0]) - 1
    if len(V.shape) != 3 or V.shape[2] != 2:
        raise SchemaError(f"padded layout needs vertices (N,Vmax,2); got {V.shape}")
    if len(E.shape) != 3 or E.shape[2] != 2:
        raise SchemaError(f"padded layout needs edges (N,Emax,2); got {E.shape}")
    n = int(V.shape[0])
    if E.shape[0] != n:
        raise SchemaError(f"vertices has {n} records but edges has {E.shape[0]}")
    for k in (cfg.n_vertices_key, cfg.n_edges_key):
        if k and tuple(_get(source, k).shape) != (n,):
            raise SchemaError(f"count dataset '{k}' must have shape ({n},), got {_get(source, k).shape}")
    return n


def _check_grouped(V, E, cfg: SchemaConfig) -> int:
    """Subgroups must be named 0..G-1 in both groups; the first and last subgroups are counted
    (all but the last must hold group_size patterns). Counting all 400 subgroups of the real file
    takes minutes on a cold disk, so middle subgroups are not counted here: a record missing from
    one is reported per record as `missing_record` when it is sampled. Reads no pattern data."""
    if not hasattr(V, "keys") or not hasattr(E, "keys"):
        raise SchemaError("grouped layout needs vertices_key and edges_key to be groups of subgroups")
    names = sorted(V.keys(), key=lambda k: int(k) if str(k).isdigit() else -1)
    if not names or names != [str(g) for g in range(len(names))] or sorted(E.keys()) != sorted(names):
        raise SchemaError(f"grouped layout needs subgroups named 0..G-1 in both groups; got {names[:5]}...")
    probe = sorted({names[0], names[-1]}, key=int)
    sizes = {g: len(V[g]) for g in probe}
    if {g: len(E[g]) for g in probe} != sizes:
        raise SchemaError("vertex and edge subgroups hold different numbers of patterns")
    if (len(names) > 1 and sizes[names[0]] != cfg.group_size) or sizes[names[-1]] > cfg.group_size:
        raise SchemaError(f"subgroups must hold group_size={cfg.group_size} patterns (last may hold fewer); "
                          f"got {sizes}")
    return (len(names) - 1) * cfg.group_size + sizes[names[-1]]


def grouped_name(V, cfg: SchemaConfig):
    """Return f(i) -> (subgroup, dataset name) for the file's naming (local or global index)."""
    if len(V) > 1 and str(cfg.group_size) in V["1"]:
        return lambda i: (str(i // cfg.group_size), str(i))
    return lambda i: (str(i // cfg.group_size), str(i % cfg.group_size))


def describe_h5(f, max_items: int = 50):
    """Return (path, shape, dtype) for datasets in an open h5py file (for inspect_h5.py)."""
    rows = []

    def visit(name, obj):
        if hasattr(obj, "shape"):
            rows.append((name, tuple(obj.shape), str(obj.dtype)))
        return True if len(rows) >= max_items else None  # non-None stops visititems (8M datasets!)

    f.visititems(visit)
    return rows
