"""Chunked HDF5 reading + reproducible sampling (O1.3).

Never loads the full dataset. Sampled indices are read in batches of at most ``chunk``
records; each batch is read as a contiguous span when the selection is dense, by h5py
point selection when it is sparse (stage 1 read every whole slab containing a sample,
which touches ~92% of an 8M-row file for a 10k sample). `source` can be an
open h5py.File or any mapping of name -> array-like supporting slicing (used by tests).

Malformed records never raise here: they are returned as Patterns with ``load_issues``
set, so validation can record and exclude them with their original index."""
import logging
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import numpy as np

from .schema import SchemaConfig, SchemaError, check_schema, grouped_name

log = logging.getLogger(__name__)

# Read a contiguous span when it is at most this many times longer than the selection.
DENSE_SPAN_FACTOR = 4


@dataclass
class Pattern:
    idx: int                 # row index in the source dataset
    vertices: np.ndarray     # (V, 2) float64
    edges: np.ndarray        # (E, 2) int64
    load_issues: List[str] = field(default_factory=list)  # set by the loader for corrupt records


@dataclass
class ReadStats:
    """I/O accounting for one iter_patterns call (used by audit and benchmarks)."""
    rows_requested: int = 0
    rows_read: int = 0
    slabs: int = 0  # read batches
    read_errors: int = 0


def open_h5(path: str):
    import h5py  # lazy: core logic does not need h5py
    return h5py.File(path, "r")


def total_records(source, cfg: SchemaConfig) -> int:
    return check_schema(source, cfg)


def sample_indices(total: int, n: int, seed: int) -> np.ndarray:
    """Reproducible sorted sample without replacement (sorted => sequential disk access).
    numpy's Generator.choice(replace=False) costs O(n) memory for n << total, so sampling
    10k of 8M takes milliseconds and never materialises an 8M permutation."""
    if total < 0 or n < 0:
        raise ValueError("total and n must be non-negative")
    n = min(n, total)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(total, size=n, replace=False)).astype(np.int64)


def _bad(i: int, code: str) -> Pattern:
    return Pattern(int(i), np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64), [code])


def _as_edges(e: np.ndarray, issues: list) -> np.ndarray:
    """Cast edge rows to int64; float storage is accepted only if every value is integral."""
    if e.size and not np.issubdtype(e.dtype, np.integer):
        ef = e.astype(np.float64)
        if not np.all(np.isfinite(ef)) or np.any(ef != np.round(ef)):
            issues.append("nonint_edge_values")
            return np.zeros((0, 2), dtype=np.int64)
        e = ef
    return e.astype(np.int64)


def _count(x) -> Optional[int]:
    """Count field as int; -1 (forces bad_count) if it is not a finite integral number."""
    if x is None:
        return None
    x = float(x)
    return int(x) if np.isfinite(x) and x == int(x) else -1


def _unpad(i, v_row, e_row, nv: Optional[int], ne: Optional[int], cfg: SchemaConfig) -> Pattern:
    issues: list = []
    v = np.asarray(v_row, dtype=np.float64)
    e = np.asarray(e_row)
    nv, ne = _count(nv), _count(ne)
    if nv is not None:
        if not (0 <= nv <= len(v)):
            return _bad(i, "bad_count")
        v = v[: int(nv)]
    else:  # strip trailing all-NaN padding only; an interior NaN row is real (corrupt) data
        pad = np.all(np.isnan(v), axis=1)
        v = v[: len(v) - int(np.argmin(pad[::-1])) if not pad.all() else 0]
    if ne is not None:
        if not (0 <= ne <= len(e)):
            return _bad(i, "bad_count")
        e = e[: int(ne)]
    else:
        pad = np.all(e == cfg.edge_pad_value, axis=1)
        e = e[: len(e) - int(np.argmin(pad[::-1])) if not pad.all() else 0]
    return Pattern(int(i), v, _as_edges(e, issues), issues)


def _read_rows(ds, sel: np.ndarray, start: int, stop: int, dense: bool):
    """Rows `sel` of dataset `ds`; returns (array aligned with sel, rows physically read)."""
    if dense:
        return np.asarray(ds[start:stop])[sel - start], stop - start
    return np.asarray(ds[sel]), len(sel)  # h5py point selection: indices must be increasing


def _padded_group(source, cfg, sel, start, stop, stats) -> List[Pattern]:
    V, E = source[cfg.vertices_key], source[cfg.edges_key]
    NV = source[cfg.n_vertices_key] if cfg.n_vertices_key else None
    NE = source[cfg.n_edges_key] if cfg.n_edges_key else None
    span = int(sel[-1]) - int(sel[0]) + 1
    dense = span <= DENSE_SPAN_FACTOR * len(sel)
    a, b = (int(sel[0]), int(sel[-1]) + 1)
    v_rows, n = _read_rows(V, sel, a, b, dense)
    e_rows, _ = _read_rows(E, sel, a, b, dense)
    nv = _read_rows(NV, sel, a, b, dense)[0] if NV is not None else None
    ne = _read_rows(NE, sel, a, b, dense)[0] if NE is not None else None
    stats.rows_read += n
    return [_unpad(i, v_rows[k], e_rows[k], None if nv is None else nv[k],
                   None if ne is None else ne[k], cfg) for k, i in enumerate(sel)]


def _ragged_group(source, cfg, sel, start, stop, stats) -> List[Pattern]:
    V, E = source[cfg.vertices_key], source[cfg.edges_key]
    VO, EO = source[cfg.vertex_offsets_key], source[cfg.edge_offsets_key]
    a, b = int(sel[0]), int(sel[-1]) + 2
    if b - a <= DENSE_SPAN_FACTOR * len(sel):
        vo, eo = np.asarray(VO[a:b], dtype=np.int64), np.asarray(EO[a:b], dtype=np.int64)
        lo, hi = sel - a, sel - a + 1
        vs, ve, es, ee = vo[lo], vo[hi], eo[lo], eo[hi]
    else:  # sparse: point-select the start and end offsets only
        vs, ve = np.asarray(VO[sel], dtype=np.int64), np.asarray(VO[sel + 1], dtype=np.int64)
        es, ee = np.asarray(EO[sel], dtype=np.int64), np.asarray(EO[sel + 1], dtype=np.int64)
    out = []
    nv_tot, ne_tot = int(V.shape[0]), int(E.shape[0])
    for k, i in enumerate(sel):
        v0, v1, e0, e1 = vs[k], ve[k], es[k], ee[k]
        if not (0 <= v0 <= v1 <= nv_tot and 0 <= e0 <= e1 <= ne_tot):
            out.append(_bad(i, "bad_count"))
            continue
        issues: list = []
        v = np.asarray(V[v0:v1], dtype=np.float64)
        e = _as_edges(np.asarray(E[e0:e1]), issues)
        stats.rows_read += 1
        out.append(Pattern(int(i), v, e, issues))
    return out


def _grouped_group(source, cfg, sel, start, stop, stats) -> List[Pattern]:
    """One dataset per pattern: read exactly the sampled records, nothing else."""
    V, E = source[cfg.vertices_key], source[cfg.edges_key]
    name = grouped_name(V, cfg)
    out = []
    for i in sel:
        g, k = name(int(i))
        try:
            v_ds, e_ds = V[g][k], E[g][k]
        except KeyError:
            out.append(_bad(i, "missing_record"))
            continue
        issues: list = []
        v = np.asarray(v_ds, dtype=np.float64)
        e = _as_edges(np.asarray(e_ds), issues)
        stats.rows_read += 1
        out.append(Pattern(int(i), v, e, issues))
    return out


def iter_patterns(source, cfg: SchemaConfig, indices: np.ndarray, chunk: int = 2048,
                  stats: Optional[ReadStats] = None) -> Iterator[Pattern]:
    """Yield Pattern objects for `indices` (sorted, unique), reading at most `chunk` sampled
    records per batch. A batch is read as one contiguous span when that span is at most
    DENSE_SPAN_FACTOR x the batch size, otherwise by point selection, so memory is bounded
    by DENSE_SPAN_FACTOR * chunk rows whatever the dataset size."""
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size and (np.any(np.diff(indices) <= 0) or indices[0] < 0):
        raise ValueError("indices must be sorted, unique and non-negative")
    total = check_schema(source, cfg)
    if indices.size and indices[-1] >= total:
        raise SchemaError(f"index {int(indices[-1])} out of range for {total} records")
    stats = stats if stats is not None else ReadStats()
    group = {"ragged": _ragged_group, "grouped": _grouped_group}.get(cfg.layout, _padded_group)
    pos = 0
    while pos < len(indices):
        end = min(pos + chunk, len(indices))
        sel = indices[pos:end]
        start, stop = int(sel[0]), int(sel[-1]) + 1
        stats.slabs += 1
        stats.rows_requested += len(sel)
        try:
            pats = group(source, cfg, sel, start, stop, stats)
        except (OSError, RuntimeError) as exc:  # corrupt HDF5 chunk: retry row by row
            log.warning("records %d-%d unreadable (%s); retrying per record", start, stop, exc)
            pats = []
            for i in sel:
                try:
                    pats.extend(group(source, cfg, np.array([i]), int(i), int(i) + 1, stats))
                except (OSError, RuntimeError):
                    stats.read_errors += 1
                    pats.append(_bad(i, "read_error"))
        yield from pats
        pos = end
