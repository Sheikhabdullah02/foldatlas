"""End-to-end subset build, streaming:

    sample -> read in slabs -> validate -> (render check) -> duplicate detection
           -> verified structural grouping -> features -> write geometry incrementally
    then: leakage-safe split -> reports -> previews

Memory: pattern geometry is appended to patterns.h5 in batches and never accumulated;
per-record reports are streamed to CSV. What stays in RAM is O(kept) small items
(hash keys, group ids, one feature row per kept pattern) plus one graph per isomorphism
class. Every sampling decision and exclusion is recorded with the original index."""
import csv
import hashlib
import json
import logging
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import __version__
from .features import FEATURE_NAMES, feature_schema, vector
from .graph import StructuralGrouper, exact_hash, raw_hash, rigid_hash, structural_hash
from .loader import Pattern, ReadStats, iter_patterns, sample_indices, total_records
from .schema import SchemaConfig
from .splits import SPLITS, assign_splits, split_report
from .validate import CODES, ERRORS, is_excluded, render_check, validate_pattern

log = logging.getLogger(__name__)
LICENCE = ("Origami Crease Pattern Dataset, N. Hochuli & T. Stankovic, ETH Zurich (2025), "
           "doi:10.3929/ethz-b-000743348, CC BY 4.0 - cite when using the data")


NEAR_DECIMALS = 3  # near-duplicate key: rigid geometry agrees to ~1e-3 of the pattern size

def peak_rss_mb() -> Optional[float]:
    """Peak resident memory of this process in MB (Windows and POSIX); None if unavailable."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return round(c.PeakWorkingSetSize / 2 ** 20, 1)
            return None
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 2 ** 20 if sys.platform == "darwin" else r / 1024, 1)
    except Exception:  # memory reporting is informational only
        return None


def software_versions() -> Dict[str, str]:
    import h5py
    import matplotlib
    import networkx
    return {"origami": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "h5py": h5py.__version__, "matplotlib": matplotlib.__version__, "networkx": networkx.__version__,
            "platform": platform.platform()}


class _GeometryWriter:
    """Append-only ragged storage: flat vertices/edges + offsets, flushed in batches."""

    def __init__(self, path: Path, batch: int):
        import h5py
        self.f = h5py.File(path, "w")
        self.batch = batch
        self.buf: List[Pattern] = []
        self.nv = self.ne = self.n = 0
        mk = self.f.create_dataset
        mk("vertices", (0, 2), maxshape=(None, 2), dtype="f8", chunks=(4096, 2))
        mk("edges", (0, 2), maxshape=(None, 2), dtype="i4", chunks=(4096, 2))
        mk("source_index", (0,), maxshape=(None,), dtype="i8", chunks=(4096,))
        mk("vertex_offsets", (1,), maxshape=(None,), dtype="i8", chunks=(4096,))
        mk("edge_offsets", (1,), maxshape=(None,), dtype="i8", chunks=(4096,))
        self.f.attrs["layout"] = "ragged; pattern i = vertices[vo[i]:vo[i+1]], edges[eo[i]:eo[i+1]] (local indices)"
        self.f.attrs["licence"] = LICENCE

    def add(self, p: Pattern) -> None:
        self.buf.append(p)
        if len(self.buf) >= self.batch:
            self.flush()

    @staticmethod
    def _append(ds, arr):
        n0 = ds.shape[0]
        ds.resize(n0 + len(arr), axis=0)
        ds[n0:] = arr

    def flush(self) -> None:
        if not self.buf:
            return
        v = np.concatenate([p.vertices for p in self.buf])
        e = np.concatenate([p.edges for p in self.buf]).astype(np.int32)
        vo = self.nv + np.cumsum([len(p.vertices) for p in self.buf])
        eo = self.ne + np.cumsum([len(p.edges) for p in self.buf])
        self._append(self.f["vertices"], v)
        self._append(self.f["edges"], e)
        self._append(self.f["source_index"], np.array([p.idx for p in self.buf], dtype=np.int64))
        self._append(self.f["vertex_offsets"], vo)
        self._append(self.f["edge_offsets"], eo)
        self.nv, self.ne, self.n = int(vo[-1]), int(eo[-1]), self.n + len(self.buf)
        self.buf.clear()

    def close(self) -> None:
        self.flush()
        self.f.close()


def _source_info(source, source_name: str) -> dict:
    info = {"name": source_name, "type": type(source).__name__}
    fn = getattr(source, "filename", None)
    if fn:
        p = Path(fn)
        st = p.stat()
        info.update(path=str(p), size_bytes=st.st_size, mtime=st.st_mtime)
    return info


def build_subset(source, out_dir, cfg: SchemaConfig = SchemaConfig(), n: int = 10_000, seed: int = 42,
                 chunk: int = 2048, render_checks: int = 200, source_name: str = "unknown",
                 fractions: Sequence[float] = (0.8, 0.1, 0.1), group_by: str = "structure",
                 drop_duplicates: bool = True, verify_isomorphism: bool = True, decimals: int = 6,
                 previews: int = 20) -> dict:
    """Build a validated, de-duplicated, grouped and split subset of `source` in `out_dir`.
    Returns the audit dict (also written to audit.json)."""
    if group_by not in ("structure", "geometry"):
        raise ValueError("group_by must be 'structure' or 'geometry'")
    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    total = total_records(source, cfg)
    t = time.perf_counter()
    idx = sample_indices(total, n, seed)
    timing = Counter({"sampling": time.perf_counter() - t})
    np.save(out / "sample_indices.npy", idx)
    config = {"n": n, "seed": seed, "chunk": chunk, "render_checks": render_checks, "fractions": list(fractions),
              "group_by": group_by, "drop_duplicates": drop_duplicates, "verify_isomorphism": verify_isomorphism,
              "decimals": decimals, "previews": previews, "schema": cfg.as_dict(), "source": source_name,
              "total_in_source": total}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    writer = _GeometryWriter(out / "patterns.h5", batch=max(256, chunk))
    grouper = StructuralGrouper(verify=verify_isomorphism)
    stats = ReadStats()
    seen_raw: Dict[str, int] = {}
    seen_norm: Dict[str, int] = {}
    seen_rigid: Dict[str, int] = {}
    seen_near: Dict[str, int] = {}
    class_first: Dict[str, int] = {}
    kept_idx: List[int] = []
    kept_hash: List[Tuple[str, ...]] = []  # raw, norm, wl, rigid, near
    kept_group: List[str] = []
    feats: List[np.ndarray] = []
    issue_counts: Counter = Counter()
    dup_counts: Counter = Counter()
    status_counts: Counter = Counter()
    dup_examples: List[Tuple[Pattern, int, str]] = []
    excluded_examples: List[Tuple[Pattern, str]] = []
    rendered = render_failed = 0

    fv = open(out / "validation.csv", "w", newline="")
    fx = open(out / "exclusions.csv", "w", newline="")
    fd = open(out / "duplicates.csv", "w", newline="")
    wv, wx, wd = csv.writer(fv), csv.writer(fx), csv.writer(fd)
    wv.writerow(["source_index", "status", "errors", "warnings"])
    wx.writerow(["source_index", "reason"])
    wd.writerow(["source_index", "related_to", "type", "action"])
    try:
        it = iter_patterns(source, cfg, idx, chunk, stats)
        while True:
            t = time.perf_counter()
            p = next(it, None)
            timing["read"] += time.perf_counter() - t
            if p is None:
                break
            t = time.perf_counter()
            issues = validate_pattern(p, cfg.max_vertices)
            timing["validate"] += time.perf_counter() - t
            if not is_excluded(issues) and rendered < render_checks:
                t = time.perf_counter()
                rendered += 1
                if not render_check(p):
                    render_failed += 1
                    issues.append("render_failed")
                timing["render_check"] += time.perf_counter() - t
            issue_counts.update(issues)
            errs = [c for c in issues if c in ERRORS]
            warns = [c for c in issues if c not in ERRORS]
            if errs:
                status_counts["excluded_invalid"] += 1
                wv.writerow([p.idx, "excluded_invalid", ";".join(errs), ";".join(warns)])
                wx.writerow([p.idx, ";".join(issues)])
                if len(excluded_examples) < 10:
                    excluded_examples.append((p, errs[0]))
                continue

            t = time.perf_counter()
            rh, nh = raw_hash(p), exact_hash(p, decimals)
            gh, ch = rigid_hash(p, decimals), rigid_hash(p, NEAR_DECIMALS)
            dup_of, dtype = None, None
            if rh in seen_raw:
                dup_of, dtype = seen_raw[rh], "exact_geometric"
            elif nh in seen_norm:
                dup_of, dtype = seen_norm[nh], "translation_scale_geometric"
            elif gh in seen_rigid:
                dup_of, dtype = seen_rigid[gh], "rotation_reflection_geometric"
            timing["hash"] += time.perf_counter() - t
            if dup_of is None and ch in seen_near:  # near-identical geometry: flagged, kept, same group
                dup_counts["near_geometric"] += 1
                wd.writerow([p.idx, seen_near[ch], "near_geometric", "kept_same_group"])
            if dup_of is not None:
                dup_counts[dtype] += 1
                if len(dup_examples) < 6:
                    dup_examples.append((p, dup_of, dtype))
                if drop_duplicates:
                    status_counts["excluded_duplicate"] += 1
                    wd.writerow([p.idx, dup_of, dtype, "excluded"])
                    wv.writerow([p.idx, "excluded_duplicate", "", ";".join(warns)])
                    wx.writerow([p.idx, f"{dtype}_duplicate_of:{dup_of}"])
                    continue
                wd.writerow([p.idx, dup_of, dtype, "kept_same_group"])
            seen_raw.setdefault(rh, p.idx)
            seen_norm.setdefault(nh, p.idx)
            seen_rigid.setdefault(gh, p.idx)
            seen_near.setdefault(ch, p.idx)

            t = time.perf_counter()
            wl = structural_hash(p)
            wl, cid, gstatus = grouper.assign(p, wl)
            timing["structural_grouping"] += time.perf_counter() - t
            if gstatus == "match" and dup_of is None:
                dup_counts["structural_equivalent"] += 1
                wd.writerow([p.idx, class_first[cid], "structural_equivalent", "kept_same_group"])
            elif gstatus == "wl_collision":
                dup_counts["wl_hash_shared_not_isomorphic"] += 1
                wd.writerow([p.idx, "", "wl_hash_shared_not_isomorphic", "kept_separate_group"])
            class_first.setdefault(cid, p.idx)
            group = cid if group_by == "structure" else ch  # near-duplicates share a geometry group

            t = time.perf_counter()
            feats.append(vector(p))
            timing["features"] += time.perf_counter() - t
            t = time.perf_counter()
            writer.add(p)
            timing["write"] += time.perf_counter() - t
            kept_idx.append(p.idx)
            kept_hash.append((rh, nh, wl, gh, ch))
            kept_group.append(group)
            status_counts["kept"] += 1
            wv.writerow([p.idx, "kept", "", ";".join(warns)])
    finally:
        t = time.perf_counter()
        writer.close()
        timing["write"] += time.perf_counter() - t
        for fh in (fv, fx, fd):
            fh.close()

    t = time.perf_counter()
    split = assign_splits(kept_group, seed, tuple(fractions))
    report = split_report(kept_group, split, tuple(fractions))
    # independent leakage check on the geometric keys as well as the group ids
    for k, name in ((0, "raw_hash"), (1, "exact_hash"), (3, "rigid_hash"), (4, "near_hash")):
        where = defaultdict(set)
        for h, s in zip(kept_hash, split):
            where[h[k]].add(s)
        report[f"{name}_in_multiple_splits"] = sum(len(s) > 1 for s in where.values())
    timing["split"] += time.perf_counter() - t

    X = np.array(feats, dtype=np.float64).reshape(len(feats), len(FEATURE_NAMES))
    np.savez_compressed(
        out / "subset.npz",
        idx=np.array(kept_idx, dtype=np.int64),
        raw_hash=np.array([h[0] for h in kept_hash], dtype="<U32"),
        exact_hash=np.array([h[1] for h in kept_hash], dtype="<U32"),
        wl_hash=np.array([h[2] for h in kept_hash], dtype="<U16"),
        rigid_hash=np.array([h[3] for h in kept_hash], dtype="<U32"),
        near_hash=np.array([h[4] for h in kept_hash], dtype="<U32"),
        group=np.array(kept_group, dtype="<U40"), split=split)
    np.savez_compressed(out / "features.npz", X=X, names=np.array(FEATURE_NAMES),
                        idx=np.array(kept_idx, dtype=np.int64), split=split)
    (out / "features_schema.json").write_text(json.dumps(feature_schema(), indent=2))
    with open(out / "features_preview.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_index", "split"] + FEATURE_NAMES)
        for i in range(min(100, len(X))):
            w.writerow([kept_idx[i], split[i]] + [f"{x:.6g}" for x in X[i]])

    nv = np.diff(np.asarray(_offsets(out / "patterns.h5")[0]))
    audit = {
        "data_kind": "SYNTHETIC" if source_name == "synthetic" else "source file (see source)",
        "source": source_name, "source_info": _source_info(source, source_name),
        "schema": cfg.as_dict(), "seed": seed, "chunk": chunk, "config": config,
        "total_in_source": total, "sampled": int(len(idx)), "kept": len(kept_idx),
        "excluded": status_counts["excluded_invalid"] + status_counts["excluded_duplicate"],
        "excluded_invalid": status_counts["excluded_invalid"],
        "excluded_duplicate": status_counts["excluded_duplicate"],
        "exact_duplicates": (dup_counts["exact_geometric"] + dup_counts["translation_scale_geometric"]
                             + dup_counts["rotation_reflection_geometric"]),
        "duplicate_counts": dict(dup_counts),
        "issue_counts": dict(sorted(issue_counts.items())),
        "issue_severity": {c: CODES[c][0] for c in issue_counts},
        "render_checked": rendered, "render_failed": render_failed,
        "render_check_note": f"matplotlib render verified for the first {rendered} otherwise-valid patterns; "
                             "all patterns get the cheap geometric renderability checks",
        "split_counts": report["samples"], "structural_groups_per_split": report["groups"],
        "split_report": report,
        "grouping": {"group_by": group_by, "verified_isomorphism": verify_isomorphism,
                     "isomorphism_classes": grouper.n_classes, "vf2_calls": grouper.vf2_calls,
                     "wl_collisions_resolved": grouper.wl_collisions},
        "n_vertices": ({"min": int(nv.min()), "max": int(nv.max()), "mean": float(nv.mean())} if len(nv) else {}),
        "io": {"rows_requested": stats.rows_requested, "rows_read": stats.rows_read,
               "slabs": stats.slabs, "read_errors": stats.read_errors},
        "timing_s": {k: round(v, 4) for k, v in sorted(timing.items())},
        "peak_rss_mb": peak_rss_mb(),
        "software": software_versions(),
        "licence": LICENCE,
    }
    t = time.perf_counter()
    if previews:
        _write_previews(out, previews, dup_examples, excluded_examples)
    audit["timing_s"]["previews"] = round(time.perf_counter() - t, 4)
    audit["runtime_s"] = round(time.perf_counter() - t_start, 2)
    audit["output_digest"] = output_digest(out)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    log.info("kept %d / %d sampled (%d invalid, %d duplicates)", audit["kept"], audit["sampled"],
             audit["excluded_invalid"], audit["excluded_duplicate"])
    return audit


def _offsets(h5_path: Path):
    import h5py
    with h5py.File(h5_path, "r") as f:
        return f["vertex_offsets"][:], f["edge_offsets"][:]


def output_digest(out: Path) -> str:
    """SHA-256 over the deterministic outputs (data arrays, not timings): equal digests
    mean two runs produced identical results."""
    h = hashlib.sha256()
    with np.load(out / "subset.npz") as z:
        for k in sorted(z.files):
            h.update(k.encode() + z[k].tobytes())
    with np.load(out / "features.npz") as z:
        h.update(z["X"].tobytes())
    import h5py
    with h5py.File(out / "patterns.h5", "r") as f:
        for k in sorted(f.keys()):
            h.update(k.encode() + f[k][:].tobytes())
    for name in ("validation.csv", "duplicates.csv"):
        h.update((out / name).read_bytes())
    return h.hexdigest()


def load_patterns(run_dir, positions: Optional[Sequence[int]] = None) -> List[Pattern]:
    """Read kept patterns back from <run_dir>/patterns.h5 (all, or the given row positions)."""
    import h5py
    run_dir = Path(run_dir)
    if run_dir.suffix:  # a file inside the run dir was given
        run_dir = run_dir.parent
    with h5py.File(run_dir / "patterns.h5", "r") as f:
        vo, eo, src = f["vertex_offsets"][:], f["edge_offsets"][:], f["source_index"][:]
        V, E = f["vertices"], f["edges"]
        rows = range(len(src)) if positions is None else positions
        return [Pattern(int(src[i]), V[vo[i]:vo[i + 1]], E[eo[i]:eo[i + 1]].astype(np.int64)) for i in rows]


def load_subset(path) -> List[Tuple[Pattern, str]]:
    """Reload a run as a list of (Pattern, split_label). `path` is subset.npz or the run dir."""
    path = Path(path)
    npz = path if path.suffix == ".npz" else path / "subset.npz"
    with np.load(npz, allow_pickle=False) as z:
        splits = [str(s) for s in z["split"]]
    return list(zip(load_patterns(npz.parent), splits))


def _write_previews(out: Path, k: int, dup_examples, excluded_examples) -> None:
    from .render import save_comparison, save_grid
    pats = load_patterns(out, range(min(k, _count(out))))
    if pats:
        save_grid(pats, out / "preview.png", title=f"First {len(pats)} kept patterns")
        save_grid(pats, out / "preview_degree.png", title="Vertex degree", mode="degree")
        save_grid(pats, out / "preview_edge_length.png", title="Crease length (normalised)", mode="edge_length")
        save_grid(pats, out / "preview_component.png", title="Connected components", mode="component")
    if dup_examples:
        src = {p.idx: i for i, p in enumerate(load_patterns(out))}
        pairs, labels = [], []
        for p, orig, kind in dup_examples:
            if orig in src:
                pairs.append((load_patterns(out, [src[orig]])[0], p))
                labels += [f"#{orig} (kept)", f"#{p.idx} " + {"exact_geometric": "exact dup", "translation_scale_geometric": "transl./scale dup"}.get(kind, "rot./mirror dup")]
        if pairs:
            save_comparison(pairs, out / "duplicates.png", title="Detected duplicates (normalised view)", labels=labels)
    if excluded_examples:
        save_grid([p for p, _ in excluded_examples], out / "excluded.png", title="Excluded records",
                  labels=[f"#{p.idx} {c}" for p, c in excluded_examples])


def _count(out: Path) -> int:
    import h5py
    with h5py.File(out / "patterns.h5", "r") as f:
        return int(f["source_index"].shape[0])
