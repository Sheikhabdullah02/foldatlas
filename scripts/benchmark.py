"""Reproducible performance benchmark on SYNTHETIC data (not the real dataset).

  python scripts/benchmark.py --records 100000 --n 2000 --out benchmarks

Measures, on a synthetic padded HDF5 file written to --out:
  * sampling cost (including a pure-index sample of 10k from 8M, which needs no data)
  * read cost and rows physically read: stage-1 full-slab reader vs current reader, per chunk size
  * per-stage cost per pattern of the full pipeline (validate, hash, grouping, features, render)
  * peak resident memory and output storage per kept pattern
  * rows the stage-1 reader would touch to sample 10k of 8M records (index arithmetic only)
Results are timings on THIS machine with SYNTHETIC grid graphs; they are not measurements
of the real 8M-pattern dataset and should not be extrapolated as such."""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from foldatlas.loader import ReadStats, iter_patterns, open_h5, sample_indices  # noqa: E402
from foldatlas.pipeline import build_subset, peak_rss_mb, software_versions  # noqa: E402
from foldatlas.schema import SchemaConfig  # noqa: E402
from foldatlas.synthetic import make_arrays, write_h5  # noqa: E402


def stage1_read(f, cfg, idx, chunk):
    """The stage-1 strategy: read the whole slab containing each group of indices."""
    V, E = f[cfg.vertices_key], f[cfg.edges_key]
    pos, rows = 0, 0
    while pos < len(idx):
        start = (int(idx[pos]) // chunk) * chunk
        end = int(np.searchsorted(idx, start + chunk))
        np.asarray(V[start:start + chunk]), np.asarray(E[start:start + chunk])
        rows += min(chunk, V.shape[0] - start)
        pos = end
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=100_000)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunks", type=int, nargs="+", default=[256, 2048, 16384])
    ap.add_argument("--out", default="benchmarks")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"DATA": "SYNTHETIC - not the real ETH dataset; timings are machine-specific",
           "software": software_versions(), "args": vars(a)}

    h5 = out / "synthetic_bench.h5"
    t = time.perf_counter()
    write_h5(h5, make_arrays(n=a.records, seed=a.seed, diag_p=0.3))
    res["write_synthetic_file_s"] = round(time.perf_counter() - t, 2)
    res["synthetic_file_bytes"] = h5.stat().st_size
    res["bytes_per_record_padded_float64"] = round(h5.stat().st_size / a.records, 1)

    t = time.perf_counter()
    idx8m = sample_indices(8_000_000, 10_000, 42)
    res["sample_10k_of_8M_indices_s"] = round(time.perf_counter() - t, 4)
    res["stage1_rows_touched_for_10k_of_8M"] = {
        str(c): int(min(len(np.unique(idx8m // c)) * c, 8_000_000)) for c in (256, 2048, 16384)}
    res["current_rows_touched_for_10k_of_8M"] = "<= 10000 per dataset when sparse (point selection)"

    cfg = SchemaConfig(n_vertices_key="n_vertices", n_edges_key="n_edges")
    idx = sample_indices(a.records, a.n, a.seed)
    reads = []
    with open_h5(str(h5)) as f:
        for c in a.chunks:
            t = time.perf_counter()
            rows_old = stage1_read(f, cfg, idx, c)
            t_old = time.perf_counter() - t
            st = ReadStats()
            t = time.perf_counter()
            n_got = sum(1 for _ in iter_patterns(f, cfg, idx, c, st))
            t_new = time.perf_counter() - t
            assert n_got == len(idx)
            reads.append({"chunk": c, "stage1_rows_read": rows_old, "stage1_s": round(t_old, 3),
                          "current_rows_read": st.rows_read, "current_s": round(t_new, 3)})
        res["read_comparison"] = reads

        t = time.perf_counter()
        audit = build_subset(f, out / "bench_run", cfg, n=a.n, seed=a.seed, chunk=2048,
                             render_checks=min(200, a.n), source_name="synthetic", previews=0)
        res["pipeline_wall_s"] = round(time.perf_counter() - t, 2)
    res["pipeline_ms_per_sampled_pattern"] = {k: round(1000 * v / audit["sampled"], 3)
                                              for k, v in audit["timing_s"].items()}
    res["render_check_ms_per_checked_pattern"] = round(
        1000 * audit["timing_s"].get("render_check", 0) / max(1, audit["render_checked"]), 2)
    run = out / "bench_run"
    res["output_bytes"] = {p.name: p.stat().st_size for p in sorted(run.iterdir())}
    res["patterns_h5_bytes_per_kept"] = round((run / "patterns.h5").stat().st_size / max(1, audit["kept"]), 1)
    res["grouping"] = audit["grouping"]
    res["peak_rss_mb"] = peak_rss_mb()
    (out / "results_synthetic.json").write_text(json.dumps(res, indent=2))
    h5.unlink()  # large scratch file; regenerate with the same seed
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
