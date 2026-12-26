"""O1.3/O1.4: build a validated, de-duplicated, grouped and split subset from the HDF5 file.

  python scripts/build_subset.py --h5 data/patterns.h5 --n 10000 --out runs/pilot10k
  python scripts/build_subset.py --synthetic --n 500 --out runs/synthetic   (no dataset needed)
  python scripts/build_subset.py --config runs/pilot10k/config.json --h5 data/patterns.h5 --out runs/repeat
      (re-run with a saved configuration; same config + same source file => same output_digest)"""
import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from foldatlas.pipeline import build_subset  # noqa: E402
from foldatlas.schema import SchemaConfig  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5")
    ap.add_argument("--synthetic", action="store_true", help="use generated SYNTHETIC data (not origami)")
    ap.add_argument("--synthetic-size", type=int, default=None, help="records in the synthetic source")
    ap.add_argument("--config", help="config.json from an earlier run; flags given here override it")
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render-checks", type=int)
    ap.add_argument("--fractions", type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--group-by", choices=["structure", "geometry"])
    ap.add_argument("--keep-duplicates", action="store_true", help="keep duplicates (same group) instead of dropping")
    ap.add_argument("--no-verify-isomorphism", action="store_true", help="trust WL hash alone (faster, unverified)")
    ap.add_argument("--previews", type=int)
    ap.add_argument("--layout", choices=["padded", "ragged", "grouped"])
    ap.add_argument("--group-size", type=int, help="patterns per subgroup (grouped layout)")
    ap.add_argument("--vertices-key")
    ap.add_argument("--edges-key")
    ap.add_argument("--n-vertices-key")
    ap.add_argument("--n-edges-key")
    ap.add_argument("--vertex-offsets-key")
    ap.add_argument("--edge-offsets-key")
    ap.add_argument("--max-vertices", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    c = json.loads(pathlib.Path(a.config).read_text()) if a.config else {}
    schema = dict(c.get("schema", {}))
    for k in ("layout", "vertices_key", "edges_key", "n_vertices_key", "n_edges_key",
              "vertex_offsets_key", "edge_offsets_key", "max_vertices", "group_size"):
        if getattr(a, k) is not None:
            schema[k] = getattr(a, k)

    def pick(name, default):
        v = getattr(a, name)
        return v if v is not None else c.get(name, default)

    kw = dict(n=pick("n", 10_000), seed=pick("seed", 42), chunk=pick("chunk", 2048),
              render_checks=pick("render_checks", 200), fractions=tuple(pick("fractions", (0.8, 0.1, 0.1))),
              group_by=pick("group_by", "structure"),
              drop_duplicates=not a.keep_duplicates and c.get("drop_duplicates", True),
              verify_isomorphism=not a.no_verify_isomorphism and c.get("verify_isomorphism", True),
              decimals=c.get("decimals", 6), previews=pick("previews", 20))

    synthetic = a.synthetic or (c.get("source") == "synthetic" and not a.h5)
    if synthetic:
        from foldatlas.synthetic import make_arrays
        size = a.synthetic_size or c.get("total_in_source") or max(kw["n"], 500)
        src = make_arrays(n=size, seed=kw["seed"], diag_p=0.3)
        cfg = SchemaConfig(n_vertices_key="n_vertices", n_edges_key="n_edges")
        audit = build_subset(src, a.out, cfg, source_name="synthetic", **kw)
    else:
        if not a.h5:
            ap.error("--h5 or --synthetic required")
        from foldatlas.loader import open_h5
        cfg = SchemaConfig(**schema)
        with open_h5(a.h5) as f:
            audit = build_subset(f, a.out, cfg, source_name=a.h5, **kw)
    summary = {k: audit[k] for k in ("data_kind", "sampled", "kept", "excluded_invalid", "excluded_duplicate",
                                     "duplicate_counts", "split_counts", "runtime_s", "output_digest")}
    print(json.dumps(summary, indent=2))
    print(f"Full report: {pathlib.Path(a.out) / 'audit.json'}")
    return audit


if __name__ == "__main__":
    main()
