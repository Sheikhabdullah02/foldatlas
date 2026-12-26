"""Resumable pass over every record (or a contiguous range) of the real file.

  python scripts/full_run.py --h5 data/dataset.hdf5 --out runs/full
      (Ctrl+C or a crash at any time; run the same command again to resume.
       When every shard is done it writes summary.json and splits.npz.)
  python scripts/full_run.py --h5 data/dataset.hdf5 --out runs/first100k --stop 100000

Defaults match the real ETH file (grouped layout, vertex_coords / edge_lists)."""
import argparse
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from foldatlas.fullrun import finalise, run_full  # noqa: E402
from foldatlas.loader import open_h5  # noqa: E402
from foldatlas.schema import SchemaConfig  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", default="grouped", choices=["padded", "ragged", "grouped"])
    ap.add_argument("--vertices-key", default="vertex_coords")
    ap.add_argument("--edges-key", default="edge_lists")
    ap.add_argument("--group-size", type=int, default=20000)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--max-shards", type=int, help="stop after this many shards (resume later)")
    ap.add_argument("--seed", type=int, default=42, help="split seed (used by the final step)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = SchemaConfig(layout=a.layout, vertices_key=a.vertices_key, edges_key=a.edges_key, group_size=a.group_size)
    with open_h5(a.h5) as f:
        prog = run_full(f, a.out, cfg, a.shard_size, a.start, a.stop, a.max_shards)
    print(json.dumps(prog, indent=2))
    if prog["complete"]:
        s = finalise(a.out, a.seed)
        print(json.dumps({k: s[k] for k in ("records", "status_counts", "duplicate_counts",
                                            "isomorphism_classes", "processing_seconds")}, indent=2))
        prog["summary"] = s
    return prog


if __name__ == "__main__":
    main()
