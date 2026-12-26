"""Resumable, disk-backed pass over every record of the source (or a contiguous range).

Same per-record logic as pipeline.build_subset (validate -> duplicate chain -> verified
structural grouping -> features), but nothing grows in RAM with the number of records:

* hash keys and isomorphism-class representatives live in ``<out>/state.sqlite``;
* each shard of `shard_size` consecutive records writes ``shards/shard_<id>.npz``;
* a shard counts as done only when its npz is on disk AND its state is committed in the
  same sqlite transaction as its ``done`` row, so a crash or Ctrl+C redoes at most one shard.

Re-running the same command resumes. ``finalise`` then assigns leakage-safe splits over all
shards and writes ``summary.json`` + ``splits.npz``. No pattern geometry is copied: the source
file already holds it. Pattern ordering is the source order, so class ids and splits equal
those of build_subset run with n = all records."""
import json
import logging
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .features import FEATURE_NAMES, vector
from .graph import StructuralGrouper, exact_hash, raw_hash, rigid_hash, structural_hash, to_networkx
from .loader import Pattern, iter_patterns, total_records
from .pipeline import LICENCE, NEAR_DECIMALS, peak_rss_mb, software_versions
from .schema import SchemaConfig
from .splits import assign_splits, split_report
from .validate import ERRORS, validate_pattern

log = logging.getLogger(__name__)
KINDS = ("exact_geometric", "translation_scale_geometric", "rotation_reflection_geometric", "near_geometric")
STATUS = ("kept", "excluded_invalid", "excluded_duplicate")


class _DiskGrouper(StructuralGrouper):
    """StructuralGrouper whose class representatives are edge lists in sqlite."""

    def __init__(self, db: sqlite3.Connection, verify: bool = True):
        super().__init__(verify)
        self.db = db

    def _get(self, wl):
        rows = self.db.execute("SELECT cid, n, edges FROM reps WHERE wl=? ORDER BY k", (wl,)).fetchall()
        return [(cid, to_networkx(Pattern(-1, np.zeros((n, 2)), np.frombuffer(e, np.int64).reshape(-1, 2))))
                for cid, n, e in rows]

    def _add(self, wl, cid, p, g=None):
        k = int(cid.rsplit("-", 1)[1])
        self.db.execute("INSERT INTO reps VALUES (?,?,?,?,?)",
                        (wl, k, cid, len(p.vertices), np.ascontiguousarray(p.edges, np.int64).tobytes()))


def _open(out: Path, config: dict) -> sqlite3.Connection:
    db = sqlite3.connect(out / "state.sqlite", isolation_level=None)
    db.executescript("""
        PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS seen (kind INT, key BLOB, first INT, PRIMARY KEY (kind, key)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS reps (wl TEXT, k INT, cid TEXT, n INT, edges BLOB, PRIMARY KEY (wl, k)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS done (shard INT PRIMARY KEY, records INT, seconds REAL);
        CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);""")
    row = db.execute("SELECT v FROM meta WHERE k='config'").fetchone()
    if row is None:
        db.execute("INSERT INTO meta VALUES ('config', ?)", (json.dumps(config, sort_keys=True),))
    elif json.loads(row[0]) != json.loads(json.dumps(config, sort_keys=True)):
        raise ValueError(f"{out} holds a run with different settings; use a new --out or the same settings")
    return db


def run_full(source, out_dir, cfg: SchemaConfig, shard_size: int = 20_000, start: int = 0,
             stop: Optional[int] = None, max_shards: Optional[int] = None, decimals: int = 6,
             verify_isomorphism: bool = True, chunk: int = 2048) -> dict:
    """Process records [start, stop) in shards; skip shards already done. Returns progress."""
    total = total_records(source, cfg)
    stop = total if stop is None else min(stop, total)
    if start % shard_size or not 0 <= start < stop:
        raise ValueError("start must be a multiple of shard_size and below stop")
    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    config = {"schema": cfg.as_dict(), "shard_size": shard_size, "start": start, "stop": stop,
              "decimals": decimals, "verify_isomorphism": verify_isomorphism, "total_in_source": total}
    db = _open(out, config)
    grouper = _DiskGrouper(db, verify_isomorphism)
    done = {r[0] for r in db.execute("SELECT shard FROM done")}
    ran = 0
    for a in range(start, stop, shard_size):
        sid = a // shard_size
        if sid in done:
            continue
        if max_shards is not None and ran >= max_shards:
            break
        t0 = time.perf_counter()
        b = min(a + shard_size, stop)
        rec = {k: [] for k in ("idx", "status", "issues", "dup_of", "dup_type", "group", "gstatus", "X")}
        db.execute("BEGIN")
        try:
            for p in iter_patterns(source, cfg, np.arange(a, b, dtype=np.int64), chunk):
                _one(p, cfg, decimals, db, grouper, rec)
            np.savez_compressed(out / "shards" / f"tmp_{sid:05d}.npz",
                                idx=np.array(rec["idx"], np.int64), status=np.array(rec["status"], np.int8),
                                issues=np.array(rec["issues"], dtype=str), dup_of=np.array(rec["dup_of"], np.int64),
                                dup_type=np.array(rec["dup_type"], np.int8), group=np.array(rec["group"], dtype=str),
                                gstatus=np.array(rec["gstatus"], np.int8),
                                X=np.array(rec["X"], np.float32).reshape(-1, len(FEATURE_NAMES)))
            os.replace(out / "shards" / f"tmp_{sid:05d}.npz", out / "shards" / f"shard_{sid:05d}.npz")
            db.execute("INSERT INTO done VALUES (?,?,?)", (sid, b - a, time.perf_counter() - t0))
            db.execute("COMMIT")
        except BaseException:  # incl. KeyboardInterrupt: state goes back to the last finished shard
            db.execute("ROLLBACK")
            raise
        ran += 1
        log.info("shard %d (%d-%d) done in %.1fs", sid, a, b, time.perf_counter() - t0)
    n_done = db.execute("SELECT COUNT(*), COALESCE(SUM(records),0), COALESCE(SUM(seconds),0) FROM done").fetchone()
    db.close()
    n_shards = -(-(stop - start) // shard_size)
    return {"shards_done": n_done[0], "shards_total": n_shards, "records_done": n_done[1],
            "seconds_total": round(n_done[2], 1), "complete": n_done[0] == n_shards}


def _first(db, kind: int, key: bytes):
    r = db.execute("SELECT first FROM seen WHERE kind=? AND key=?", (kind, key)).fetchone()
    return None if r is None else r[0]


def _one(p: Pattern, cfg, decimals, db, grouper, rec) -> None:
    issues = validate_pattern(p, cfg.max_vertices)  # render check skipped: ~60 ms/pattern, see report
    rec["idx"].append(p.idx)
    rec["issues"].append(";".join(issues))
    if any(c in ERRORS for c in issues):
        rec["status"].append(1)
        rec["dup_of"].append(-1), rec["dup_type"].append(-1), rec["group"].append(""), rec["gstatus"].append(-1)
        return
    keys = [bytes.fromhex(h) for h in (raw_hash(p), exact_hash(p, decimals), rigid_hash(p, decimals),
                                       rigid_hash(p, NEAR_DECIMALS))]
    dup_of = dtype = None
    for kind in range(4):
        dup_of = _first(db, kind, keys[kind])
        if dup_of is not None:
            dtype = kind
            break
    rec["dup_of"].append(-1 if dup_of is None else dup_of)
    rec["dup_type"].append(-1 if dtype is None else dtype)
    if dtype is not None and dtype < 3:  # geometric duplicate: dropped, as in build_subset
        rec["status"].append(2)
        rec["group"].append(""), rec["gstatus"].append(-1)
        return
    db.executemany("INSERT OR IGNORE INTO seen VALUES (?,?,?)", [(k, key, p.idx) for k, key in enumerate(keys)])
    _, cid, gstatus = grouper.assign(p, structural_hash(p))
    rec["status"].append(0)
    rec["group"].append(cid)
    rec["gstatus"].append(("new", "match", "wl_collision").index(gstatus))
    rec["X"].append(vector(p))


def load_shards(out_dir) -> dict:
    """Concatenate all finished shards (in record order)."""
    files = sorted((Path(out_dir) / "shards").glob("shard_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def finalise(out_dir, seed: int = 42, fractions: Sequence[float] = (0.8, 0.1, 0.1)) -> dict:
    """Leakage-safe split over every kept record of a finished run; writes summary.json, splits.npz."""
    out = Path(out_dir)
    db = sqlite3.connect(out / "state.sqlite")
    config = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
    seconds = db.execute("SELECT COALESCE(SUM(seconds),0) FROM done").fetchone()[0]
    db.close()
    s = load_shards(out)
    kept = s["status"] == 0
    # shortcut: groups are held as Python strings (~1-2 GB at 8M); move to integer ids if RAM is short
    groups = s["group"][kept].tolist()
    split = assign_splits(groups, seed, tuple(fractions))
    report = split_report(groups, split, tuple(fractions))
    np.savez_compressed(out / "splits.npz", idx=s["idx"][kept], group=s["group"][kept], split=split)
    issues = Counter(c for row in s["issues"] for c in row.split(";") if c)
    dt = s["dup_type"]
    summary = {
        "data_kind": "source file (see config)", "config": config, "seed": seed,
        "records": int(len(s["idx"])), "status_counts": {STATUS[i]: int((s["status"] == i).sum()) for i in range(3)},
        "duplicate_counts": {KINDS[i]: int((dt == i).sum()) for i in range(4)},
        "issue_counts": dict(sorted(issues.items())),
        "isomorphism_classes": len(set(groups)),
        "wl_collisions_resolved": int((s["gstatus"] == 2).sum()),
        "split_report": report, "processing_seconds": round(seconds, 1),
        "peak_rss_mb_finalise": peak_rss_mb(), "software": software_versions(), "licence": LICENCE,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
