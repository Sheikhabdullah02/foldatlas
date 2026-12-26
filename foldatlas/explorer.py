"""Local web explorer for pipeline runs. Start with `python -m foldatlas.explorer --open`.

Standard-library HTTP server on 127.0.0.1 over the real run outputs (audit.json, subset.npz,
patterns.h5, features.npz, validation/exclusion/duplicate CSVs, preview PNGs). It also lets the
user point at an HDF5 file, check its schema and build a new sample run in the background.

Colour modes encode only geometry/graph quantities (degree, connected component, crease length),
the same ones as render.py. The dataset has no mountain/valley labels, so none are ever shown.
"""
from __future__ import annotations

import argparse
import csv
import http.server
import json
import logging
import re
import socketserver
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from .pipeline import build_subset, load_patterns
from .schema import SchemaConfig, SchemaError, check_schema
from .validate import CODES, _components

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name("explorer_page.html")
SETTINGS = ROOT / "runs" / "explorer_settings.json"
RUN_PARENTS = ("runs", "demo")
MAX_BODY = 10_000
PAGE_LIMIT = 60
PRESETS = {  # HDF5 layouts the build form offers
    "eth_grouped": dict(vertices_key="vertex_coords", edges_key="edge_lists", layout="grouped"),
    "padded": dict(vertices_key="vertices", edges_key="edges", layout="padded"),
}
log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _csv(path: Path) -> list:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class Run:
    """One run directory, loaded lazily and cached."""

    def __init__(self, run_id: str, path: Path):
        self.id, self.path = run_id, path
        self.audit = json.loads((path / "audit.json").read_text(encoding="utf-8"))
        with np.load(path / "subset.npz", allow_pickle=False) as z:
            self.idx, self.split, self.group = z["idx"], z["split"].astype(str), z["group"].astype(str)
        self._features = None
        self._validation = None
        self._duplicates = None

    @property
    def synthetic(self) -> bool:
        return str(self.audit.get("data_kind", "")).upper().startswith("SYNTH") or self.audit.get("source") == "synthetic"

    def features(self):
        if self._features is None:
            with np.load(self.path / "features.npz", allow_pickle=False) as z:
                self._features = (z["X"], [str(n) for n in z["names"]], {int(i): r for r, i in enumerate(z["idx"])})
            schema = self.path / "features_schema.json"
            self._feature_doc = {d["name"]: d for d in json.loads(schema.read_text(encoding="utf-8"))} if schema.exists() else {}
        return self._features

    def validation(self) -> Dict[int, dict]:
        if self._validation is None:
            self._validation = {int(r["source_index"]): r for r in _csv(self.path / "validation.csv")}
        return self._validation

    def duplicates(self) -> list:
        if self._duplicates is None:
            self._duplicates = _csv(self.path / "duplicates.csv")
        return self._duplicates

    def summary(self) -> dict:
        a = self.audit
        exclusions = _csv(self.path / "exclusions.csv")
        reasons: Dict[str, int] = {}
        for r in exclusions:
            key = r["reason"].split(":")[0].replace(";", " + ")  # "..._of:123" -> one row per kind
            reasons[key] = reasons.get(key, 0) + 1
        issues = [{"code": c, "count": n, "severity": CODES.get(c, ("?", ""))[0], "meaning": CODES.get(c, ("", "unknown code"))[1]}
                  for c, n in sorted(a.get("issue_counts", {}).items(), key=lambda kv: -kv[1])]
        images = sorted(p.name for p in self.path.glob("*.png"))
        return {"id": self.id, "synthetic": self.synthetic, "data_kind": a.get("data_kind"), "source": a.get("source"),
                "total_in_source": a.get("total_in_source"), "sampled": a.get("sampled"), "kept": a.get("kept"),
                "excluded": a.get("excluded"), "excluded_invalid": a.get("excluded_invalid"),
                "excluded_duplicate": a.get("excluded_duplicate"), "duplicate_counts": a.get("duplicate_counts", {}),
                "issues": issues, "exclusion_reasons": reasons, "exclusions": exclusions[:200],
                "exclusions_total": len(exclusions), "split_counts": a.get("split_counts", {}),
                "groups_per_split": a.get("structural_groups_per_split", {}), "split_report": a.get("split_report", {}),
                "grouping": a.get("grouping", {}), "n_vertices": a.get("n_vertices", {}), "seed": a.get("seed"),
                "runtime_s": a.get("runtime_s"), "render_checked": a.get("render_checked"),
                "render_failed": a.get("render_failed"), "licence": a.get("licence"), "images": images,
                "output_digest": a.get("output_digest")}

    def positions(self, split: str) -> np.ndarray:
        return np.arange(len(self.idx)) if split in ("", "all") else np.flatnonzero(self.split == split)


def geometry(p) -> dict:
    """Pattern geometry plus the render.py colour-mode quantities."""
    v, e = np.asarray(p.vertices, dtype=float), np.asarray(p.edges, dtype=np.int64)
    ok = v.ndim == 2 and len(v) and e.ndim == 2 and len(e) and np.all(np.isfinite(v)) and e.min() >= 0 and e.max() < len(v)
    if not ok:
        return {"idx": int(p.idx), "drawable": False}
    deg = np.bincount(e.ravel(), minlength=len(v))
    comp = _components(len(v), e)
    _, cid = np.unique(comp[e[:, 0]], return_inverse=True)
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    return {"idx": int(p.idx), "drawable": True, "vertices": np.round(v, 6).tolist(), "edges": e.tolist(),
            "degree": deg.tolist(), "component": cid.tolist(), "n_components": int(cid.max() + 1),
            "length": np.round(length / length.max() if length.max() > 0 else length, 4).tolist()}


class Explorer:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.runs: Dict[str, Run] = {}
        self.job: dict = {"state": "idle"}
        self.lock = threading.Lock()

    # ---- runs
    def list_runs(self) -> list:
        out = []
        for parent in RUN_PARENTS:
            for audit in sorted((self.root / parent).glob("*/audit.json")):
                if not (audit.parent / "subset.npz").exists():
                    continue
                try:
                    a = json.loads(audit.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                synthetic = str(a.get("data_kind", "")).upper().startswith("SYNTH") or a.get("source") == "synthetic"
                out.append({"id": f"{parent}/{audit.parent.name}", "synthetic": synthetic, "kept": a.get("kept"),
                            "sampled": a.get("sampled"), "source": a.get("source"), "mtime": audit.stat().st_mtime})
        out.sort(key=lambda r: (r["synthetic"], -r["mtime"]))  # real data first, newest first
        return out

    def run(self, run_id: str) -> Run:
        if not re.fullmatch(r"(runs|demo)/[A-Za-z0-9_.\-]+", run_id or ""):
            raise ApiError(400, "Unknown run.")
        path = self.root / run_id
        if not (path / "audit.json").exists() or not (path / "subset.npz").exists():
            raise ApiError(404, f"Run {run_id} has no audit.json and subset.npz.")
        cached = self.runs.get(run_id)
        if cached is None or cached.audit.get("output_digest") != json.loads((path / "audit.json").read_text(encoding="utf-8")).get("output_digest"):
            cached = self.runs[run_id] = Run(run_id, path)
        return cached

    def patterns(self, run_id: str, split: str, offset: int, limit: int) -> dict:
        r = self.run(run_id)
        if split not in ("", "all", *np.unique(r.split).tolist()):
            raise ApiError(400, f"Unknown split '{split}'.")
        pos = r.positions(split)
        limit = max(1, min(limit, PAGE_LIMIT))
        page = pos[max(0, offset):max(0, offset) + limit]
        items = [dict(geometry(p), pos=int(i), split=str(r.split[i]), group=str(r.group[i]))
                 for i, p in zip(page, load_patterns(r.path, [int(i) for i in page]))]
        return {"total": int(len(pos)), "offset": offset, "items": items}

    def pattern(self, run_id: str, pos: int) -> dict:
        r = self.run(run_id)
        if not 0 <= pos < len(r.idx):
            raise ApiError(404, "No pattern at that position.")
        p = load_patterns(r.path, [pos])[0]
        X, names, row = r.features()
        doc = getattr(r, "_feature_doc", {})
        i = int(r.idx[pos])
        feats = [{"name": n, "value": float(X[row[i], k]), "definition": doc.get(n, {}).get("definition", "")}
                 for k, n in enumerate(names)] if i in row else []
        val = r.validation().get(i, {})
        dups = [d for d in r.duplicates() if d.get("source_index") == str(i) or d.get("related_to") == str(i)][:50]
        group_size = int(np.count_nonzero(r.group == r.group[pos]))
        return dict(geometry(p), pos=pos, split=str(r.split[pos]), group=str(r.group[pos]), group_size=group_size,
                    features=feats, status=val.get("status", ""), errors=[c for c in val.get("errors", "").split(";") if c],
                    warnings=[c for c in val.get("warnings", "").split(";") if c], duplicates=dups)

    def image(self, run_id: str, name: str) -> bytes:
        r = self.run(run_id)
        if not re.fullmatch(r"[A-Za-z0-9_\-]+\.png", name or "") or not (r.path / name).is_file():
            raise ApiError(404, "No such image.")
        return (r.path / name).read_bytes()

    # ---- settings and building from an HDF5 file
    def settings(self) -> dict:
        try:
            return json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            default = self.root / "data" / "dataset.hdf5"
            return {"h5_path": str(default) if default.exists() else "", "preset": "eth_grouped"}

    def save_settings(self, body: dict) -> dict:
        path, preset = body.get("h5_path"), body.get("preset", "eth_grouped")
        if not isinstance(path, str) or preset not in PRESETS:
            raise ApiError(400, "Send 'h5_path' (text) and a known 'preset'.")
        s = {"h5_path": path.strip().strip('"'), "preset": preset}
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(s, indent=2), encoding="utf-8")
        return s

    def check(self, path: str, preset: str) -> dict:
        p = Path(path.strip().strip('"'))
        if not p.is_file():
            raise ApiError(400, f"No file at {p}. Check the path, including the drive letter.")
        if preset not in PRESETS:
            raise ApiError(400, "Unknown layout preset.")
        from .loader import open_h5
        try:
            with open_h5(str(p)) as f:
                total = check_schema(f, SchemaConfig(**PRESETS[preset]))
        except SchemaError as exc:
            raise ApiError(400, f"The file does not match the '{preset}' layout: {exc}")
        except OSError as exc:
            raise ApiError(400, f"Could not open the file as HDF5: {exc}")
        return {"ok": True, "records": int(total), "size_gb": round(p.stat().st_size / 1e9, 2)}

    def start_build(self, body: dict) -> dict:
        path, preset = str(body.get("h5_path", "")), body.get("preset", "eth_grouped")
        try:
            n, seed = int(body.get("n", 1000)), int(body.get("seed", 42))
        except (TypeError, ValueError):
            raise ApiError(400, "Sample size and seed must be whole numbers.")
        if not 50 <= n <= 20_000:
            raise ApiError(400, "Choose a sample size between 50 and 20000 (larger runs: use scripts/build_subset.py).")
        info = self.check(path, preset)
        with self.lock:
            if self.job.get("state") == "running":
                raise ApiError(409, "A build is already running; wait for it to finish.")
            run_id = f"runs/ui_n{n}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            self.job = {"state": "running", "run": run_id, "n": n, "started": time.time(), "records": info["records"]}
        threading.Thread(target=self._build, args=(Path(path.strip().strip('"')), preset, n, seed, run_id), daemon=True).start()
        return self.job

    def _build(self, path: Path, preset: str, n: int, seed: int, run_id: str) -> None:
        from .loader import open_h5
        try:
            with open_h5(str(path)) as f:
                build_subset(f, self.root / run_id, SchemaConfig(**PRESETS[preset]), n=n, seed=seed,
                             source_name=str(path))
            self.job = dict(self.job, state="done", finished=time.time())
        except Exception as exc:  # report to the page instead of dying silently
            log.exception("build failed")
            self.job = dict(self.job, state="failed", error=str(exc), finished=time.time())


def make_server(ex: Explorer, port: int = 8503) -> http.server.HTTPServer:
    page = PAGE.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _route(self, method: str) -> None:
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if method == "GET" and u.path in ("/", "/index.html"):
                    return self._send(200, page, "text/html; charset=utf-8")
                if method == "GET" and u.path == "/api/runs":
                    return self._json(200, ex.list_runs())
                if method == "GET" and u.path == "/api/run":
                    return self._json(200, ex.run(q.get("id", "")).summary())
                if method == "GET" and u.path == "/api/patterns":
                    return self._json(200, ex.patterns(q.get("id", ""), q.get("split", "all"),
                                                       int(q.get("offset", 0)), int(q.get("limit", 24))))
                if method == "GET" and u.path == "/api/pattern":
                    return self._json(200, ex.pattern(q.get("id", ""), int(q.get("pos", -1))))
                if method == "GET" and u.path == "/api/image":
                    return self._send(200, ex.image(q.get("id", ""), q.get("name", "")), "image/png")
                if method == "GET" and u.path == "/api/settings":
                    return self._json(200, ex.settings())
                if method == "GET" and u.path == "/api/job":
                    return self._json(200, ex.job)
                if method == "POST" and u.path in ("/api/settings", "/api/check", "/api/build"):
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    if not 0 < length <= MAX_BODY:
                        raise ApiError(413, "Request body too large or empty.")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ApiError(400, "Send a JSON object.")
                    if u.path == "/api/settings":
                        return self._json(200, ex.save_settings(body))
                    if u.path == "/api/check":
                        return self._json(200, ex.check(str(body.get("h5_path", "")), body.get("preset", "eth_grouped")))
                    return self._json(202, ex.start_build(body))
                raise ApiError(404, "Not found.")
            except ApiError as exc:
                self._json(exc.status, {"error": str(exc)})
            except ValueError:
                self._json(400, {"error": "Invalid number or JSON in the request."})
            except Exception:
                log.exception("explorer request failed")
                self._json(500, {"error": "Unexpected error; details are in the terminal window."})

        def do_GET(self) -> None:  # noqa: N802
            self._route("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._route("POST")

        def log_message(self, format: str, *args) -> None:
            pass

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    return Server(("127.0.0.1", port), Handler)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m foldatlas.explorer", description="Crease-pattern run explorer")
    ap.add_argument("--port", type=int, default=8503)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ex = Explorer()
    try:
        server = make_server(ex, a.port)
    except OSError:
        server = make_server(ex, 0)
        print(f"Port {a.port} is in use, so another free port was chosen.")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Origami explorer: {url}  (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
