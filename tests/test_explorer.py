"""Explorer web UI: API over a small synthetic run, HTTP routing, path safety, build from an HDF5 file."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from foldatlas import explorer
from foldatlas.explorer import ApiError, Explorer, make_server
from foldatlas.pipeline import build_subset
from foldatlas.synthetic import make_arrays, write_h5
from tests.helpers import CFG


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("explorer")
    build_subset(make_arrays(n=300, seed=3), root / "runs" / "synth", CFG, n=200, seed=1, chunk=100,
                 render_checks=10, source_name="synthetic", previews=4)
    return root


@pytest.fixture()
def ex(root, monkeypatch):
    monkeypatch.setattr(explorer, "SETTINGS", root / "runs" / "explorer_settings.json")
    return Explorer(root)


def test_lists_run_and_labels_synthetic(ex):
    runs = ex.list_runs()
    assert [r["id"] for r in runs] == ["runs/synth"] and runs[0]["synthetic"]
    s = ex.run("runs/synth").summary()
    assert s["synthetic"] and s["sampled"] == 200 and s["split_report"]["leakage_free"]
    assert s["exclusions_total"] == s["excluded"] and sum(s["exclusion_reasons"].values()) == s["exclusions_total"]


def test_patterns_carry_colour_mode_data_and_no_fold_labels(ex):
    page = ex.patterns("runs/synth", "train", 0, 5)
    assert page["total"] > 0 and len(page["items"]) == 5
    p = page["items"][0]
    assert p["split"] == "train" and p["drawable"]
    assert len(p["degree"]) == len(p["vertices"]) and len(p["component"]) == len(p["length"]) == len(p["edges"])
    assert max(p["length"]) == 1.0
    text = json.dumps(page).lower()
    assert "mountain" not in text and "valley" not in text


def test_pattern_detail_has_features_and_validation(ex):
    d = ex.pattern("runs/synth", 0)
    assert len(d["features"]) == 33 and d["status"] == "kept" and d["group_size"] >= 1
    with pytest.raises(ApiError):
        ex.pattern("runs/synth", 10_000)


@pytest.mark.parametrize("bad", ["../runs/synth", "runs/../../x", "C:/Windows", "runs/synth/../synth", ""])
def test_rejects_paths_outside_run_folders(ex, bad):
    with pytest.raises(ApiError):
        ex.run(bad)
    with pytest.raises(ApiError):
        ex.image("runs/synth", "../audit.json")


def test_settings_check_and_build_from_h5(ex, root):
    h5 = root / "src.h5"
    write_h5(h5, {k: v for k, v in make_arrays(n=120, seed=5, corrupt_frac=0, dup_frac=0).items()})
    assert ex.check(str(h5), "padded")["records"] == 120
    with pytest.raises(ApiError):
        ex.check(str(root / "missing.h5"), "padded")
    with pytest.raises(ApiError):
        ex.check(str(h5), "eth_grouped")  # wrong layout -> clear message, not a crash
    assert ex.save_settings({"h5_path": f'"{h5}"', "preset": "padded"})["h5_path"] == str(h5)
    assert ex.settings()["preset"] == "padded"
    with pytest.raises(ApiError):
        ex.start_build({"h5_path": str(h5), "preset": "padded", "n": 5})
    job = ex.start_build({"h5_path": str(h5), "preset": "padded", "n": 60, "seed": 2})
    for _ in range(300):
        if ex.job["state"] != "running":
            break
        time.sleep(0.1)
    assert ex.job["state"] == "done", ex.job
    assert job["run"] in [r["id"] for r in ex.list_runs()]


def test_http_routes(ex):
    server = make_server(ex, 0)
    assert server.server_address[0] == "127.0.0.1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path) as r:
            return r.status, r.read()
    try:
        status, page = get("/")
        assert status == 200 and b"Origami Explorer" in page and b"innerHTML" not in page
        assert "runs/synth" in [r["id"] for r in json.loads(get("/api/runs")[1])]
        assert len(json.loads(get("/api/patterns?id=runs/synth&limit=3")[1])["items"]) == 3
        for path, code in (("/api/run?id=../x", 400), ("/nope", 404), ("/api/pattern?id=runs/synth&pos=x", 400)):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(path)
            assert e.value.code == code and "error" in json.loads(e.value.read())
        req = urllib.request.Request(base + "/api/check", data=b"x" * 20_000, method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 413
    finally:
        server.shutdown()
        server.server_close()
