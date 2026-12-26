"""Resumable full pass (SYNTHETIC data): resume after an interruption gives the same result,
and the result agrees with build_subset run over every record."""
import json

import numpy as np
import pytest

import foldatlas.fullrun as fr
from foldatlas.pipeline import build_subset
from foldatlas.synthetic import make_arrays
from tests.helpers import CFG

SRC = make_arrays(n=250, seed=3, diag_p=0.3, dup_frac=0.1, corrupt_frac=0.05)


def _result(out):
    s = fr.load_shards(out)
    return {k: s[k].tolist() for k in ("idx", "status", "dup_of", "dup_type", "group")}, s["X"]


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    out = tmp_path_factory.mktemp("full")
    prog = fr.run_full(SRC, out, CFG, shard_size=60)
    assert prog["complete"] and prog["records_done"] == 250
    return out, fr.finalise(out, seed=5)


def test_resume_after_interruption_matches(straight, tmp_path, monkeypatch):
    out, summary = straight
    assert fr.run_full(SRC, tmp_path, CFG, shard_size=60, max_shards=1)["shards_done"] == 1
    calls = {"n": 0}
    real = fr.vector

    def crash(p):
        calls["n"] += 1
        if calls["n"] == 30:  # die in the middle of the second shard
            raise KeyboardInterrupt
        return real(p)

    monkeypatch.setattr(fr, "vector", crash)
    with pytest.raises(KeyboardInterrupt):
        fr.run_full(SRC, tmp_path, CFG, shard_size=60)
    monkeypatch.setattr(fr, "vector", real)
    assert len(fr.load_shards(tmp_path)["idx"]) == 60  # the half-done shard left nothing behind
    assert fr.run_full(SRC, tmp_path, CFG, shard_size=60)["complete"]
    a, xa = _result(out)
    b, xb = _result(tmp_path)
    assert a == b and np.array_equal(xa, xb)
    assert fr.finalise(tmp_path, seed=5)["split_report"] == summary["split_report"]
    with pytest.raises(ValueError, match="different settings"):
        fr.run_full(SRC, tmp_path, CFG, shard_size=50)


def test_agrees_with_build_subset_over_all_records(straight, tmp_path):
    out, summary = straight
    audit = build_subset(SRC, tmp_path, CFG, n=250, seed=5, render_checks=0, source_name="synthetic", previews=0)
    z = np.load(tmp_path / "subset.npz")
    sp = np.load(out / "splits.npz")
    assert sp["idx"].tolist() == z["idx"].tolist() and sp["group"].tolist() == z["group"].tolist()
    assert sp["split"].tolist() == z["split"].tolist()
    assert summary["status_counts"]["excluded_invalid"] == audit["excluded_invalid"]
    assert summary["status_counts"]["excluded_duplicate"] == audit["excluded_duplicate"]
    assert summary["isomorphism_classes"] == audit["grouping"]["isomorphism_classes"]
    f = np.load(tmp_path / "features.npz")["X"]
    assert np.allclose(fr.load_shards(out)["X"], f, rtol=1e-6, atol=1e-6)  # shards store float32
    assert summary["split_report"]["leakage_free"] and json.loads((out / "summary.json").read_text())
