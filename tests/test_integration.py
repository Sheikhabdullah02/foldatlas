"""End-to-end runs on small temporary HDF5 files (SYNTHETIC data, not the real dataset)."""
import csv
import json
from itertools import product

import networkx as nx
import numpy as np
import pytest

from foldatlas.graph import exact_hash, raw_hash, rigid_hash, to_networkx
from foldatlas.loader import iter_patterns, open_h5
from foldatlas.pipeline import build_subset, load_patterns, load_subset
from foldatlas.schema import SchemaConfig, SchemaError
from foldatlas.synthetic import make_arrays, to_grouped, to_ragged, write_h5
from tests.helpers import CFG

N_SRC, N = 900, 600


@pytest.fixture(scope="module")
def h5_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("src")
    arrays = make_arrays(n=N_SRC, seed=11, diag_p=0.3, dup_frac=0.08, corrupt_frac=0.06, with_truth=True)
    truth = arrays.pop("truth")
    write_h5(d / "padded.h5", arrays)
    write_h5(d / "ragged.h5", to_ragged(arrays))
    write_h5(d / "grouped.h5", to_grouped(arrays, 100))
    return d, arrays, truth


@pytest.fixture(scope="module")
def run(h5_file, tmp_path_factory):
    d, _, _ = h5_file
    out = tmp_path_factory.mktemp("run")
    with open_h5(str(d / "padded.h5")) as f:
        audit = build_subset(f, out, CFG, n=N, seed=5, chunk=64, render_checks=40, source_name="synthetic", previews=6)
    return out, audit


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_outputs_complete_and_consistent(run):
    out, audit = run
    for name in ("audit.json", "config.json", "validation.csv", "exclusions.csv", "duplicates.csv", "subset.npz",
                 "patterns.h5", "features.npz", "features_schema.json", "features_preview.csv",
                 "sample_indices.npy", "preview.png", "preview_degree.png", "excluded.png"):
        assert (out / name).exists(), name
    assert audit["kept"] + audit["excluded"] == audit["sampled"] == N
    assert audit["data_kind"] == "SYNTHETIC" and "CC BY 4.0" in audit["licence"]
    rows = read_csv(out / "validation.csv")
    sampled = np.load(out / "sample_indices.npy")
    assert sorted(int(r["source_index"]) for r in rows) == sorted(sampled.tolist())  # every record once
    kept = [int(r["source_index"]) for r in rows if r["status"] == "kept"]
    z = np.load(out / "subset.npz")
    assert z["idx"].tolist() == kept and len(load_subset(out / "subset.npz")) == audit["kept"]
    f = np.load(out / "features.npz")
    assert f["X"].shape == (audit["kept"], len(f["names"])) and np.all(np.isfinite(f["X"]))
    assert len(read_csv(out / "exclusions.csv")) == audit["excluded"]
    assert json.loads((out / "audit.json").read_text())["output_digest"] == audit["output_digest"]


def test_stored_geometry_matches_source(run, h5_file):
    out, _ = run
    _, arrays, _ = h5_file
    stored = load_patterns(out)
    src = {p.idx: p for p in iter_patterns(arrays, CFG, np.array([p.idx for p in stored]))}
    for p in stored:
        assert np.array_equal(p.vertices, src[p.idx].vertices) and np.array_equal(p.edges, src[p.idx].edges)


def test_ground_truth_corruption_excluded(run, h5_file):
    out, _ = run
    _, _, truth = h5_file
    status = {int(r["source_index"]): r["status"] for r in read_csv(out / "validation.csv")}
    corrupted = [i for i in status if truth[i] == 1]
    assert corrupted and all(status[i] == "excluded_invalid" for i in corrupted)
    assert all(status[i] != "excluded_invalid" for i in status if truth[i] != 1)


def test_reported_duplicates_are_real(run, h5_file):
    out, audit = run
    _, arrays, _ = h5_file
    dups = read_csv(out / "duplicates.csv")
    geo = [r for r in dups if r["action"] == "excluded"]
    assert geo and audit["excluded_duplicate"] == len(geo)
    ids = sorted({int(r["source_index"]) for r in geo} | {int(r["related_to"]) for r in geo})
    pats = {p.idx: p for p in iter_patterns(arrays, CFG, np.array(ids))}
    for r in geo:
        a, b = pats[int(r["source_index"])], pats[int(r["related_to"])]
        assert int(r["related_to"]) < a.idx  # always points at the earlier, kept record
        if r["type"] == "exact_geometric":
            assert raw_hash(a) == raw_hash(b)
        elif r["type"] == "translation_scale_geometric":
            assert exact_hash(a) == exact_hash(b) and raw_hash(a) != raw_hash(b)
        else:
            assert r["type"] == "rotation_reflection_geometric"
            assert rigid_hash(a) == rigid_hash(b) and exact_hash(a) != exact_hash(b)
    assert any(r["type"] == "structural_equivalent" for r in dups)


def test_no_isomorphic_graphs_across_splits(run):
    """Independent leakage check: brute-force VF2 between every train/val/test pair."""
    out, audit = run
    by_split = {}
    for p, s in load_subset(out):
        by_split.setdefault(s, []).append(to_networkx(p))
    assert audit["split_report"]["leakage_free"] and set(by_split) == {"train", "val", "test"}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for g, h in product(by_split[a], by_split[b]):
            if g.number_of_nodes() == h.number_of_nodes() and g.number_of_edges() == h.number_of_edges():
                assert not nx.faster_could_be_isomorphic(g, h) or not nx.is_isomorphic(g, h)


def test_reproducible_and_seed_sensitive(h5_file, tmp_path, run):
    d, _, _ = h5_file
    _, first = run
    with open_h5(str(d / "padded.h5")) as f:
        same = build_subset(f, tmp_path / "a", CFG, n=N, seed=5, chunk=64, render_checks=40,
                            source_name="synthetic", previews=0)
        other_chunk = build_subset(f, tmp_path / "b", CFG, n=N, seed=5, chunk=7, render_checks=40,
                                   source_name="synthetic", previews=0)
        other_seed = build_subset(f, tmp_path / "c", CFG, n=N, seed=6, chunk=64, render_checks=40,
                                  source_name="synthetic", previews=0)
    assert same["output_digest"] == first["output_digest"] == other_chunk["output_digest"]
    assert other_seed["output_digest"] != first["output_digest"]


def test_ragged_layout_gives_same_result(h5_file, tmp_path, run):
    d, _, _ = h5_file
    _, first = run
    with open_h5(str(d / "ragged.h5")) as f:
        r = build_subset(f, tmp_path, SchemaConfig(layout="ragged"), n=N, seed=5, chunk=64, render_checks=40,
                         source_name="synthetic", previews=0)
    assert r["output_digest"] == first["output_digest"]
    with open_h5(str(d / "grouped.h5")) as f:
        g = build_subset(f, tmp_path / "g", SchemaConfig(layout="grouped", vertices_key="vertex_coords",
                                                         edges_key="edge_lists", group_size=100),
                         n=N, seed=5, chunk=64, render_checks=40, source_name="synthetic", previews=0)
    assert g["output_digest"] == first["output_digest"]


def test_script_rerun_from_saved_config(h5_file, tmp_path, run):
    import scripts.build_subset as cli
    d, _, _ = h5_file
    out, first = run
    audit = cli.main(["--config", str(out / "config.json"), "--h5", str(d / "padded.h5"),
                      "--out", str(tmp_path / "again"), "--previews", "0",
                      "--n-vertices-key", "n_vertices", "--n-edges-key", "n_edges"])
    assert audit["output_digest"] == first["output_digest"]


def test_options_keep_duplicates_and_geometry_grouping(h5_file, tmp_path):
    d, _, _ = h5_file
    with open_h5(str(d / "padded.h5")) as f:
        a = build_subset(f, tmp_path / "k", CFG, n=N, seed=5, render_checks=0, drop_duplicates=False,
                         group_by="geometry", source_name="synthetic", previews=0)
    assert a["excluded_duplicate"] == 0 and a["split_report"]["leakage_free"]
    assert a["split_report"]["exact_hash_in_multiple_splits"] == 0
    z = np.load(tmp_path / "k" / "subset.npz")
    split_of = dict(zip(z["idx"].tolist(), z["split"].tolist()))
    for r in read_csv(tmp_path / "k" / "duplicates.csv"):
        if r["action"] == "kept_same_group":
            assert split_of[int(r["source_index"])] == split_of[int(r["related_to"])] or r["type"] == "structural_equivalent"
    with pytest.raises(ValueError):
        build_subset(make_arrays(n=5), tmp_path / "x", CFG, n=5, group_by="colour")


def test_edge_cases_empty_sample_and_missing_dataset(tmp_path):
    a = build_subset(make_arrays(n=10), tmp_path / "e", CFG, n=0, source_name="synthetic")
    assert a["sampled"] == a["kept"] == 0 and a["split_report"]["leakage_free"]
    with pytest.raises(SchemaError):
        build_subset({"coords": np.zeros((3, 2, 2))}, tmp_path / "m", CFG, n=2)
