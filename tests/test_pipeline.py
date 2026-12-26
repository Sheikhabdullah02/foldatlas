import json
import numpy as np
from foldatlas.schema import SchemaConfig
from foldatlas.loader import Pattern, sample_indices, iter_patterns
from foldatlas.validate import validate_pattern, is_excluded, render_check
from foldatlas.graph import exact_hash, structural_hash
from foldatlas.features import describe
from foldatlas.pipeline import build_subset, load_subset
from foldatlas.synthetic import make_arrays

CFG = SchemaConfig(n_vertices_key="n_vertices", n_edges_key="n_edges")
SQUARE = Pattern(0, np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]), np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))


def test_sampling_reproducible_and_bounded():
    a, b = sample_indices(10_000, 100, 7), sample_indices(10_000, 100, 7)
    assert (a == b).all() and len(set(a)) == 100 and (np.diff(a) > 0).all()
    assert len(sample_indices(50, 100, 1)) == 50


def test_chunked_read_matches_direct_and_crosses_slabs():
    src = make_arrays(n=300, corrupt_frac=0, dup_frac=0)
    idx = np.array([0, 5, 63, 64, 65, 200, 299])
    got = list(iter_patterns(src, CFG, idx, chunk=64))
    assert [p.idx for p in got] == idx.tolist()
    for p in got:
        assert len(p.vertices) == src["n_vertices"][p.idx]
        assert np.allclose(p.vertices, src["vertices"][p.idx][: len(p.vertices)])


def test_validation_catches_each_defect():
    assert validate_pattern(SQUARE) == []
    nan = Pattern(0, SQUARE.vertices.copy(), SQUARE.edges); nan.vertices[0, 0] = np.nan
    assert "nonfinite_coords" in validate_pattern(nan)
    assert "index_out_of_range" in validate_pattern(Pattern(0, SQUARE.vertices, np.array([[0, 9]])))
    assert "self_loop" in validate_pattern(Pattern(0, SQUARE.vertices, np.array([[0, 0], [1, 2]])))
    assert "duplicate_edge" in validate_pattern(Pattern(0, SQUARE.vertices, np.array([[0, 1], [1, 0]])))
    assert "empty" in validate_pattern(Pattern(0, np.zeros((0, 2)), np.zeros((0, 2), dtype=int)))
    assert is_excluded(["self_loop"]) and not is_excluded(["isolated_vertex"])


def test_hashes_invariances():
    perm = [2, 0, 3, 1]
    inv = np.argsort(perm)
    moved = Pattern(1, SQUARE.vertices[perm] * 3 + 5, inv[SQUARE.edges])
    assert exact_hash(moved) == exact_hash(SQUARE)
    assert structural_hash(moved) == structural_hash(SQUARE)


def test_render_and_descriptors():
    assert render_check(SQUARE)
    d = describe(SQUARE)
    assert d["n_vertices"] == 4 and d["n_edges"] == 4 and d["mean_degree"] == 2.0


def test_build_subset_end_to_end(tmp_path):
    src = make_arrays(n=600, seed=3)
    audit = build_subset(src, tmp_path, CFG, n=400, seed=1, chunk=100, render_checks=30)
    assert audit["kept"] + audit["excluded"] == audit["sampled"] == 400
    assert audit["excluded"] > 0 and audit["exact_duplicates"] > 0
    assert audit["render_checked"] == 30
    # reproducibility
    again = build_subset(src, tmp_path / "b", CFG, n=400, seed=1, chunk=100, render_checks=30)
    assert again["kept"] == audit["kept"]
    # leakage safety: no structural group appears in two splits
    pats = (tmp_path / "subset.npz")
    z = np.load(pats)
    seen = {}
    for g, s in zip(z["group"], z["split"]):
        assert seen.setdefault(str(g), str(s)) == str(s)
    assert len(load_subset(pats)) == audit["kept"]
    assert json.loads((tmp_path / "audit.json").read_text())["seed"] == 1
