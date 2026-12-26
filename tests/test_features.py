"""Feature values on hand-checked shapes, invariances, finiteness and schema consistency."""
import numpy as np
import pytest

from foldatlas.features import FEATURE_NAMES, boundary_vertices, FEATURE_SPEC, describe, feature_schema, vector
from foldatlas.loader import Pattern
from foldatlas.synthetic import make_arrays
from foldatlas.loader import iter_patterns
from foldatlas.validate import is_excluded, validate_pattern
from tests.helpers import CFG, SQ_E, SQ_V, pat, permuted, square


def test_square_values():
    d = describe(square())
    assert d["n_vertices"] == 4 and d["n_edges"] == 4 and d["mean_degree"] == 2.0  # stage-1 values
    assert d["n_components"] == 1 and d["cycle_rank"] == 1 and d["n_triangles"] == 0
    assert d["diameter"] == 2 and d["avg_shortest_path"] == pytest.approx(4 / 3)
    assert d["density"] == pytest.approx(8 / 12) and d["hull_fill"] == pytest.approx(1.0)
    assert d["sector_angle_min"] == pytest.approx(np.pi / 2) and d["sector_angle_std"] == pytest.approx(np.pi / 2)
    assert d["bbox_aspect"] == 1.0 and d["bbox_width"] == pytest.approx(2.0) and d["centroid_offset"] == pytest.approx(0)
    assert d["n_deg4_interior"] == 0 and d["kawasaki_residual_mean"] == 0.0


def test_degree4_vertex_and_kawasaki():
    ang = np.radians([0, 60, 180, 270])  # sectors 60, 120, 90, 90 -> |60-120+90-90| = 60 deg
    v = np.r_[[[0, 0]], np.c_[np.cos(ang), np.sin(ang)]]
    d = describe(pat(v, [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]))  # rim encloses 0
    assert d["n_deg4_interior"] == 1 and d["kawasaki_residual_mean"] == pytest.approx(np.pi / 3)
    flat = np.radians([0, 90, 180, 270])
    d2 = describe(pat(np.r_[[[0, 0]], np.c_[np.cos(flat), np.sin(flat)]], [[0, 1], [0, 2], [0, 3], [0, 4]]))
    assert d2["kawasaki_residual_mean"] == pytest.approx(0, abs=1e-12)
    assert d2["frac_deg4"] == pytest.approx(0.2) and d2["frac_deg1"] == pytest.approx(0.8)


def test_triangles_components_and_disconnected_paths():
    tri = pat([[0, 0], [1, 0], [0, 1]], [[0, 1], [1, 2], [2, 0]])
    assert describe(tri)["n_triangles"] == 1
    two = pat(np.r_[SQ_V, SQ_V + 3], np.r_[SQ_E, SQ_E + 4])
    d = describe(two)
    assert d["n_components"] == 2 and d["cycle_rank"] == 2 and d["diameter"] == 2
    assert np.all(np.isfinite(vector(two)))


@pytest.mark.parametrize("seed", range(3))
def test_invariant_to_order_translation_scale(seed):
    src = make_arrays(n=20, seed=seed, corrupt_frac=0, dup_frac=0, diag_p=0.5)
    p = next(iter_patterns(src, CFG, np.array([seed])))
    q = permuted(p, seed)
    r = Pattern(2, p.vertices * 3.7 - 11, p.edges)
    assert np.allclose(vector(p), vector(q)) and np.allclose(vector(p), vector(r))


def test_all_finite_on_valid_synthetic_patterns():
    src = make_arrays(n=300, seed=5, diag_p=0.3)
    X = np.array([vector(p) for p in iter_patterns(src, CFG, np.arange(300))
                  if not is_excluded(validate_pattern(p))])
    assert X.shape[1] == len(FEATURE_NAMES) and len(X) > 250 and np.all(np.isfinite(X))


def test_minimal_pattern_has_no_nans():
    x = vector(pat([[0, 0], [1, 0]], [[0, 1]]))
    assert np.all(np.isfinite(x))


def test_schema_documents_every_feature():
    s = feature_schema()
    assert [f["name"] for f in s] == FEATURE_NAMES == list(describe(square()).keys())
    assert len(set(FEATURE_NAMES)) == len(FEATURE_SPEC)
    assert all(f["definition"] and f["relevance"] for f in s)


def test_boundary_vertices_is_the_outer_face():
    v = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5], [.2, .5]], float)
    e = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 0], [4, 1], [4, 2], [4, 3], [4, 5]])
    assert boundary_vertices(v, e).tolist() == [True] * 4 + [False, False]  # dangling crease inside
    # a degree-4 boundary vertex with largest sector < pi: the old heuristic called it interior
    v2 = np.array([[0, 0], [1, 0], [.5, 1], [-1, .2], [-.5, -1], [.2, .1]], float)
    e2 = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
    assert boundary_vertices(v2, e2)[0] == False and boundary_vertices(v2, e2)[1:5].all()
