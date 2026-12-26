"""Hash invariances, their documented limits, and verified structural grouping."""
import numpy as np
import pytest

from foldatlas.graph import StructuralGrouper, exact_hash, raw_hash, rigid_hash, structural_hash
from foldatlas.loader import Pattern
from tests.helpers import circle, cycle, pat, permuted, square

ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])


def jittered_grid(seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(3), np.arange(3))
    v = np.c_[xs.ravel(), ys.ravel()] + rng.normal(0, 0.1, (9, 2))
    e = [(a, a + 1) for a in range(9) if a % 3 < 2] + [(a, a + 3) for a in range(6)] + [(0, 4)]
    return pat(v, e)


@pytest.mark.parametrize("seed", range(5))
def test_all_hashes_invariant_to_vertex_and_edge_order(seed):
    p = jittered_grid(seed)
    q = permuted(p, seed)
    assert raw_hash(q) == raw_hash(p)
    assert exact_hash(q) == exact_hash(p)
    assert structural_hash(q) == structural_hash(p)


def test_translation_and_scale():
    p = jittered_grid(1)
    for t, s in ((np.array([5.0, -3.0]), 1.0), (np.zeros(2), 2.5), (np.array([1e3, 1e3]), 1e-3)):
        q = Pattern(1, p.vertices * s + t, p.edges)
        assert exact_hash(q) == exact_hash(p) and structural_hash(q) == structural_hash(p)
        if (s, *t) != (1.0, 0.0, 0.0):
            assert raw_hash(q) != raw_hash(p)  # raw hash is exact identity only


def test_rotation_is_not_a_geometric_duplicate_but_is_structurally_equivalent():
    p = jittered_grid(2)
    q = Pattern(1, p.vertices @ ROT90, p.edges)
    assert exact_hash(q) != exact_hash(p)               # documented: not rotation invariant
    assert structural_hash(q) == structural_hash(p)     # topology unchanged -> same group


@pytest.mark.parametrize("seed", range(5))
def test_rigid_hash_invariant_to_rotation_reflection_and_more(seed):
    rng = np.random.default_rng(seed)
    p = jittered_grid(seed)
    a = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for w in (p.vertices @ R, (p.vertices * [-1, 1]) @ R):
        q = permuted(Pattern(1, w * 3.7 + [5, -2], p.edges), rng)
        assert rigid_hash(q) == rigid_hash(p) and rigid_hash(q, 3) == rigid_hash(p, 3)
    assert rigid_hash(jittered_grid(seed + 10)) != rigid_hash(p)


def test_near_hash_tolerates_small_noise_only():
    p = jittered_grid(1)
    tiny = Pattern(1, p.vertices + np.random.default_rng(0).normal(0, 1e-5, p.vertices.shape), p.edges)  # fixed seed: lands clear of 1e-3 rounding edges
    big = Pattern(2, p.vertices + np.random.default_rng(0).normal(0, 1e-2, p.vertices.shape), p.edges)
    assert rigid_hash(tiny) != rigid_hash(p) and rigid_hash(tiny, 3) == rigid_hash(p, 3)
    assert rigid_hash(big, 3) != rigid_hash(p, 3)


def test_same_topology_different_geometry():
    p, q = jittered_grid(3), jittered_grid(4)
    assert exact_hash(p) != exact_hash(q) and structural_hash(p) == structural_hash(q)


def test_edges_matter_for_geometric_hash():
    a = square()
    b = pat(a.vertices, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    assert exact_hash(a) != exact_hash(b) and structural_hash(a) != structural_hash(b)


def test_negative_zero_and_rounding_limit():
    a = pat([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0, 1], [1, 2]])
    b = pat([[-0.0, 0.0], [1.0, -0.0], [1.0, 1.0]], [[0, 1], [1, 2]])
    assert exact_hash(a) == exact_hash(b)
    # documented limitation: a 1e-9 perturbation can straddle a rounding boundary and change
    # the hash (false negative). Demonstrate that such a case exists.
    rng = np.random.default_rng(0)
    e = [[0, 1], [1, 2], [2, 3]]
    flips = 0
    for _ in range(2000):
        v = rng.random((4, 2))
        w = v.copy()
        w[0, 0] += 1e-9
        flips += exact_hash(pat(v, e)) != exact_hash(pat(w, e))
    assert 0 < flips < 2000


def wl_trap_pairs():
    """Non-isomorphic graph pairs that 1-dimensional WL cannot tell apart."""
    six = circle(6)
    k33 = [[0, 3], [0, 4], [0, 5], [1, 3], [1, 4], [1, 5], [2, 3], [2, 4], [2, 5]]
    prism = [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]]
    return [
        (pat(six, cycle(6)), pat(six, [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])),  # C6 vs 2xC3
        (pat(six, k33), pat(six, prism)),                                                   # K3,3 vs prism
    ]


@pytest.mark.parametrize("a,b", wl_trap_pairs())
def test_wl_collisions_are_resolved_by_isomorphism_check(a, b):
    assert structural_hash(a) == structural_hash(b)  # WL alone would merge them
    g = StructuralGrouper()
    wa, ca, sa = g.assign(a)
    wb, cb, sb = g.assign(b)
    assert wa == wb and ca != cb and (sa, sb) == ("new", "wl_collision") and g.wl_collisions == 1
    unverified = StructuralGrouper(verify=False)
    assert unverified.assign(a)[1] == unverified.assign(b)[1]  # why verification is needed


def test_grouper_matches_isomorphic_copies_and_is_deterministic():
    pats = [jittered_grid(s) for s in range(4)] + [permuted(jittered_grid(9), 3)] + [square()]
    g = StructuralGrouper()
    run = [g.assign(p) for p in pats]
    assert [r[1] for r in run[:5]] == [run[0][1]] * 5 and run[5][1] != run[0][1]
    assert [r[2] for r in run] == ["new", "match", "match", "match", "match", "new"]
    assert g.n_classes == 2
    again = StructuralGrouper()
    assert [again.assign(p)[1] for p in pats] == [r[1] for r in run]


def test_isolated_vertices_change_structure():
    a = square()
    b = pat(np.r_[a.vertices, [[5, 5]]], a.edges)
    assert structural_hash(a) != structural_hash(b)
