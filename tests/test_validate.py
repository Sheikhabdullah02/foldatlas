"""Validation codes: each defect detected, warnings never exclude, malformed input never crashes."""
import numpy as np
import pytest

from foldatlas.loader import Pattern
from foldatlas.validate import CODES, ERRORS, WARNS, is_excluded, validate_pattern
from tests.helpers import SQ_E, SQ_V, pat, square


def test_clean_square_and_code_table():
    assert validate_pattern(square()) == []
    assert ERRORS.isdisjoint(WARNS) and ERRORS | WARNS == set(CODES)
    assert all(desc for _, desc in CODES.values())


@pytest.mark.parametrize("v,e,code", [
    (np.zeros((0, 2)), np.zeros((0, 2)), "empty"),
    (SQ_V, np.zeros((0, 2)), "empty"),
    (np.zeros((4, 3)), SQ_E, "bad_shape"),
    (SQ_V, np.array([0, 1, 2]), "bad_shape"),
    ([[0, 0], [1, 0], [1, np.inf], [0, 1]], SQ_E, "nonfinite_coords"),
    ([[0, 0], [1, 0], [1, np.nan], [0, 1]], SQ_E, "nonfinite_coords"),
    (SQ_V, [[0, 9], [1, 2]], "index_out_of_range"),
    (SQ_V, [[-1, 2], [1, 2]], "index_out_of_range"),
    (SQ_V, [[0, 0], [1, 2], [2, 3], [3, 1]], "self_loop"),
    (SQ_V, [[0, 1], [1, 0], [1, 2], [2, 3], [3, 0]], "duplicate_edge"),
    ([[0, 0], [0, 0], [1, 1], [0, 1]], SQ_E, "zero_length_edge"),
    ([[2, 2]] * 4, SQ_E, "zero_extent"),
    (np.random.default_rng(0).random((30, 2)), [[i, i + 1] for i in range(29)], "too_many_vertices"),
])
def test_each_error_detected_and_excluded(v, e, code):
    issues = validate_pattern(pat(v, e))
    assert code in issues and is_excluded(issues), issues


@pytest.mark.parametrize("v,e,code", [
    ([[0, 0], [1, 0], [1, 1], [0, 1], [5, 5]], SQ_E, "isolated_vertex"),
    ([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [3, 0]], np.r_[SQ_E, [[4, 5]]], "coincident_vertices"),
    ([[0, 0], [1, 0], [2, 0], [3, 0]], [[0, 1], [1, 2], [2, 3]], "collinear_vertices"),
    ([[0, 0], [2, 2], [0, 2], [2, 0]], [[0, 1], [2, 3]], "edge_crossing"),
    ([[0, 0], [2, 0], [1, 0], [1, 1]], [[0, 1], [2, 3]], "vertex_on_edge"),
    (np.r_[SQ_V, SQ_V + 3], np.r_[SQ_E, SQ_E + 4], "disconnected"),
])
def test_warnings_recorded_but_not_excluded(v, e, code):
    issues = validate_pattern(pat(v, e))
    assert code in issues and not is_excluded(issues), issues


def test_tolerance_is_relative_to_pattern_size():
    """A valid pattern drawn at a tiny or huge scale must not be flagged as degenerate."""
    for s in (1e-12, 1e12):
        assert validate_pattern(pat(SQ_V * s + 7 * s, SQ_E)) == []


def test_shared_endpoint_is_not_a_crossing():
    star = pat([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], [[0, 1], [0, 2], [0, 3], [0, 4]])
    assert validate_pattern(star) == []


def test_malformed_records_never_crash():
    weird = [Pattern(0, np.array([["a", "b"]], dtype=object), SQ_E),
             Pattern(0, SQ_V, np.array([[0.5, 1.2]])),
             Pattern(0, None, None)]
    for p in weird:
        issues = validate_pattern(p)
        assert is_excluded(issues), issues


def test_loader_issues_pass_through():
    p = Pattern(3, np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64), ["read_error"])
    assert validate_pattern(p) == ["read_error"]


def test_validation_is_deterministic():
    rng = np.random.default_rng(1)
    pats = [pat(rng.random((8, 2)), rng.integers(0, 8, (10, 2))) for _ in range(30)]
    assert [validate_pattern(p) for p in pats] == [validate_pattern(p) for p in pats]


def test_tiny_sector_angle_warning():
    v = [[0, 0], [1, 0], [1, 1e-5], [0, 1]]
    issues = validate_pattern(pat(v, [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]))
    assert issues == ["tiny_sector_angle"] and not is_excluded(issues)
    assert "tiny_sector_angle" not in validate_pattern(square())
