"""Sampling, chunked reading, layouts, schema errors and corrupt records (synthetic data)."""
import numpy as np
import pytest

from foldatlas.loader import DENSE_SPAN_FACTOR, ReadStats, iter_patterns, open_h5, sample_indices
from foldatlas.schema import SchemaConfig, SchemaError, check_schema
from foldatlas.synthetic import make_arrays, to_ragged, write_h5
from foldatlas.validate import validate_pattern
from tests.helpers import CFG

RAGGED = SchemaConfig(layout="ragged")


def direct(src, i):
    k, m = src["n_vertices"][i], src["n_edges"][i]
    return src["vertices"][i, :k], src["edges"][i, :m]


def test_sampling_reproducible_seeded_and_without_replacement():
    a, b = sample_indices(8_000_000, 10_000, 42), sample_indices(8_000_000, 10_000, 42)
    assert np.array_equal(a, b) and len(np.unique(a)) == 10_000 and np.all(np.diff(a) > 0)
    assert not np.array_equal(a, sample_indices(8_000_000, 10_000, 43))
    assert a.min() >= 0 and a.max() < 8_000_000
    assert len(sample_indices(50, 100, 1)) == 50 and len(sample_indices(10, 0, 1)) == 0
    with pytest.raises(ValueError):
        sample_indices(-1, 5, 0)


@pytest.mark.parametrize("chunk", [1, 3, 64, 1000])
def test_chunk_boundaries_match_direct_read(chunk):
    src = make_arrays(n=300, corrupt_frac=0, dup_frac=0)
    idx = np.array([0, 1, 2, 5, 63, 64, 65, 127, 128, 200, 298, 299])
    got = list(iter_patterns(src, CFG, idx, chunk=chunk))
    assert [p.idx for p in got] == idx.tolist()
    for p in got:
        v, e = direct(src, p.idx)
        assert np.array_equal(p.vertices, v) and np.array_equal(p.edges, e)


def test_sparse_batches_use_point_selection_and_bound_memory():
    src = make_arrays(n=2000, corrupt_frac=0, dup_frac=0)
    idx = sample_indices(2000, 40, 0)  # sparse: ~1 in 50
    st = ReadStats()
    assert len(list(iter_patterns(src, CFG, idx, chunk=8, stats=st))) == 40
    assert st.rows_read == 40 and st.slabs == 5
    dense = np.arange(100, 164)
    st2 = ReadStats()
    list(iter_patterns(src, CFG, dense, chunk=16, stats=st2))
    assert st2.rows_read == 64  # contiguous, nothing extra
    assert st2.rows_read <= DENSE_SPAN_FACTOR * 16 * st2.slabs


def test_reading_is_lazy():
    """Only the first batch is touched until the consumer asks for more."""
    src = make_arrays(n=500, corrupt_frac=0, dup_frac=0)
    calls = []

    class Spy(dict):
        def __getitem__(self, k):
            ds = dict.__getitem__(self, k)

            class D:
                shape = ds.shape

                def __getitem__(_, s):
                    calls.append(s)
                    return ds[s]
            return D()

    it = iter_patterns(Spy(src), CFG, np.arange(0, 500, 5), chunk=10)
    next(it)
    assert len(calls) == 4  # vertices, edges, n_vertices, n_edges of batch 1 only


def test_h5_padded_and_ragged_layouts_agree(tmp_path):
    src = make_arrays(n=200, seed=4, corrupt_frac=0, dup_frac=0)
    write_h5(tmp_path / "p.h5", src)
    write_h5(tmp_path / "r.h5", to_ragged(src))
    idx = np.array([0, 7, 99, 150, 199])
    with open_h5(str(tmp_path / "p.h5")) as fp, open_h5(str(tmp_path / "r.h5")) as fr:
        a = list(iter_patterns(fp, CFG, idx, chunk=2))
        b = list(iter_patterns(fr, RAGGED, idx, chunk=2))
        dense = list(iter_patterns(fr, RAGGED, np.arange(20, 40), chunk=50))
    for p, q in zip(a, b):
        assert p.idx == q.idx and np.array_equal(p.vertices, q.vertices) and np.array_equal(p.edges, q.edges)
    assert [p.idx for p in dense] == list(range(20, 40))


def test_missing_and_malformed_datasets_raise_informative_errors():
    src = make_arrays(n=10)
    with pytest.raises(SchemaError, match="not found.*edges"):
        check_schema(src, SchemaConfig(vertices_key="coords"))
    with pytest.raises(SchemaError, match="padded layout"):
        check_schema({"vertices": np.zeros((5, 2)), "edges": np.zeros((5, 3, 2))}, SchemaConfig())
    with pytest.raises(SchemaError, match="records"):
        check_schema({"vertices": np.zeros((5, 3, 2)), "edges": np.zeros((4, 3, 2))}, SchemaConfig())
    with pytest.raises(SchemaError, match="unknown layout"):
        check_schema(src, SchemaConfig(layout="csv"))
    with pytest.raises(SchemaError, match="out of range"):
        list(iter_patterns(src, CFG, np.array([10])))
    with pytest.raises(ValueError, match="sorted"):
        list(iter_patterns(src, CFG, np.array([3, 1])))


def test_padding_without_counts_trims_only_trailing_rows():
    """Stage-1 regression: an interior NaN / pad row was dropped, shifting vertex indices."""
    V = np.full((1, 6, 2), np.nan)
    V[0, :4] = [[0, 0], [1, 0], [np.nan, np.nan], [0, 1]]
    E = np.full((1, 5, 2), -1)
    E[0, :3] = [[0, 1], [-1, -1], [1, 3]]
    p = next(iter_patterns({"vertices": V, "edges": E}, SchemaConfig(), np.array([0])))
    assert len(p.vertices) == 4 and len(p.edges) == 3
    issues = validate_pattern(p)
    assert "nonfinite_coords" in issues and "index_out_of_range" in issues


def test_corrupt_counts_and_edge_values_become_issue_codes():
    src = make_arrays(n=6, corrupt_frac=0, dup_frac=0)
    src["n_vertices"] = src["n_vertices"].astype(float)
    src["n_vertices"][0] = 99      # beyond Vmax
    src["n_vertices"][1] = -2
    src["n_vertices"][2] = np.nan
    src["edges"] = src["edges"].astype(float)
    src["edges"][3, 0, 0] = 0.5    # non-integral index
    src["edges"][4, 0, 0] = np.nan
    pats = list(iter_patterns(src, CFG, np.arange(6)))
    assert [p.load_issues for p in pats] == [["bad_count"]] * 3 + [["nonint_edge_values"]] * 2 + [[]]
    assert validate_pattern(pats[0]) == ["bad_count"] and validate_pattern(pats[5]) == []


def test_ragged_bad_offsets_flagged():
    r = to_ragged(make_arrays(n=4, corrupt_frac=0, dup_frac=0))
    r["vertex_offsets"] = r["vertex_offsets"].copy()
    r["vertex_offsets"][2] = 10 ** 6
    pats = list(iter_patterns(r, RAGGED, np.arange(4)))
    assert pats[1].load_issues == ["bad_count"] and pats[2].load_issues == ["bad_count"]
    assert pats[0].load_issues == [] and pats[3].load_issues == []


def test_unreadable_records_are_isolated(tmp_path):
    """A read error (e.g. corrupt HDF5 chunk) loses only the affected record."""
    src = make_arrays(n=50, corrupt_frac=0, dup_frac=0)

    class Flaky(dict):
        def __getitem__(self, k):
            ds = dict.__getitem__(self, k)

            class D:
                shape = ds.shape

                def __getitem__(_, s):
                    rows = np.arange(50)[s]
                    if k == "vertices" and 17 in np.atleast_1d(rows):
                        raise OSError("Can't read data (inflate() failed)")
                    return ds[s]
            return D()

    st = ReadStats()
    pats = list(iter_patterns(Flaky(src), CFG, np.arange(10, 30), chunk=8, stats=st))
    bad = [p.idx for p in pats if p.load_issues == ["read_error"]]
    assert bad == [17] and st.read_errors == 1 and len(pats) == 20


GROUPED = SchemaConfig(layout="grouped", vertices_key="vertex_coords", edges_key="edge_lists", group_size=7)


@pytest.mark.parametrize("local", [True, False])
def test_grouped_layout_matches_padded(tmp_path, local):
    """The real ETH layout: one dataset per pattern in numbered subgroups (both naming schemes)."""
    from foldatlas.synthetic import to_grouped
    src = make_arrays(n=40, seed=2, corrupt_frac=0, dup_frac=0)
    write_h5(tmp_path / "g.h5", to_grouped(src, 7, local_names=local))
    idx = np.array([0, 6, 7, 13, 20, 39])
    with open_h5(str(tmp_path / "g.h5")) as f:
        assert check_schema(f, GROUPED) == 40
        st = ReadStats()
        got = list(iter_patterns(f, GROUPED, idx, chunk=4, stats=st))
    assert st.rows_read == len(idx)
    for p in got:
        v, e = direct(src, p.idx)
        assert np.array_equal(p.vertices, v) and np.array_equal(p.edges, e) and not p.load_issues


def test_grouped_layout_errors_and_missing_record():
    from foldatlas.synthetic import to_grouped
    g = to_grouped(make_arrays(n=20, corrupt_frac=0, dup_frac=0), 7)
    with pytest.raises(SchemaError, match="group_size"):
        check_schema(g, SchemaConfig(layout="grouped", vertices_key="vertex_coords", edges_key="edge_lists", group_size=5))
    del g["edge_lists"]["2"]["3"]  # last subgroup is counted
    with pytest.raises(SchemaError, match="different numbers"):
        check_schema(g, GROUPED)
    g["edge_lists"]["2"]["3"] = g["vertex_coords"]["2"]["3"]
    del g["vertex_coords"]["1"]["3"]  # middle subgroups are checked per record
    g["vertex_coords"]["1"]["x"] = g["edge_lists"]["1"]["x"] = np.zeros((0, 2))
    p = list(iter_patterns(g, GROUPED, np.array([9, 10])))
    assert p[0].load_issues == [] and p[1].load_issues == ["missing_record"]
