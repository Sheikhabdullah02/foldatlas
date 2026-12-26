"""Group-level splitting: integrity, determinism, proportions, warnings, leakage detection."""
import numpy as np
import pytest

from foldatlas.splits import assign_split, assign_splits, split_report


def groups_of(sizes):
    return [f"g{i}" for i, s in enumerate(sizes) for _ in range(s)]


def test_no_group_in_two_splits_and_deterministic():
    rng = np.random.default_rng(0)
    groups = groups_of(rng.integers(1, 30, 200))
    s1, s2 = assign_splits(groups, 7), assign_splits(groups, 7)
    assert np.array_equal(s1, s2)
    where = {}
    for g, s in zip(groups, s1):
        assert where.setdefault(g, s) == s
    rep = split_report(groups, s1)
    assert rep["leakage_free"] and not rep["warnings"]
    assert all(abs(rep["achieved_fractions"][k] - f) < 0.01 for k, f in rep["target_fractions"].items())
    assert sum(rep["groups"].values()) == rep["n_groups"] == 200


def test_seed_changes_assignment_and_custom_fractions():
    groups = groups_of([1] * 500)
    assert not np.array_equal(assign_splits(groups, 1), assign_splits(groups, 2))
    rep = split_report(groups, assign_splits(groups, 1, (0.7, 0.15, 0.15)), (0.7, 0.15, 0.15))
    assert rep["samples"] == {"train": 350, "val": 75, "test": 75}


def test_dominant_group_and_empty_split_are_reported():
    groups = groups_of([90, 5, 5])
    rep = split_report(groups, assign_splits(groups, 0))
    assert any("largest group" in w for w in rep["warnings"])
    two = groups_of([10, 10])
    rep2 = split_report(two, assign_splits(two, 0))
    assert any("is empty" in w for w in rep2["warnings"])


def test_leakage_is_detected():
    rep = split_report(["a", "a", "b"], ["train", "test", "val"])
    assert rep["leaked_groups"] == ["a"] and not rep["leakage_free"]


@pytest.mark.parametrize("bad", [(0.8, 0.1), (0.5, 0.5, 0.5), (1.1, -0.05, -0.05)])
def test_invalid_fractions_rejected(bad):
    with pytest.raises(ValueError):
        assign_splits(["a"], 0, bad)


def test_stage1_hash_split_still_available():
    assert assign_split("abc", 3) == assign_split("abc", 3) in ("train", "val", "test")
    assert split_report([], np.array([], dtype="<U5"))["samples"] == {"train": 0, "val": 0, "test": 0}
