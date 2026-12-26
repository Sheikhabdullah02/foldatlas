"""Headless rendering: all modes, grids, comparisons, and graceful handling of invalid patterns."""
import numpy as np
import pytest

import matplotlib
from foldatlas.loader import Pattern
from foldatlas.render import MODES, render_to_array, save_comparison, save_grid, save_pattern
from foldatlas.validate import render_check
from tests.helpers import SQ_E, square

BAD = [Pattern(1, np.array([[0, 0], [np.nan, 1.0]]), np.array([[0, 1]])),
       Pattern(2, np.array([[0, 0], [1, 1.0]]), np.array([[0, 5]])),
       Pattern(3, np.zeros((0, 2)), np.zeros((0, 2), dtype=np.int64))]


def test_backend_is_headless():
    assert matplotlib.get_backend().lower() == "agg"


def test_render_check_valid_and_invalid():
    assert render_check(square())
    assert render_to_array(square(), size=64).shape == (64, 64)
    for p in BAD:
        assert render_check(p) is False  # no exception


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_writes_png(tmp_path, mode):
    save_grid([square(), square(5)] + BAD, tmp_path / "g.png", cols=3, mode=mode, title=mode)
    save_pattern(square(), tmp_path / "s.png", mode=mode)
    for f in ("g.png", "s.png"):
        assert (tmp_path / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_comparison_and_unknown_mode(tmp_path):
    other = Pattern(9, square().vertices * 4 + 2, SQ_E)
    save_comparison([(square(), other)], tmp_path / "c.png", labels=["a", "b"])
    assert (tmp_path / "c.png").stat().st_size > 0
    with pytest.raises(ValueError):
        save_grid([square()], tmp_path / "x.png", mode="mountain_valley")
