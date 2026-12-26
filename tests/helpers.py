"""Shared small fixtures (synthetic, hand-made geometry)."""
import numpy as np

from foldatlas.loader import Pattern
from foldatlas.schema import SchemaConfig

CFG = SchemaConfig(n_vertices_key="n_vertices", n_edges_key="n_edges")
SQ_V = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
SQ_E = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])


def square(idx=0):
    return Pattern(idx, SQ_V.copy(), SQ_E.copy())


def pat(v, e, idx=0):
    return Pattern(idx, np.asarray(v, dtype=float), np.asarray(e, dtype=np.int64))


def permuted(p, seed=0, idx=1):
    """Same pattern with vertices relabelled, edges reordered and edge directions flipped."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(p.vertices))
    inv = np.argsort(perm)
    e = inv[p.edges][rng.permutation(len(p.edges))]
    flip = rng.random(len(e)) < 0.5
    e[flip] = e[flip][:, ::-1]
    return Pattern(idx, p.vertices[perm], e)


def cycle(n):
    return [[i, (i + 1) % n] for i in range(n)]


def circle(n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.cos(t), np.sin(t)]
