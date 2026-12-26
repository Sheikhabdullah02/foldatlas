"""Graph view of a pattern, canonical hashes, and verified duplicate / structural grouping.

What each key actually guarantees (see docs/TECHNICAL_REPORT.md for the analysis):

* ``raw_hash``        - identical vertex coordinates and edges up to vertex/edge ordering.
* ``exact_hash``      - identical after centring on the centroid and uniform scaling
                        (translation + uniform-scale + ordering invariant; NOT rotation or
                        reflection invariant). Coordinates are rounded to `decimals` first, so
                        two copies that differ by noise straddling a rounding boundary can be
                        missed (false negative); no false positives beyond hash collisions
                        (128-bit digest, ~1e-25 collision chance at 8M records).
* ``rigid_hash``      - as exact_hash but also invariant to rotation and reflection: the pattern
                        is rotated so a farthest-from-centroid vertex lies on +x, in both
                        handednesses, and the smallest digest over all those candidates wins.
                        With decimals=3 it is the near-duplicate key (coordinates agree to
                        ~1e-3 of the pattern size); same rounding-boundary caveat as above.
* ``structural_hash`` - Weisfeiler-Lehman colour-refinement hash of the crease graph
                        (coordinates ignored). Isomorphic graphs ALWAYS share it, but
                        non-isomorphic graphs CAN share it too (e.g. a 6-cycle and two
                        triangles). It is therefore only a candidate key.
* ``StructuralGrouper`` - buckets by structural_hash, then verifies isomorphism with VF2
                        (networkx) against one representative per class, so a class id
                        means "verified isomorphic crease graph".
"""
import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from .loader import Pattern


def normalise_coords(v: np.ndarray) -> np.ndarray:
    """Centre on centroid, scale so the largest |coordinate| is 1 (translation/scale invariant)."""
    c = v - v.mean(axis=0)
    s = np.abs(c).max() if c.size else 0.0
    return c / s if s > 0 else c


def degrees(p: Pattern) -> np.ndarray:
    return np.bincount(p.edges.ravel(), minlength=len(p.vertices))


def _canonical_digest(v: np.ndarray, edges: np.ndarray) -> bytes:
    """Digest of (vertices sorted lexicographically, edges relabelled + sorted)."""
    v = v + 0.0  # +0.0 turns -0.0 into 0.0
    order = np.lexsort((v[:, 1], v[:, 0]))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    e = np.sort(rank[edges], axis=1)
    e = e[np.lexsort((e[:, 1], e[:, 0]))]
    return hashlib.sha1(np.ascontiguousarray(v[order]).tobytes() + e.astype(np.int64).tobytes()).digest()


def raw_hash(p: Pattern) -> str:
    """Exact geometric identity: same coordinates (bit-for-bit) and edges, any ordering."""
    return _canonical_digest(np.asarray(p.vertices, dtype=np.float64), p.edges).hex()[:32]


def exact_hash(p: Pattern, decimals: int = 6) -> str:
    """Normalised-geometry hash: invariant to vertex ordering, translation and uniform scale.
    (Name kept from stage 1; it is not invariant to rotation or reflection.)"""
    v = np.round(normalise_coords(np.asarray(p.vertices, dtype=np.float64)), decimals)
    return _canonical_digest(v, p.edges).hex()[:32]


def rigid_hash(p: Pattern, decimals: int = 6) -> str:
    """Normalised-geometry hash invariant to ordering, translation, uniform scale, rotation and
    reflection. Candidate frames: every vertex within 1e-6 of the max radius, mirrored or not."""
    v = normalise_coords(np.asarray(p.vertices, dtype=np.float64))
    v = v / max(np.linalg.norm(v, axis=1).max(), 1e-300)  # unit max radius, rotation invariant
    r = np.linalg.norm(v, axis=1)
    best = None
    for i in np.flatnonzero(r >= r.max() - 1e-6):
        c, s = v[i] / r[i]
        rot = v @ np.array([[c, -s], [s, c]])  # rotates v[i] onto +x
        for w in (rot, rot * [1, -1]):
            d = _canonical_digest(np.round(w, decimals), p.edges)
            best = d if best is None or d < best else best
    return best.hex()[:32]


def structural_hash(p: Pattern, iterations: Optional[int] = None) -> str:
    """Weisfeiler-Lehman topology hash (ignores coordinates). Refines until the colour
    partition stops changing (or `iterations` rounds if given). Equal hashes are a
    NECESSARY but not sufficient condition for isomorphism."""
    n = len(p.vertices)
    adj: List[List[int]] = [[] for _ in range(n)]
    for a, b in p.edges:
        adj[a].append(b)
        adj[b].append(a)
    labels = [str(len(a)) for a in adj]
    rounds = n if iterations is None else iterations
    n_classes = len(set(labels))
    for _ in range(rounds):
        new = [hashlib.sha1((labels[i] + "|" + ",".join(sorted(labels[j] for j in adj[i]))).encode()).hexdigest()[:16]
               for i in range(n)]
        stable = len(set(new)) == n_classes
        labels, n_classes = new, len(set(new))
        if iterations is None and stable:
            break
    return hashlib.sha1((f"{n}:{len(p.edges)}:" + ",".join(sorted(labels))).encode()).hexdigest()[:16]


def to_networkx(p: Pattern):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(len(p.vertices)))
    g.add_edges_from(map(tuple, np.asarray(p.edges).tolist()))
    return g


class StructuralGrouper:
    """Assigns verified-isomorphism class ids, streaming.

    For each WL bucket it keeps one representative graph per isomorphism class; a new
    pattern is compared (VF2) only against the representatives in its own bucket.
    Cost per pattern: one WL hash O(rounds * E log E) plus k VF2 checks, k = number of
    distinct classes sharing the WL hash (usually 1). Memory: one small graph per class.
    Class ids are assigned in first-seen order, so they are deterministic for a fixed
    input order."""

    def __init__(self, verify: bool = True):
        self.verify = verify
        self._reps: Dict[str, List[Tuple[str, object]]] = {}
        self.vf2_calls = 0
        self.wl_collisions = 0  # same WL hash, verified NOT isomorphic

    def assign(self, p: Pattern, wl: Optional[str] = None) -> Tuple[str, str, str]:
        """Return (wl_hash, class_id, status); status is 'new' (first of its WL bucket),
        'match' (verified isomorphic to an existing class) or 'wl_collision' (shares the
        WL hash with an existing class but is verified NOT isomorphic -> new class)."""
        import networkx as nx
        wl = wl or structural_hash(p)
        reps = self._get(wl)
        if not self.verify:
            if not reps:
                self._add(wl, f"{wl}-0", p)
                return wl, f"{wl}-0", "new"
            return wl, reps[0][0], "match"
        g = to_networkx(p)
        for cid, rg in reps:
            self.vf2_calls += 1
            if nx.is_isomorphic(g, rg):
                return wl, cid, "match"
        status = "wl_collision" if reps else "new"
        if reps:
            self.wl_collisions += 1
        cid = f"{wl}-{len(reps)}"
        self._add(wl, cid, p, g)
        return wl, cid, status

    # representative store; fullrun.py overrides these two to keep it on disk
    def _get(self, wl: str) -> List[Tuple[str, object]]:
        return self._reps.get(wl, [])

    def _add(self, wl: str, cid: str, p: Pattern, g=None) -> None:
        self._reps.setdefault(wl, []).append((cid, g))

    @property
    def n_classes(self) -> int:
        return sum(len(r) for r in self._reps.values())
