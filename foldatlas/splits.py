"""Leakage-safe train/val/test split by group (O1.4).

A group is the unit that must never be divided between splits (by default a verified
isomorphism class of the crease graph, see graph.StructuralGrouper).

`assign_splits` (used by the pipeline) is a deterministic greedy balancer: groups are
taken largest first (ties broken by a seeded hash) and each goes to the split furthest
below its target. With few large groups, hash-based assignment (`assign_split`, kept
from stage 1 for streaming use) can miss the target proportions badly; the greedy
method keeps sample proportions close to the targets while still never splitting a group."""
import hashlib
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

SPLITS = ("train", "val", "test")


def _check_fractions(fractions: Sequence[float]) -> None:
    if len(fractions) != 3 or any(f < 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError(f"fractions must be 3 non-negative numbers summing to 1, got {fractions}")


def _u(seed: int, key: str) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % 10_000 / 10_000


def assign_split(group_key: str, seed: int, fractions=(0.8, 0.1, 0.1)) -> str:
    """Stateless hash split of one group (stage-1 method; fine for many small groups)."""
    _check_fractions(fractions)
    h = _u(seed, group_key)
    if h < fractions[0]:
        return "train"
    return "val" if h < fractions[0] + fractions[1] else "test"


def assign_splits(groups: Sequence[str], seed: int, fractions=(0.8, 0.1, 0.1)) -> np.ndarray:
    """Split label per sample such that every group lands in exactly one split."""
    _check_fractions(fractions)
    sizes = Counter(groups)
    order = sorted(sizes, key=lambda g: (-sizes[g], _u(seed, g), g))
    target = np.array(fractions) * len(groups)
    filled = np.zeros(3)
    where: Dict[str, str] = {}
    for g in order:
        k = int(np.argmax(target - filled))  # biggest remaining deficit (first wins ties)
        where[g] = SPLITS[k]
        filled[k] += sizes[g]
    return np.array([where[g] for g in groups], dtype="<U5")


def split_report(groups: Sequence[str], splits: Sequence[str], fractions=(0.8, 0.1, 0.1),
                 tolerance: float = 0.05) -> dict:
    """Counts, group counts, achieved fractions, leakage check and warnings."""
    n = len(groups)
    counts = Counter(splits)
    gsets = {s: {g for g, sp in zip(groups, splits) if sp == s} for s in SPLITS}
    leaked = sorted(set.union(*[gsets[a] & gsets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))]))
    warnings: List[str] = []
    achieved = {s: (counts[s] / n if n else 0.0) for s in SPLITS}
    for s, f in zip(SPLITS, fractions):
        if f > 0 and counts[s] == 0:
            warnings.append(f"split '{s}' is empty")
        elif abs(achieved[s] - f) > tolerance:
            warnings.append(f"split '{s}' has {achieved[s]:.3f} of samples, target {f}")
    sizes = Counter(groups)
    largest = max(sizes.values()) if sizes else 0
    if n and largest / n > min(f for f in fractions if f > 0):
        warnings.append(f"largest group holds {largest / n:.3f} of samples: bigger than the smallest split target")
    return {
        "samples": {s: counts[s] for s in SPLITS},
        "groups": {s: len(gsets[s]) for s in SPLITS},
        "achieved_fractions": {s: round(achieved[s], 4) for s in SPLITS},
        "target_fractions": dict(zip(SPLITS, fractions)),
        "n_groups": len(sizes), "largest_group_size": largest,
        "leaked_groups": leaked, "leakage_free": not leaked,
        "warnings": warnings,
    }
