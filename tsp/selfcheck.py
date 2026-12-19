"""Correctness checks for the kernels.

    python -m tsp.selfcheck

Verifies on every instance that (1) steepest 2-opt ends in a tour with no
improving 2-opt move according to an independent NumPy scan of all pairs,
(2) the neighbour-list 2-opt with full-length lists does the same and keeps
its position array consistent, (3) incremental length bookkeeping in simulated
annealing matches a recomputation, and (4) order crossover returns permutations.
"""
from __future__ import annotations

import numpy as np

from . import algorithms as A
from . import kernels as K
from .instance import INSTANCES, load, neighbor_lists


def best_two_opt_delta(tour: np.ndarray, D: np.ndarray) -> int:
    """Most negative 2-opt gain over all pairs of tour edges (0 if none improves)."""
    n = len(tour)
    succ = np.roll(tour, -1)
    a, b, c, d = tour[:, None], succ[:, None], tour[None, :], succ[None, :]
    delta = D[a, c].astype(np.int64) + D[b, d] - D[a, b] - D[c, d]
    i, j = np.indices((n, n))
    delta[(i == j) | (succ[i] == tour[j]) | (succ[j] == tour[i])] = 0
    return int(delta.min())


def main() -> None:
    A.warm_up()
    for name in INSTANCES:
        inst = load(name)
        n = inst.n
        # (1) steepest descent reaches a true 2-opt local minimum
        r = A.hill_climb(inst, 0)
        assert best_two_opt_delta(r.tour, inst.D) == 0, name
        # (2) neighbour-list 2-opt with complete lists is also 2-optimal
        tour = K.nearest_neighbor(inst.D, 0)
        pos = np.empty(n, np.int32)
        K.inverse(tour, pos)
        before = int(K.tour_length(tour, inst.D))
        gain = int(K.two_opt_neighbor(tour, pos, inst.D, neighbor_lists(inst.D, n - 1), np.zeros(n, np.uint8)))
        assert np.array_equal(pos[tour], np.arange(n)), name
        assert before - gain == int(K.tour_length(tour, inst.D)), name
        assert best_two_opt_delta(tour, inst.D) == 0, name
        # (3) simulated annealing keeps an exact running length
        K.seed_rng(0)
        cur, _ = K.sa_chain(tour, pos, inst.D, inst.nbrs, True, 5.0, 200_000, int(K.tour_length(tour, inst.D)))
        assert cur == int(K.tour_length(tour, inst.D)) and np.array_equal(pos[tour], np.arange(n)), name
        # (4) order crossover yields permutations
        rng = np.random.default_rng(0)
        child, used = np.empty(n, np.int32), np.zeros(n, np.bool_)
        for _ in range(100):
            K.order_crossover(rng.permutation(n).astype(np.int32), rng.permutation(n).astype(np.int32), child, used)
            assert np.array_equal(np.sort(child), np.arange(n)), name
        print(f"{name:9s} ok")
    print("all checks passed")


if __name__ == "__main__":
    main()
