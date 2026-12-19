"""The seven tour-finding methods compared in the project.

Every function returns a ``Result``.  The anytime methods (random-restart hill
climbing, simulated annealing, the genetic and the memetic algorithm) take a
wall-clock ``budget`` in seconds and record a trace of (elapsed, best length).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import kernels as K
from .instance import Instance


@dataclass
class Result:
    length: int
    tour: np.ndarray
    seconds: float
    trace: list[tuple[float, int]] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _check(tour: np.ndarray, inst: Instance) -> int:
    """Validate that ``tour`` is a permutation and return its true length."""
    assert tour.shape[0] == inst.n and np.array_equal(np.sort(tour), np.arange(inst.n))
    return int(K.tour_length(tour, inst.D))


class _Trace:
    """Best-so-far bookkeeping shared by the anytime methods."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.best = None
        self.best_tour = None
        self.points: list[tuple[float, int]] = []

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def offer(self, length: int, tour: np.ndarray) -> None:
        if self.best is None or length < self.best:
            self.best = int(length)
            self.best_tour = tour.copy()
            self.points.append((self.elapsed(), self.best))


# --------------------------------------------------------------------------
# 1. Constructive heuristic
# --------------------------------------------------------------------------
def nearest_neighbor(inst: Instance, seed: int) -> Result:
    start = int(np.random.default_rng(seed).integers(inst.n))
    t0 = time.perf_counter()
    tour = K.nearest_neighbor(inst.D, start)
    dt = time.perf_counter() - t0
    return Result(_check(tour, inst), tour, dt, info={"start": start})


# --------------------------------------------------------------------------
# 2. Approximation algorithm (NetworkX reference implementation)
# --------------------------------------------------------------------------
def christofides(inst: Instance, seed: int = 0) -> Result:
    n = inst.n
    G = nx.Graph()
    D = inst.D
    G.add_weighted_edges_from((i, j, int(D[i, j])) for i in range(n) for j in range(i + 1, n))
    t0 = time.perf_counter()
    cycle = nx.approximation.christofides(G, weight="weight")
    dt = time.perf_counter() - t0
    tour = np.asarray(cycle[:-1], dtype=np.int32)
    return Result(_check(tour, inst), tour, dt)


# --------------------------------------------------------------------------
# 3. Hill climbing: steepest-descent 2-opt
# --------------------------------------------------------------------------
def hill_climb(inst: Instance, seed: int, start: str = "nn") -> Result:
    """A single steepest-descent run from a nearest-neighbour (or random) tour."""
    rng = np.random.default_rng(seed)
    if start == "nn":
        tour = K.nearest_neighbor(inst.D, int(rng.integers(inst.n)))
    else:
        tour = rng.permutation(inst.n).astype(np.int32)
    t0 = time.perf_counter()
    moves, _, _ = K.two_opt_steepest(tour, inst.D, np.iinfo(np.int64).max)
    dt = time.perf_counter() - t0
    return Result(_check(tour, inst), tour, dt, info={"moves": int(moves)})


def random_restart_hill_climb(inst: Instance, seed: int, budget: float) -> Result:
    """Restart steepest-descent 2-opt until the budget expires.

    Restarts use nearest-neighbour tours from distinct random start cities;
    once all n start cities are used, restarts use uniformly random tours.
    """
    rng = np.random.default_rng(seed)
    starts = rng.permutation(inst.n)
    tr = _Trace()
    restarts = 0
    chunk = max(1, 200_000 // inst.n)  # moves between clock checks
    while tr.elapsed() < budget:
        if restarts < inst.n:
            tour = K.nearest_neighbor(inst.D, int(starts[restarts]))
        else:
            tour = rng.permutation(inst.n).astype(np.int32)
        length = int(K.tour_length(tour, inst.D))
        done = False
        while not done and tr.elapsed() < budget:
            _, gain, done = K.two_opt_steepest(tour, inst.D, chunk)
            length -= int(gain)
        tr.offer(length, tour)
        restarts += 1
    assert _check(tr.best_tour, inst) == tr.best
    return Result(tr.best, tr.best_tour, tr.elapsed(), tr.points, {"restarts": restarts})


# --------------------------------------------------------------------------
# 4a. Simulated annealing
# --------------------------------------------------------------------------
SA_TAU0 = 0.5    # initial temperature, in units of the mean nearest-neighbour-tour edge
SA_TAUF = 0.01   # final temperature, same units


def _sa_setup(inst: Instance, seed: int):
    rng = np.random.default_rng(seed)
    K.seed_rng(seed)
    tour = K.nearest_neighbor(inst.D, int(rng.integers(inst.n)))
    pos = np.empty(inst.n, np.int32)
    K.inverse(tour, pos)
    length = int(K.tour_length(tour, inst.D))
    return tour, pos, length, length / inst.n


def simulated_annealing(
    inst: Instance,
    seed: int,
    budget: float,
    tau0: float = SA_TAU0,
    tauf: float = SA_TAUF,
    use_nbrs: bool = True,
) -> Result:
    """Budgeted SA with 2-opt moves and geometric cooling.

    The temperature falls geometrically from T0 to Tf over the budget:
    T(t) = T0 * (Tf / T0) ** (t / budget), i.e. a geometric schedule whose
    cooling rate is chosen so that it ends exactly when the time runs out.
    """
    tour, pos, cur, edge = _sa_setup(inst, seed)
    t_hi, t_lo = tau0 * edge, tauf * edge
    tr = _Trace()
    tr.offer(cur, tour)
    chain = 100 * inst.n
    moves = 0
    while True:
        el = tr.elapsed()
        if el >= budget:
            break
        temp = t_hi * (t_lo / t_hi) ** (el / budget)
        cur, _ = K.sa_chain(tour, pos, inst.D, inst.nbrs, use_nbrs, temp, chain, cur)
        moves += chain
        tr.offer(cur, tour)
    assert _check(tr.best_tour, inst) == tr.best
    return Result(tr.best, tr.best_tour, tr.elapsed(), tr.points, {"moves": moves})


def simulated_annealing_schedule(
    inst: Instance,
    seed: int,
    tau0: float,
    alpha: float,
    tauf: float = SA_TAUF,
    chain_factor: int = 100,
) -> Result:
    """Classical SA: ``chain_factor * n`` moves per temperature, T <- alpha * T.

    Runs until T drops below Tf; used for the parameter-sensitivity study,
    where running time is an outcome rather than an input.
    """
    tour, pos, cur, edge = _sa_setup(inst, seed)
    temp, t_lo = tau0 * edge, tauf * edge
    tr = _Trace()
    tr.offer(cur, tour)
    chain = chain_factor * inst.n
    steps = 0
    while temp > t_lo:
        cur, _ = K.sa_chain(tour, pos, inst.D, inst.nbrs, True, temp, chain, cur)
        tr.offer(cur, tour)
        temp *= alpha
        steps += 1
    assert _check(tr.best_tour, inst) == tr.best
    return Result(tr.best, tr.best_tour, tr.elapsed(), tr.points, {"steps": steps})


# --------------------------------------------------------------------------
# 4b. Genetic algorithm and its memetic variant
# --------------------------------------------------------------------------
def _initial_population(inst: Instance, rng: np.random.Generator, size: int, init: str) -> np.ndarray:
    """``nn``: nearest-neighbour tours from distinct start cities; ``random``: random tours."""
    pop = np.empty((size, inst.n), np.int32)
    starts = rng.permutation(inst.n)
    for k in range(size):
        if init == "nn" and k < inst.n:
            pop[k] = K.nearest_neighbor(inst.D, int(starts[k]))
        else:
            pop[k] = rng.permutation(inst.n)
    return pop


def genetic_algorithm(
    inst: Instance,
    seed: int,
    budget: float,
    pop_size: int = 100,
    p_cross: float = 0.9,
    p_mut: float = 0.3,
    t_size: int = 3,
    n_elite: int = 2,
    init: str = "nn",
) -> Result:
    """Generational GA with tournament selection, OX and inversion mutation."""
    rng = np.random.default_rng(seed)
    K.seed_rng(seed)
    tr = _Trace()
    pop = _initial_population(inst, rng, pop_size, init)
    fit = np.array([K.tour_length(t, inst.D) for t in pop], dtype=np.int64)
    new_pop, new_fit = np.empty_like(pop), np.empty_like(fit)
    used = np.zeros(inst.n, np.bool_)
    b = int(np.argmin(fit))
    tr.offer(int(fit[b]), pop[b])
    step = max(1, 200_000 // (pop_size * inst.n))  # generations between clock checks
    gens = 0
    while tr.elapsed() < budget:
        K.ga_generations(pop, fit, inst.D, step, p_cross, p_mut, t_size, n_elite, new_pop, new_fit, used)
        gens += step
        b = int(np.argmin(fit))
        tr.offer(int(fit[b]), pop[b])
    assert _check(tr.best_tour, inst) == tr.best
    return Result(tr.best, tr.best_tour, tr.elapsed(), tr.points, {"generations": gens})


def memetic_algorithm(
    inst: Instance,
    seed: int,
    budget: float,
    pop_size: int = 30,
    p_mut: float = 0.3,
    t_size: int = 2,
) -> Result:
    """Steady-state GA whose every individual is a 2-opt local optimum."""
    rng = np.random.default_rng(seed)
    K.seed_rng(seed)
    tr = _Trace()
    n = inst.n
    pop = _initial_population(inst, rng, pop_size, "nn")
    fit = np.empty(pop_size, np.int64)
    pos = np.empty(n, np.int32)
    dlb = np.zeros(n, np.uint8)
    for k in range(pop_size):
        K.inverse(pop[k], pos)
        dlb[:] = 0
        K.two_opt_neighbor(pop[k], pos, inst.D, inst.nbrs, dlb)
        fit[k] = K.tour_length(pop[k], inst.D)
        tr.offer(int(fit[k]), pop[k])
        if tr.elapsed() >= budget:
            # budget too small to finish initialisation: leave the rest unoptimised
            for r in range(k + 1, pop_size):
                fit[r] = K.tour_length(pop[r], inst.D)
            break
    child = np.empty(n, np.int32)
    used = np.zeros(n, np.bool_)
    step = max(1, 20_000 // n)  # offspring between clock checks
    children = 0
    while tr.elapsed() < budget:
        K.memetic_steps(pop, fit, inst.D, inst.nbrs, step, p_mut, t_size, child, pos, used, dlb)
        children += step
        b = int(np.argmin(fit))
        tr.offer(int(fit[b]), pop[b])
    assert _check(tr.best_tour, inst) == tr.best
    return Result(tr.best, tr.best_tour, tr.elapsed(), tr.points, {"offspring": children})


def warm_up() -> None:
    """Trigger JIT compilation of every kernel so it is never charged to a budget."""
    rng = np.random.default_rng(0)
    coords = rng.random((30, 2)) * 100
    from .instance import distance_matrix, neighbor_lists

    D = distance_matrix(coords)
    inst = Instance("warmup", coords, D, neighbor_lists(D, 5), 1)
    nearest_neighbor(inst, 0)
    hill_climb(inst, 0)
    random_restart_hill_climb(inst, 0, 0.01)
    simulated_annealing(inst, 0, 0.01)
    simulated_annealing(inst, 0, 0.01, use_nbrs=False)
    simulated_annealing_schedule(inst, 0, 1.0, 0.5)
    genetic_algorithm(inst, 0, 0.01)
    memetic_algorithm(inst, 0, 0.01, pop_size=5)


