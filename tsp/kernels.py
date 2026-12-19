"""Inner loops of all search algorithms, JIT-compiled with Numba.

Everything here operates on plain arrays: a tour is an int32 permutation,
``pos`` is its inverse (pos[tour[i]] == i), ``D`` the distance matrix and
``nbrs`` the nearest-neighbour lists.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def seed_rng(seed):
    """Seed Numba's private random generator (separate from NumPy's)."""
    np.random.seed(seed)


@njit(cache=True)
def tour_length(tour, D):
    n = tour.shape[0]
    total = 0
    for i in range(n - 1):
        total += D[tour[i], tour[i + 1]]
    return total + D[tour[n - 1], tour[0]]


@njit(cache=True)
def inverse(tour, pos):
    for i in range(tour.shape[0]):
        pos[tour[i]] = i


# --------------------------------------------------------------------------
# Constructive heuristic
# --------------------------------------------------------------------------
@njit(cache=True)
def nearest_neighbor(D, start):
    n = D.shape[0]
    visited = np.zeros(n, np.bool_)
    tour = np.empty(n, np.int32)
    cur = start
    tour[0] = cur
    visited[cur] = True
    for k in range(1, n):
        best = -1
        best_d = np.iinfo(np.int64).max
        for j in range(n):
            if not visited[j] and D[cur, j] < best_d:
                best_d = D[cur, j]
                best = j
        tour[k] = best
        visited[best] = True
        cur = best
    return tour


# --------------------------------------------------------------------------
# 2-opt, steepest descent over the full O(n^2) neighbourhood (hill climbing)
# --------------------------------------------------------------------------
@njit(cache=True)
def two_opt_steepest(tour, D, max_moves):
    """Apply the best improving 2-opt move until none exists.

    Stops early after ``max_moves`` moves so the caller can check the clock.
    Returns (moves applied, total improvement, reached a local optimum?).
    """
    n = tour.shape[0]
    moves = 0
    gain = 0
    while moves < max_moves:
        best = 0
        bi = -1
        bj = -1
        for i in range(n - 2):
            a = tour[i]
            b = tour[i + 1]
            dab = D[a, b]
            # the pair (0, n-1) shares city tour[0] and is not a valid move
            j_end = n - 1 if i == 0 else n
            for j in range(i + 2, j_end):
                c = tour[j]
                d = tour[j + 1] if j + 1 < n else tour[0]
                delta = D[a, c] + D[b, d] - dab - D[c, d]
                if delta < best:
                    best = delta
                    bi = i
                    bj = j
        if bi < 0:
            return moves, gain, True
        lo = bi + 1
        hi = bj
        while lo < hi:
            tmp = tour[lo]
            tour[lo] = tour[hi]
            tour[hi] = tmp
            lo += 1
            hi -= 1
        gain -= best
        moves += 1
    return moves, gain, False


# --------------------------------------------------------------------------
# Array reversal shared by neighbour-list 2-opt and simulated annealing
# --------------------------------------------------------------------------
@njit(cache=True)
def reverse_path(tour, pos, i, j):
    """Reverse the cyclic run of positions i..j (inclusive).

    Reversing the complementary run yields the same undirected tour, so the
    shorter of the two is reversed.
    """
    n = tour.shape[0]
    inner = j - i
    if inner < 0:
        inner += n
    inner += 1
    if 2 * inner > n:
        ni = j + 1
        nj = i - 1
        i = ni if ni < n else 0
        j = nj if nj >= 0 else n - 1
        inner = n - inner
    for _ in range(inner // 2):
        ci = tour[i]
        cj = tour[j]
        tour[i] = cj
        pos[cj] = i
        tour[j] = ci
        pos[ci] = j
        i += 1
        if i == n:
            i = 0
        j -= 1
        if j < 0:
            j = n - 1


# --------------------------------------------------------------------------
# 2-opt with neighbour lists and don't-look bits (used inside the memetic GA)
# --------------------------------------------------------------------------
@njit(cache=True)
def two_opt_neighbor(tour, pos, D, nbrs, dlb):
    """First-improvement 2-opt restricted to nearest-neighbour candidates.

    ``dlb[c] == 0`` marks city c as active.  Returns the total improvement.
    """
    n = tour.shape[0]
    K = nbrs.shape[1]
    gain = 0
    active = True
    while active:
        active = False
        for a in range(n):
            if dlb[a]:
                continue
            improved = True
            while improved:
                improved = False
                # successor edge (a, b): try replacing it by (a, c)
                pa = pos[a]
                b = tour[pa + 1] if pa + 1 < n else tour[0]
                dab = D[a, b]
                for k in range(K):
                    c = nbrs[a, k]
                    dac = D[a, c]
                    if dac >= dab:
                        break
                    pc = pos[c]
                    d = tour[pc + 1] if pc + 1 < n else tour[0]
                    delta = dac + D[b, d] - dab - D[c, d]
                    if delta < 0:
                        reverse_path(tour, pos, pos[b], pc)
                        dlb[b] = 0
                        dlb[c] = 0
                        dlb[d] = 0
                        gain -= delta
                        improved = True
                        break
                if improved:
                    active = True
                    continue
                # predecessor edge (b, a)
                pa = pos[a]
                b = tour[pa - 1] if pa > 0 else tour[n - 1]
                dab = D[a, b]
                for k in range(K):
                    c = nbrs[a, k]
                    dac = D[a, c]
                    if dac >= dab:
                        break
                    pc = pos[c]
                    d = tour[pc - 1] if pc > 0 else tour[n - 1]
                    delta = dac + D[b, d] - dab - D[c, d]
                    if delta < 0:
                        reverse_path(tour, pos, pa, pos[d])
                        dlb[b] = 0
                        dlb[c] = 0
                        dlb[d] = 0
                        gain -= delta
                        improved = True
                        break
                if improved:
                    active = True
            dlb[a] = 1
    return gain


# --------------------------------------------------------------------------
# Simulated annealing: one Markov chain at a fixed temperature
# --------------------------------------------------------------------------
@njit(cache=True)
def sa_chain(tour, pos, D, nbrs, use_nbrs, T, n_moves, cur_len):
    """Propose ``n_moves`` random 2-opt moves with Metropolis acceptance.

    With ``use_nbrs`` the second city is drawn from the neighbour list of the
    first; otherwise it is drawn uniformly.  Returns (new length, accepted).
    """
    n = tour.shape[0]
    K = nbrs.shape[1]
    accepted = 0
    for _ in range(n_moves):
        a = np.random.randint(n)
        if use_nbrs:
            c = nbrs[a, np.random.randint(K)]
        else:
            c = np.random.randint(n)
            if c == a:
                continue
        pa = pos[a]
        pc = pos[c]
        if np.random.random() < 0.5:
            b = tour[pa + 1] if pa + 1 < n else tour[0]
            d = tour[pc + 1] if pc + 1 < n else tour[0]
            if b == c or d == a:
                continue
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            if delta <= 0 or np.random.random() < np.exp(-delta / T):
                reverse_path(tour, pos, pos[b], pc)
                cur_len += delta
                accepted += 1
        else:
            b = tour[pa - 1] if pa > 0 else tour[n - 1]
            d = tour[pc - 1] if pc > 0 else tour[n - 1]
            if b == c or d == a:
                continue
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            if delta <= 0 or np.random.random() < np.exp(-delta / T):
                reverse_path(tour, pos, pa, pos[d])
                cur_len += delta
                accepted += 1
    return cur_len, accepted


# --------------------------------------------------------------------------
# Genetic operators
# --------------------------------------------------------------------------
@njit(cache=True)
def order_crossover(p1, p2, child, used):
    """Order crossover (OX): keep a slice of p1, fill the rest in p2's order."""
    n = p1.shape[0]
    i = np.random.randint(n)
    j = np.random.randint(n)
    if i > j:
        i, j = j, i
    used[:] = False
    for k in range(i, j + 1):
        child[k] = p1[k]
        used[p1[k]] = True
    w = j + 1 if j + 1 < n else 0
    r = w
    for _ in range(n):
        c = p2[r]
        if not used[c]:
            child[w] = c
            w += 1
            if w == n:
                w = 0
        r += 1
        if r == n:
            r = 0


@njit(cache=True)
def inversion_mutation(tour):
    """Reverse a uniformly random slice (a random 2-opt move)."""
    n = tour.shape[0]
    i = np.random.randint(n)
    j = np.random.randint(n)
    if i > j:
        i, j = j, i
    while i < j:
        tmp = tour[i]
        tour[i] = tour[j]
        tour[j] = tmp
        i += 1
        j -= 1


@njit(cache=True)
def tournament(fit, size):
    best = np.random.randint(fit.shape[0])
    for _ in range(size - 1):
        k = np.random.randint(fit.shape[0])
        if fit[k] < fit[best]:
            best = k
    return best


@njit(cache=True)
def ga_generations(pop, fit, D, n_gens, p_cross, p_mut, t_size, n_elite, new_pop, new_fit, used):
    """Generational GA: tournament selection, OX, inversion mutation, elitism."""
    P = pop.shape[0]
    for _ in range(n_gens):
        order = np.argsort(fit)
        for e in range(n_elite):
            new_pop[e, :] = pop[order[e], :]
            new_fit[e] = fit[order[e]]
        for k in range(n_elite, P):
            p1 = tournament(fit, t_size)
            if np.random.random() < p_cross:
                p2 = tournament(fit, t_size)
                order_crossover(pop[p1], pop[p2], new_pop[k], used)
            else:
                new_pop[k, :] = pop[p1, :]
            if np.random.random() < p_mut:
                inversion_mutation(new_pop[k])
            new_fit[k] = tour_length(new_pop[k], D)
        pop[:, :] = new_pop
        fit[:] = new_fit


@njit(cache=True)
def memetic_steps(pop, fit, D, nbrs, n_children, p_mut, t_size, child, cpos, used, dlb):
    """Steady-state memetic GA: every offspring is driven to a 2-opt optimum.

    The child replaces the worst individual when it is better than it and its
    length is not already present (a cheap duplicate filter).
    Returns the number of offspring accepted into the population.
    """
    P = pop.shape[0]
    accepted = 0
    for _ in range(n_children):
        p1 = tournament(fit, t_size)
        p2 = tournament(fit, t_size)
        while p2 == p1:
            p2 = np.random.randint(P)
        order_crossover(pop[p1], pop[p2], child, used)
        if np.random.random() < p_mut:
            inversion_mutation(child)
        inverse(child, cpos)
        dlb[:] = 0
        two_opt_neighbor(child, cpos, D, nbrs, dlb)
        length = tour_length(child, D)
        worst = 0
        duplicate = False
        for k in range(P):
            if fit[k] > fit[worst]:
                worst = k
            if fit[k] == length:
                duplicate = True
        if not duplicate and length < fit[worst]:
            pop[worst, :] = child
            fit[worst] = length
            accepted += 1
    return accepted
