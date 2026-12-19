"""Experiment harness.

    python -m tsp.experiments tune          # parameter tuning on two instances
    python -m tsp.experiments main          # all methods x all instances x 10 seeds
    python -m tsp.experiments budget        # anytime methods at five time budgets
    python -m tsp.experiments sensitivity   # SA cooling rate x initial temperature
    python -m tsp.experiments christofides  # the (slow, deterministic) baseline

Each experiment writes ``results/<name>.json``: a list of flat records, one
per run.  Runs are distributed over worker processes; every worker compiles
the kernels before any timed run starts.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from . import algorithms as A
from .instance import INSTANCES, load

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEEDS = list(range(10))
TUNE_SEEDS = [100, 101, 102]          # disjoint from the evaluation seeds
WORKERS = 4                           # one per performance core
MS_PER_CITY = 10.0                    # standard budget of the anytime methods


def budget(n: int, scale: float = 1.0) -> float:
    return MS_PER_CITY * 1e-3 * n * scale


def run_task(task: dict) -> dict:
    """Execute one run described by ``task`` and return it with the outcome."""
    params = dict(task.get("params", {}))
    inst = load(task["inst"], params.pop("k", 10))
    method, seed = task["method"], task["seed"]
    if method == "nn":
        r = A.nearest_neighbor(inst, seed)
    elif method == "christofides":
        r = A.christofides(inst)
    elif method == "2opt":
        r = A.hill_climb(inst, seed)
    elif method == "2opt_random":
        r = A.hill_climb(inst, seed, start="random")
    elif method == "rr2opt":
        r = A.random_restart_hill_climb(inst, seed, task["budget"])
    elif method == "sa":
        r = A.simulated_annealing(inst, seed, task["budget"], **params)
    elif method == "ga":
        r = A.genetic_algorithm(inst, seed, task["budget"], **params)
    elif method == "ma":
        r = A.memetic_algorithm(inst, seed, task["budget"], **params)
    elif method == "sa_schedule":
        r = A.simulated_annealing_schedule(inst, seed, **params)
    else:
        raise ValueError(method)
    out = dict(task)
    out.update(
        n=inst.n,
        length=r.length,
        gap=inst.gap(r.length),
        seconds=r.seconds,
        info=r.info,
        trace=[(round(t, 5), length) for t, length in r.trace],
    )
    return out


def run_all(name: str, tasks: list[dict], workers: int = WORKERS) -> list[dict]:
    t0 = time.time()
    # longest runs first so the pool stays balanced
    tasks = sorted(tasks, key=lambda t: -t.get("budget", 0.0))
    with mp.get_context("spawn").Pool(workers, initializer=A.warm_up) as pool:
        records = []
        for i, rec in enumerate(pool.imap_unordered(run_task, tasks), 1):
            records.append(rec)
            if i % 50 == 0 or i == len(tasks):
                print(f"[{name}] {i}/{len(tasks)} runs, {time.time() - t0:.0f}s", flush=True)
    RESULTS.mkdir(exist_ok=True)
    records.sort(key=lambda r: (r["n"], r["method"], json.dumps(r.get("params", {}), sort_keys=True),
                                r.get("scale", 1.0), r["seed"]))
    (RESULTS / f"{name}.json").write_text(json.dumps(records))
    print(f"[{name}] wrote {len(records)} records in {time.time() - t0:.0f}s")
    return records


# --------------------------------------------------------------------------
def exp_main() -> list[dict]:
    tasks = []
    for name in INSTANCES:
        n = load(name).n
        for seed in SEEDS:
            for m in ("nn", "2opt", "2opt_random"):
                tasks.append(dict(inst=name, method=m, seed=seed))
            for m in ("rr2opt", "sa", "ga", "ma"):
                tasks.append(dict(inst=name, method=m, seed=seed, budget=budget(n)))
    return run_all("main", tasks)


def exp_budget() -> list[dict]:
    tasks = []
    for name in ("kroA100", "pcb442", "pr1002"):
        n = load(name).n
        for scale in (1 / 64, 1 / 16, 1 / 4, 1.0, 4.0):
            for seed in SEEDS:
                for m in ("rr2opt", "sa", "ga", "ma"):
                    tasks.append(dict(inst=name, method=m, seed=seed, scale=scale, budget=budget(n, scale)))
    return run_all("budget", tasks)


def exp_sensitivity() -> list[dict]:
    tasks = []
    for name in ("kroA100", "pcb442"):
        for tau0 in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            for alpha in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
                for seed in SEEDS:
                    tasks.append(dict(inst=name, method="sa_schedule", seed=seed,
                                      params=dict(tau0=tau0, alpha=alpha, chain_factor=10)))
    return run_all("sensitivity", tasks)


def exp_christofides() -> list[dict]:
    # Deterministic, so one run per instance; run serially for clean timings.
    tasks = [dict(inst=name, method="christofides", seed=0) for name in INSTANCES]
    return run_all("christofides", tasks, workers=1)


def exp_tune() -> list[dict]:
    """One-factor-at-a-time tuning around the default configuration."""
    configs: list[tuple[str, dict]] = []
    for tau0 in (0.25, 0.5, 1.0, 2.0):
        for tauf in (0.003, 0.01, 0.03):
            configs.append(("sa", dict(tau0=tau0, tauf=tauf)))
    # These three were run when tau0 = 1.0 was still the default (stored without it).
    configs += [("sa", dict(k=5, tau0=1.0)), ("sa", dict(k=20, tau0=1.0)), ("sa", dict(use_nbrs=False, tau0=1.0))]
    for pop in (50, 100, 200):
        for p_mut in (0.1, 0.3, 0.6):
            configs.append(("ga", dict(pop_size=pop, p_mut=p_mut)))
    configs += [("ga", dict(init="random")), ("ga", dict(p_cross=0.6)), ("ga", dict(t_size=5))]
    for pop in (10, 30, 60):
        for p_mut in (0.0, 0.3, 1.0):
            configs.append(("ma", dict(pop_size=pop, p_mut=p_mut)))
    configs += [("ma", dict(k=5)), ("ma", dict(k=20))]
    tasks = []
    for name in ("a280", "pcb442"):
        n = load(name).n
        for method, params in configs:
            for seed in TUNE_SEEDS:
                tasks.append(dict(inst=name, method=method, seed=seed, budget=budget(n), params=params))
    return run_all("tune", tasks)


EXPERIMENTS = {
    "tune": exp_tune,
    "main": exp_main,
    "budget": exp_budget,
    "sensitivity": exp_sensitivity,
    "christofides": exp_christofides,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    args = parser.parse_args()
    for exp in (EXPERIMENTS if args.experiment == "all" else [args.experiment]):
        EXPERIMENTS[exp]()
