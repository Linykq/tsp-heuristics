# TSP heuristics: constructive, approximation, and local search methods

CSCI 4511 final project. Seven tour-finding methods are compared on eight
Euclidean TSPLIB instances (51 to 1,002 cities) against the proven optimal
tour lengths:

| Family | Method |
|---|---|
| Constructive heuristic | nearest neighbor |
| Approximation algorithm | Christofides (NetworkX) |
| Hill climbing | steepest-descent 2-opt, single run and with random restarts |
| Stochastic local search | simulated annealing, genetic algorithm, memetic algorithm |

The final report is [report/main.pdf](report/main.pdf).

## Layout

```
tsp/instance.py     TSPLIB parser, distance matrix, neighbor lists, known optima
tsp/kernels.py      Numba-compiled inner loops (NN, 2-opt, SA chain, GA operators)
tsp/algorithms.py   the seven methods, with wall-clock budgets and traces
tsp/experiments.py  experiment harness (multiprocessing) -> results/*.json
tsp/analysis.py     tables, figures and results/summary.txt
tsp/selfcheck.py    correctness checks (2-opt local optimality, bookkeeping)
data/tsplib/        the eight .tsp instance files
results/            raw records of every run
figures/            PDF figures used in the report
report/             LaTeX source and compiled PDF of the report
```

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

```bash
.venv/bin/python -m tsp.experiments all
```

```bash
.venv/bin/python -m tsp.analysis
```

```bash
cd report && tectonic main.tex
```

`python -m tsp.selfcheck` verifies the kernels against a brute-force scan.
`figures/scaling.pdf` and `figures/trace.pdf` are supplementary plots that
were left out of the report for space.

`experiments all` runs the tuning, main, budget, sensitivity and Christofides
experiments (about 35 minutes on a 4-performance-core laptop). The anytime
methods are given wall-clock budgets, so tour lengths vary slightly between
machines; seeds make everything else reproducible.

## Data

Instances are from TSPLIB (G. Reinelt, *TSPLIB — A Traveling Salesman Problem
Library*, ORSA Journal on Computing 3(4), 1991), using the `EUC_2D` rounded
Euclidean distance.
