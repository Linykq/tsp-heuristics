"""TSPLIB instance loading and the shared problem representation.

An instance is represented by
  * ``coords``  -- (n, 2) float array of city coordinates,
  * ``D``       -- (n, n) int32 matrix of TSPLIB EUC_2D distances,
  * ``nbrs``    -- (n, K) int32 matrix; row i lists the K nearest cities of i,
                   closest first (used to prune the 2-opt neighbourhood).
A tour is a permutation of 0..n-1 stored as an int32 array.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tsplib"

# Proven optimal tour lengths published with TSPLIB (Reinelt, 1991).
OPTIMA = {
    "eil51": 426,
    "berlin52": 7542,
    "kroA100": 21282,
    "ch150": 6528,
    "a280": 2579,
    "pcb442": 50778,
    "rat783": 8806,
    "pr1002": 259045,
}

# The eight benchmark instances, ordered by size.
INSTANCES = ["eil51", "berlin52", "kroA100", "ch150", "a280", "pcb442", "rat783", "pr1002"]

N_NEIGHBORS = 10


@dataclass(frozen=True)
class Instance:
    name: str
    coords: np.ndarray
    D: np.ndarray
    nbrs: np.ndarray
    optimum: int

    @property
    def n(self) -> int:
        return self.coords.shape[0]

    def gap(self, length: float) -> float:
        """Percentage excess of ``length`` over the proven optimum."""
        return 100.0 * (length - self.optimum) / self.optimum


def parse_tsplib(path: Path) -> np.ndarray:
    """Read the NODE_COORD_SECTION of an EUC_2D TSPLIB file."""
    coords: list[tuple[float, float]] = []
    dimension = None
    in_coords = False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        if in_coords:
            parts = line.split()
            if len(parts) < 3:
                break
            coords.append((float(parts[1]), float(parts[2])))
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "DIMENSION":
            dimension = int(value)
        elif key == "EDGE_WEIGHT_TYPE" and value != "EUC_2D":
            raise ValueError(f"{path.name}: only EUC_2D instances are supported, got {value}")
        elif key == "NODE_COORD_SECTION":
            in_coords = True
    if dimension is None or len(coords) != dimension:
        raise ValueError(f"{path.name}: expected {dimension} cities, read {len(coords)}")
    return np.asarray(coords, dtype=np.float64)


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    """TSPLIB EUC_2D convention: Euclidean distance rounded to the nearest integer."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.floor(np.sqrt((diff**2).sum(axis=2)) + 0.5).astype(np.int32)


def neighbor_lists(D: np.ndarray, k: int = N_NEIGHBORS) -> np.ndarray:
    """For every city, its k nearest other cities in order of increasing distance."""
    n = D.shape[0]
    k = min(k, n - 1)
    masked = D.astype(np.int64) + np.diag(np.full(n, np.iinfo(np.int64).max // 2))
    return np.argsort(masked, axis=1, kind="stable")[:, :k].astype(np.int32)


@lru_cache(maxsize=None)
def load(name: str, k: int = N_NEIGHBORS) -> Instance:
    coords = parse_tsplib(DATA_DIR / f"{name}.tsp")
    D = distance_matrix(coords)
    return Instance(name, coords, D, neighbor_lists(D, k), OPTIMA[name])
