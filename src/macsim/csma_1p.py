"""1-persistent CSMA without collision detection."""

from pathlib import Path

from macsim._csma import run_sweep, simulate_wired
from macsim.core import DEFAULT_SEEDS, SimResult


def simulate(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult:
    return simulate_wired(
        "csma_1p", n_stations, offered_load, n_slots, seed, collision_detection=False
    )


def run(out_dir: Path, seeds=DEFAULT_SEEDS) -> None:
    run_sweep(simulate, "csma_1p.csv", out_dir, seeds)
