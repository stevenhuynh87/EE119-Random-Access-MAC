"""Metric definitions shared by the whole team (single source of truth)."""

from __future__ import annotations

import numpy as np

from macsim.core import SimResult

DELAY_PERCENTILE = 95


def throughput(result: SimResult) -> float:
    """Throughput S: successful frames per frame time."""
    return result.successes / result.duration


def collision_probability(result: SimResult) -> float:
    """Collided attempts divided by all attempts (0 if nothing was sent)."""
    if result.attempts == 0:
        return 0.0
    return result.collisions / result.attempts


def delay_mean(result: SimResult) -> float:
    """Mean access delay in frame times (NaN if no frame succeeded).

    Access delay: head of queue -> successful reception (see SimResult).
    """
    if result.access_delays.size == 0:
        return float("nan")
    return float(result.access_delays.mean())


def delay_p95(result: SimResult) -> float:
    """95th-percentile access delay in frame times (NaN if no success)."""
    if result.access_delays.size == 0:
        return float("nan")
    return float(np.percentile(result.access_delays, DELAY_PERCENTILE))


def jain_index(per_station: np.ndarray) -> float:
    """Jain's fairness index: (sum x)^2 / (n * sum x^2), between 1/n and 1."""
    x = np.asarray(per_station, dtype=float)
    denominator = x.size * float(np.sum(x**2))
    if denominator == 0:
        return float("nan")
    return float(np.sum(x) ** 2 / denominator)


def summarize(result: SimResult) -> dict[str, float]:
    """One CSV row in the team schema."""
    return {
        "protocol": result.protocol,
        "N": result.n_stations,
        "G": result.offered_load,
        "S": throughput(result),
        "collision_prob": collision_probability(result),
        "delay_mean": delay_mean(result),
        "delay_p95": delay_p95(result),
        "jain": jain_index(result.per_station_successes),
    }
