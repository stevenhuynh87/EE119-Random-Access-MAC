"""Saturation model of Bianchi (2000); CW denotes the window cardinality."""

from dataclasses import dataclass

from scipy.optimize import brentq

from macsim.core import DCF, DCFParams


@dataclass(frozen=True)
class Prediction:
    tau: float
    p: float
    throughput: float
    idle_probability: float
    success_probability: float
    collision_slot_probability: float


def max_stage(cw_min: int, cw_max: int) -> int:
    if cw_min < 2 or cw_max < cw_min or cw_max % cw_min:
        raise ValueError("CWmax must equal CWmin * 2**m")
    ratio = cw_max // cw_min
    if ratio & (ratio - 1):
        raise ValueError("CW ratio must be a power of two")
    return ratio.bit_length() - 1


def attempt_probability(p: float, cw_min: int, cw_max: int) -> float:
    """Geometric sum avoids the removable singularity at p=0.5."""
    m = max_stage(cw_min, cw_max)
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    return 2 / (cw_min + 1 + p * cw_min * sum((2 * p) ** i for i in range(m)))


def solve_timing(
    n_stations: int,
    cw_min: int,
    cw_max: int,
    frame_slots: int,
    success_slots: int,
    collision_slots: int,
) -> Prediction:
    """Throughput is successful frames per frame time; idle=1 backoff slot."""
    if n_stations < 1 or int(n_stations) != n_stations:
        raise ValueError("N must be a positive integer")
    if not 0 < frame_slots <= success_slots or collision_slots <= 0:
        raise ValueError("Invalid timings")

    def residual(p):
        tau = attempt_probability(p, cw_min, cw_max)
        return p - (1 - (1 - tau) ** (n_stations - 1))

    p = brentq(residual, 0, 1, xtol=1e-13)
    tau = attempt_probability(p, cw_min, cw_max)
    idle = (1 - tau) ** n_stations
    success = n_stations * tau * (1 - tau) ** (n_stations - 1)
    collision = max(0.0, 1 - idle - success)
    duration = idle + success * success_slots + collision * collision_slots
    return Prediction(tau, p, success * frame_slots / duration, idle, success, collision)


def solve(n_stations: int, params: DCFParams = DCF) -> Prediction:
    return solve_timing(
        n_stations,
        params.cw_min,
        params.cw_max,
        params.frame_slots,
        params.success_slots,
        params.collision_slots,
    )
