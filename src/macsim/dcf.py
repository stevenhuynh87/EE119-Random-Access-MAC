"""Task 3 - Tran Anh Duy (EEEEIU23007): C1-C8 basic-access DCF.
Event-driven slot engine with a frozen contention clock during busy periods.
Unlimited queues/retries, ideal carrier sensing, no PHY errors or RTS/CTS.
"""

import math
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from macsim.core import DCF, DEFAULT_SEEDS, SimResult, slots_to_frame_times


def increase_cw(cw: int, cw_max: int) -> int:
    """Window cardinality doubles after a collision, up to CWmax."""
    return min(2 * cw, cw_max)


def _engine(n, horizon, cw_min, cw_max, saturated, arrival_times, arrival_stations, draw):
    """Run in physical slots. draw(W) returns an integer in [0, W-1]."""
    cw = [cw_min] * n
    pending = [int(saturated)] * n
    head = [0] * n
    per_station = [0] * n
    delays = []
    deadlines = []
    attempts = successes = 0
    idle_clock = 0
    time = 0

    def schedule(station):
        heappush(deadlines, (idle_clock + draw(cw[station]), station))

    if saturated:
        for station in range(n):
            schedule(station)
    index = 0
    count = len(arrival_times)

    def admit(until):
        nonlocal index
        while index < count and arrival_times[index] <= until:
            station = arrival_stations[index]
            if pending[station] == 0:
                head[station] = arrival_times[index]
                schedule(station)
            pending[station] += 1
            index += 1

    # Initial DIFS, then exactly one DIFS after each completed exchange.
    # The C5 Ts/Tc already include DIFS; do not charge it twice.
    time = min(DCF.difs_slots, horizon)
    admit(time)
    success_busy = DCF.success_slots - DCF.difs_slots
    collision_busy = DCF.collision_slots - DCF.difs_slots
    while time < horizon:
        next_arrival = arrival_times[index] if index < count else horizon
        next_tx = time + deadlines[0][0] - idle_clock if deadlines else horizon
        event = min(next_arrival, next_tx, horizon)
        idle_clock += event - time
        time = event
        if time >= horizon:
            break
        admit(time)
        if not deadlines or deadlines[0][0] > idle_clock:
            continue
        ready = []
        while deadlines and deadlines[0][0] == idle_clock:
            ready.append(heappop(deadlines)[1])
        success = len(ready) == 1
        busy = success_busy if success else collision_busy
        if time + busy > horizon:
            break  # Incomplete exchanges are excluded from counters.
        attempts += len(ready)
        time += busy
        admit(time)  # Idle clock stays frozen for the whole busy interval.
        if success:
            station = ready[0]
            successes += 1
            per_station[station] += 1
            delays.append(time - head[station])  # ACK end, in physical slots.
            cw[station] = cw_min
            if not saturated:
                pending[station] -= 1
            if pending[station]:
                head[station] = time  # Next frame reaches HOL at ACK end.
                schedule(station)
        else:
            for station in ready:
                cw[station] = increase_cw(cw[station], cw_max)
                schedule(station)
        time = min(time + DCF.difs_slots, horizon)
        admit(time)
    return attempts, successes, per_station, delays


def simulate_case(n_stations, offered_load, n_slots, seed, *, cw_min=DCF.cw_min, cw_max=DCF.cw_max):
    """Run one configuration; CW parameters are cardinalities."""
    if n_stations < 1 or n_slots < 1 or int(n_stations) != n_stations or int(n_slots) != n_slots:
        raise ValueError("N and duration must be positive integers")
    saturated = math.isnan(offered_load)
    if not saturated and (not math.isfinite(offered_load) or offered_load < 0):
        raise ValueError("G must be nonnegative finite or NaN")
    if cw_min < 2 or cw_max < cw_min or cw_max % cw_min:
        raise ValueError("Invalid CW cardinalities")
    ratio = cw_max // cw_min
    if ratio & (ratio - 1):
        raise ValueError("CWmax/CWmin must be a power of two")
    rng = np.random.default_rng(seed)
    horizon = int(n_slots) * DCF.frame_slots
    if saturated:
        arrival_times, arrival_stations = [], []
    else:
        count = rng.poisson(offered_load * n_slots)
        arrival_times = sorted(rng.integers(horizon, size=count).tolist())
        arrival_stations = rng.integers(n_stations, size=count).tolist()
    # Batch the independent uniform random draws for speed. For power-of-two
    # cardinalities, floor(U*W) is uniform on [0, W-1].
    draws = iter(())

    def draw(window):
        nonlocal draws
        u = next(draws, None)
        if u is None:
            draws = iter(rng.random(8192).tolist())
            u = next(draws)
        return int(u * window)

    attempts, successes, per_station, delays = _engine(
        int(n_stations), horizon, cw_min, cw_max, saturated, arrival_times, arrival_stations, draw
    )
    return SimResult(
        protocol="dcf",
        n_stations=int(n_stations),
        offered_load=float(offered_load),
        duration=float(n_slots),
        attempts=attempts,
        successes=successes,
        collisions=attempts - successes,
        per_station_successes=np.asarray(per_station, dtype=int),
        access_delays=slots_to_frame_times(np.asarray(delays, dtype=float)),
    )


def simulate(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult:
    """Team interface; G is new-frame rate, NaN means saturation."""
    return simulate_case(n_stations, offered_load, n_slots, seed)


def run(out_dir: Path, seeds=DEFAULT_SEEDS) -> None:
    """Entry point for Chi's run_all.py; the experiment module owns output."""
    from macsim.dcf_experiment import run as experiment_run

    experiment_run(out_dir, seeds)
