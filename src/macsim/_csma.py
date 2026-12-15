"""Shared engine for 1-persistent CSMA and CSMA/CD (Task 2).

Time runs in ticks of length a = t_prop / T_frame (core.CSMA.prop_delay).
Carrier sensing is ideal (no propagation delay in sensing), so collisions come
from stations that start in the same tick, mostly 1-persistent stations that
were all waiting for the channel to clear. Both protocols retransmit with the
same truncated binary exponential backoff, in contention slots of 2a, so the
only difference between them is collision detection. G counts new frames and
retransmissions (retry_debt), as in the textbook throughput formulas.
"""

import csv
from collections import deque
from heapq import heappop, heappush
from math import isfinite

import numpy as np

from macsim import core, metrics

SLOTS_PER_FRAME = round(1 / core.CSMA.prop_delay)  # ticks per frame time
CONTENTION_SLOT_TICKS = round(core.CSMA.contention_slot * SLOTS_PER_FRAME)  # 2a
COLLISION_CD_SLOTS = CONTENTION_SLOT_TICKS  # CSMA/CD aborts after one round trip
MAX_ATTEMPTS = core.CSMA.max_attempts
MAX_BACKOFF_EXPONENT = core.CSMA.max_backoff_exp
CSV_FIELDS = core.CSV_COLUMNS


def backoff_window(failures: int) -> int:
    """Truncated binary exponential backoff: r is drawn from [0, 2^k - 1], k = min(n, 10)."""
    return 1 << min(failures, MAX_BACKOFF_EXPONENT)


def advance(n_stations, attempts_source, stop, rng, collision_detection):
    """Process arrivals and transmissions at minislot resolution."""
    queues = [deque() for _ in range(n_stations)]
    retry_debt = [0] * n_stations
    hol_since = [0] * n_stations  # tick when the current head-of-line frame reached the head
    ready = []
    attempts = 0
    successes = np.zeros(n_stations, dtype=int)
    delays = []
    source = iter(attempts_source)
    arrival = next(source, None)
    channel_free_at = 0

    while arrival is not None or ready:
        next_event = stop
        if arrival is not None:
            next_event = arrival[0]
        if ready:
            next_event = min(next_event, ready[0][0])
        now = max(channel_free_at, next_event)
        if now >= stop:
            break

        # Admit arrivals up to the time when the channel can be used.
        while arrival is not None and arrival[0] <= now:
            arrival_tick, station = arrival
            if retry_debt[station]:
                retry_debt[station] -= 1
            else:
                queue = queues[station]
                if not queue:
                    hol_since[station] = arrival_tick
                    heappush(ready, (arrival_tick, station, 0))
                queue.append(arrival_tick)
            arrival = next(source, None)

        contenders = []
        while ready and ready[0][0] <= now:
            _, station, failures = heappop(ready)
            contenders.append((station, failures))

        if not contenders:
            continue

        collided = len(contenders) > 1
        busy_for = COLLISION_CD_SLOTS if collided and collision_detection else SLOTS_PER_FRAME
        channel_free_at = now + busy_for
        if channel_free_at > stop:
            break

        attempts += len(contenders)
        for station, failures in contenders:
            queue = queues[station]
            if collided:
                failures += 1
                if failures < MAX_ATTEMPTS:
                    window = backoff_window(failures)
                    wait = CONTENTION_SLOT_TICKS * int(rng.integers(window))
                    retry_debt[station] += 1
                    heappush(ready, (channel_free_at + wait, station, failures))
                    continue
                queue.popleft()
            else:
                successes[station] += 1
                queue.popleft()
                delays.append((channel_free_at - hol_since[station]) / SLOTS_PER_FRAME)

            if queue:
                hol_since[station] = channel_free_at
                heappush(ready, (channel_free_at, station, 0))

    return attempts, successes, np.asarray(delays, dtype=float)


def simulate_wired(
    protocol, n_stations, offered_load, n_slots, seed, *, collision_detection
) -> core.SimResult:
    if n_stations < 1 or n_slots < 1 or not isfinite(offered_load) or offered_load < 0:
        raise ValueError("N and n_slots must be positive, and G must be finite and nonnegative.")

    stop = n_slots * SLOTS_PER_FRAME
    rng = np.random.default_rng(seed)
    count = rng.poisson(offered_load * n_slots)
    ticks = rng.integers(stop, size=count)
    stations = rng.integers(n_stations, size=count)
    order = ticks.argsort(kind="stable")
    source = zip(ticks[order].tolist(), stations[order].tolist(), strict=True)

    attempts, successes, delays = advance(n_stations, source, stop, rng, collision_detection)
    successful = int(successes.sum())
    return core.SimResult(
        protocol=protocol,
        n_stations=n_stations,
        offered_load=offered_load,
        duration=float(n_slots),
        attempts=attempts,
        successes=successful,
        collisions=attempts - successful,
        per_station_successes=successes,
        access_delays=delays,
    )


def run_sweep(simulate, filename, out_dir, seeds) -> None:
    """Write one row per unique (N, G, seed)."""
    cases = dict.fromkeys(
        [(core.N_FOR_LOAD_SWEEP, float(g)) for g in core.SWEEP_LOADS]
        + [(n, float(g)) for n in core.SWEEP_N for g in core.LOADS_FOR_N_SWEEP]
    )
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    with (data_dir / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for seed in seeds:
            for n, g in cases:
                result = simulate(n, g, core.N_SLOTS, seed)
                values = metrics.summarize(result)
                row = {field: values[field] for field in CSV_FIELDS[4:]}
                writer.writerow(dict(protocol=result.protocol, N=n, G=g, seed=seed, **row))
