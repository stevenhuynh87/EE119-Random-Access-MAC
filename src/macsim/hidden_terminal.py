"""Two uplink stations, one AP, ideal links. Event-driven at backoff-slot resolution.
C5 basic timings are unchanged. Additional RTS/CTS lengths (3 slots each)
are explicit experimental assumptions, not group C5 parameters. RTS+SIFS
is vulnerable until AP reservation; ACK/CTS/NAV are ideal. No capture or
PHY errors. Failed DATA exchanges omit ACK timeout, consistent with C5 Tc.
"""

import math
from dataclasses import dataclass

import numpy as np

from macsim.bianchi import max_stage
from macsim.core import DCF, DCFParams, SimResult, slots_to_frame_times

RTS_SLOTS = 3
CTS_SLOTS = 3
INF = math.inf


@dataclass
class Station:
    queued: int = 0
    head: int = 0
    cw: int = 32
    backoff: int = 0
    difs: int = 0
    phase: str = "idle"
    end: float = INF
    failed: bool = False


def simulate_case(
    n_stations: int,
    offered_load: float,
    n_slots: int,
    seed: int,
    *,
    hidden: bool = True,
    rts_cts: bool = False,
    params: DCFParams = DCF
) -> SimResult:
    """Exactly two stations; n_slots is frame times, not backoff slots.
    Finite G uses Poisson new-frame arrivals. NaN means saturated. Access
    delay starts at head of queue and ends at ACK completion. Only completed
    attempts count; transmissions censored at the horizon are excluded.
    """
    if n_stations != 2 or n_slots <= 0 or int(n_slots) != n_slots:
        raise ValueError("This topology requires two stations and positive integer duration")
    saturated = math.isnan(offered_load)
    if not saturated and (not math.isfinite(offered_load) or offered_load < 0):
        raise ValueError("G must be nonnegative finite or NaN")
    max_stage(params.cw_min, params.cw_max)
    rng = np.random.default_rng(seed)
    stop = n_slots * params.frame_slots
    stations = [Station(cw=params.cw_min), Station(cw=params.cw_min)]
    successes = np.zeros(2, dtype=np.int64)
    delays = []
    attempts = failures = 0
    if saturated:
        arrivals = []
    else:
        count = rng.poisson(offered_load * n_slots)
        ticks = rng.integers(stop, size=count)
        owners = rng.integers(2, size=count)
        order = np.argsort(ticks, kind="stable")
        arrivals = list(zip(ticks[order].tolist(), owners[order].tolist(), strict=True))
    cursor = 0

    def reset(station, now, *, new_head=False):
        station.phase = "idle"
        station.end = INF
        station.failed = False
        station.difs = params.difs_slots
        station.backoff = int(rng.integers(station.cw))
        if new_head:
            station.head = now

    if saturated:
        for st in stations:
            st.queued = 1
            reset(st, 0, new_head=True)

    def blocked(i):
        other = stations[1 - i]
        return other.phase == "reserved" or (not hidden and other.phase == "tx")

    now = 0
    while now < stop:
        # Admit events at this timestamp and settle completions before new starts.
        for i, st in enumerate(stations):
            if st.end != now:
                continue
            if st.phase == "tx" and not st.failed:
                st.phase = "reserved"
                st.end = now + (
                    CTS_SLOTS
                    + params.sifs_slots
                    + params.frame_slots
                    + params.sifs_slots
                    + params.ack_slots
                    if rts_cts
                    else params.sifs_slots + params.ack_slots
                )
                continue
            attempts += 1
            if st.phase == "reserved":
                successes[i] += 1
                delays.append(slots_to_frame_times(now - st.head, params))
                st.cw = params.cw_min
                if not saturated:
                    st.queued -= 1
                reset(st, now, new_head=True)
            else:
                failures += 1
                st.cw = min(2 * st.cw, params.cw_max)
                reset(st, now)
        while cursor < len(arrivals) and arrivals[cursor][0] == now:
            _, i = arrivals[cursor]
            st = stations[i]
            if st.queued == 0:
                reset(st, now, new_head=True)
            st.queued += 1
            cursor += 1
        ready = [
            i
            for i, st in enumerate(stations)
            if st.queued
            and st.phase == "idle"
            and not blocked(i)
            and st.difs == 0
            and st.backoff == 0
        ]
        for i in ready:
            st = stations[i]
            st.phase = "tx"
            st.end = now + (RTS_SLOTS + params.sifs_slots if rts_cts else params.frame_slots)
            st.failed = False
        if all(st.phase == "tx" for st in stations):
            for st in stations:
                st.failed = True
        # Advance to next event, decrement eligible countdowns only while idle.
        next_time = min(stop, *(st.end for st in stations))
        if cursor < len(arrivals):
            next_time = min(next_time, arrivals[cursor][0])
        eligible = []
        for i, st in enumerate(stations):
            if not st.queued or st.phase != "idle":
                continue
            if blocked(i):
                st.difs = params.difs_slots
            else:
                eligible.append(st)
                next_time = min(next_time, now + st.difs + st.backoff)
        step = int(next_time - now)
        if step <= 0:
            raise RuntimeError("Event scheduler failed to advance")
        for st in eligible:
            idle_after_difs = max(0, step - st.difs)
            st.difs = max(0, st.difs - step)
            st.backoff = max(0, st.backoff - idle_after_difs)
        now += step
    # Include terminal completions exactly at the observation horizon.
    for i, st in enumerate(stations):
        if st.end == stop and st.phase == "reserved":
            attempts += 1
            successes[i] += 1
            delays.append(slots_to_frame_times(stop - st.head, params))
        elif st.end == stop and st.phase == "tx" and st.failed:
            attempts += 1
            failures += 1
    total = int(successes.sum())
    return SimResult(
        protocol="dcf_rts" if rts_cts else "dcf",
        n_stations=2,
        offered_load=offered_load,
        duration=float(n_slots),
        attempts=attempts,
        successes=total,
        collisions=failures,
        per_station_successes=successes,
        access_delays=np.asarray(delays, dtype=float),
    )


def simulate(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult:
    """C1 entry point: hidden topology, basic access."""
    return simulate_case(n_stations, offered_load, n_slots, seed)
