"""Pure and slotted ALOHA simulators.

Model (both protocols):
- N stations share one channel; every frame lasts 1 frame time.
- Offered load G counts new frames and retransmissions together, as in the
  textbook throughput formulas.
- Stations are saturated: each always has a frame waiting.
- Access delay of a successful frame = time since the same station's previous
  success (or since t = 0), in frame times. With saturated stations this is the
  team definition: head of queue -> successful reception.
"""

from __future__ import annotations

import numpy as np

from macsim.core import SimResult


def _access_delays(stations: np.ndarray, times: np.ndarray, n_stations: int) -> np.ndarray:
    """Delay from each station's previous success to its next success."""
    last_success = np.zeros(n_stations)
    delays = np.empty(times.size)
    for i, (station, t) in enumerate(zip(stations, times, strict=True)):
        delays[i] = t - last_success[station]
        last_success[station] = t
    return delays


def simulate_slotted(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult:
    """Slotted ALOHA: each station sends in each slot with probability G/N."""
    rng = np.random.default_rng(seed)
    p = min(offered_load / n_stations, 1.0)
    sends = rng.random((n_slots, n_stations)) < p  # sends[slot, station]
    senders_per_slot = sends.sum(axis=1)
    success_slots = senders_per_slot == 1

    slots, stations = np.nonzero(sends[success_slots])
    slot_index = np.flatnonzero(success_slots)[slots]
    finish_times = slot_index + 1.0  # frame ends at the end of its slot

    attempts = int(senders_per_slot.sum())
    successes = int(success_slots.sum())
    return SimResult(
        protocol="slotted_aloha",
        n_stations=n_stations,
        offered_load=offered_load,
        duration=float(n_slots),
        attempts=attempts,
        successes=successes,
        collisions=attempts - successes,
        per_station_successes=np.bincount(stations, minlength=n_stations),
        access_delays=_access_delays(stations, finish_times, n_stations),
    )


def simulate_pure(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult:
    """Pure ALOHA: frames start at Poisson times with total rate G.

    A frame succeeds only if no other frame starts within 1 frame time before
    or after it (vulnerable time = 2 frame times).
    """
    rng = np.random.default_rng(seed)
    duration = float(n_slots)
    n_frames = rng.poisson(offered_load * duration)
    starts = np.sort(rng.uniform(0.0, duration, n_frames))
    stations = rng.integers(0, n_stations, n_frames)

    gap_before = np.diff(starts, prepend=-np.inf)
    gap_after = np.diff(starts, append=np.inf)
    ok = (gap_before >= 1.0) & (gap_after >= 1.0)

    ok_stations = stations[ok]
    successes = int(ok.sum())
    return SimResult(
        protocol="pure_aloha",
        n_stations=n_stations,
        offered_load=offered_load,
        duration=duration,
        attempts=int(n_frames),
        successes=successes,
        collisions=int(n_frames) - successes,
        per_station_successes=np.bincount(ok_stations, minlength=n_stations),
        access_delays=_access_delays(ok_stations, starts[ok] + 1.0, n_stations),
    )
