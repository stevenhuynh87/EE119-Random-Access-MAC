"""Task 3 tests: C5 timing, freezing, HOL delay, and shared schema."""

import math

import numpy as np
import pytest

from macsim import core, dcf, metrics
from macsim.dcf_experiment import CW_PAIRS, EXTRA, collect


def fixed(values):
    values = iter(values)

    def draw(window):
        v = next(values)
        assert 0 <= v < window
        return v

    return draw


def test_c5_timing():
    p = core.DCF
    assert (p.slot_us, p.sifs_slots, p.difs_slots) == (20, 1, 3)
    assert (p.frame_slots, p.ack_slots, p.success_slots, p.collision_slots) == (50, 10, 64, 53)
    assert (p.cw_min, p.cw_max) == (32, 1024)
    assert core.slots_to_frame_times(50) == 1


def test_binary_backoff():
    assert [dcf.increase_cw(w, 1024) for w in (32, 64, 512, 1024)] == [64, 128, 1024, 1024]


def test_single_success_exact_ack_boundary():
    a, s, p, d = dcf._engine(1, 64, 32, 1024, True, [], [], fixed([0, 0]))
    assert (a, s, p, d) == (1, 1, [1], [64])


def test_no_partial_exchange_counted():
    assert dcf._engine(1, 63, 32, 1024, True, [], [], fixed([0])) == (0, 0, [0], [])


def test_backoff_freezing():
    a, s, p, d = dcf._engine(2, 129, 32, 1024, True, [], [], fixed([0, 1, 31, 31]))
    assert (a, s, p, d) == (2, 2, [1, 1], [64, 129])


def test_collision_counts_and_retry():
    a, s, p, d = dcf._engine(2, 182, 32, 1024, True, [], [], fixed([0, 0, 0, 1, 31, 31]))
    assert (a, s, p, d) == (4, 2, [1, 1], [117, 182])


def test_head_of_queue_not_generation_delay():
    a, s, p, d = dcf._engine(1, 192, 32, 1024, False, [0, 1, 2], [0, 0, 0], fixed([0, 0, 0]))
    assert (a, s, p, d) == (3, 3, [3], [64, 64, 64])


def test_arrival_during_busy_channel():
    a, s, p, d = dcf._engine(2, 128, 32, 1024, False, [0, 20], [0, 1], fixed([0, 0]))
    assert (a, s, p, d) == (2, 2, [1, 1], [64, 108])


def test_zero_load():
    r = dcf.simulate(10, 0.0, 100, 0)
    assert r.attempts == r.successes == r.collisions == 0
    assert r.access_delays.size == 0
    assert math.isnan(metrics.delay_mean(r))
    assert math.isnan(metrics.jain_index(r.per_station_successes))


@pytest.mark.parametrize("g", [0.5, 3.0, float("nan")])
def test_result_invariants(g):
    r = dcf.simulate(20, g, 1000, 42)
    assert isinstance(r, core.SimResult)
    assert r.protocol == "dcf" and r.duration == 1000
    assert r.attempts == r.successes + r.collisions
    assert r.successes == r.per_station_successes.sum() == r.access_delays.size
    assert np.all(r.access_delays >= (50 + 1 + 10) / 50)
    assert 0 <= metrics.throughput(r) <= 1
    assert 0 <= metrics.collision_probability(r) <= 1
    assert 0 <= metrics.jain_index(r.per_station_successes) <= 1
    assert math.isnan(r.offered_load) if math.isnan(g) else r.offered_load == g


def test_reproducibility():
    a = dcf.simulate(20, 1.0, 1000, 17)
    b = dcf.simulate(20, 1.0, 1000, 17)
    assert (a.attempts, a.successes, a.collisions) == (b.attempts, b.successes, b.collisions)
    np.testing.assert_array_equal(a.per_station_successes, b.per_station_successes)
    np.testing.assert_array_equal(a.access_delays, b.access_delays)


def test_saturation_one_station():
    r = dcf.simulate(1, float("nan"), 1000, 0)
    assert r.collisions == 0 and r.successes > 0
    assert metrics.jain_index(r.per_station_successes) == 1


@pytest.mark.parametrize("g", [-1, math.inf, -math.inf])
def test_invalid_g(g):
    with pytest.raises(ValueError):
        dcf.simulate(10, g, 100, 0)


def test_invalid_cw():
    with pytest.raises(ValueError):
        dcf.simulate_case(10, 1, 100, 0, cw_min=32, cw_max=1000)


def test_schema_and_grid(monkeypatch):
    monkeypatch.setattr(core, "SWEEP_LOADS", (0.5, 1.0))
    monkeypatch.setattr(core, "SWEEP_N", (2, 50))
    load, sat = collect(seeds=(0, 1), n_slots=100)
    assert list(load.columns) == list(sat.columns) == [*core.CSV_COLUMNS, *EXTRA]
    assert len(load) == 8 and len(sat) == len(CW_PAIRS) * 2 * 2
    assert sat.G.isna().all() and (sat["mode"] == "saturation").all()
    assert (load["mode"] == "load").all()
    for df in (load, sat):
        assert (df.collisions == df.attempts - df.successes).all()
        np.testing.assert_allclose(df.S, df.successes / df.duration_frame_times)
        assert not df.duplicated(["N", "G", "seed", "cw_min", "cw_max", "mode"]).any()
