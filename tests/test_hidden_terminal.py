import numpy as np
import pytest

from macsim import bianchi, hidden_terminal, metrics
from macsim.core import DCF, SimResult


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("rts", [False, True])
@pytest.mark.parametrize("g", [float("nan"), 0.7])
def test_counters_units_and_repeatability(hidden, rts, g):
    args = (2, g, 500, 4)
    a = hidden_terminal.simulate_case(*args, hidden=hidden, rts_cts=rts)
    b = hidden_terminal.simulate_case(*args, hidden=hidden, rts_cts=rts)
    assert isinstance(a, SimResult)
    assert a.duration == 500
    assert a.attempts == a.successes + a.collisions
    assert a.successes == a.per_station_successes.sum() == a.access_delays.size
    assert 0 <= metrics.throughput(a) <= 1
    assert np.all(
        a.access_delays >= (DCF.frame_slots + DCF.sifs_slots + DCF.ack_slots) / DCF.frame_slots
    )
    assert a.attempts == b.attempts and a.collisions == b.collisions
    np.testing.assert_array_equal(a.per_station_successes, b.per_station_successes)
    np.testing.assert_array_equal(a.access_delays, b.access_delays)


def test_zero_load():
    r = hidden_terminal.simulate(2, 0, 500, 0)
    assert r.attempts == r.successes == r.collisions == 0
    assert np.isnan(metrics.delay_mean(r))


def test_two_station_topology():
    with pytest.raises(ValueError):
        hidden_terminal.simulate(3, 0.5, 100, 0)


def test_visible_control_agrees_with_theory():
    r = hidden_terminal.simulate_case(2, float("nan"), 20_000, 0, hidden=False)
    assert metrics.throughput(r) == pytest.approx(bianchi.solve(2).throughput, abs=0.025)


def test_rts_hidden_improves_throughput_in_c5_example():
    a = hidden_terminal.simulate_case(2, float("nan"), 20_000, 0)
    b = hidden_terminal.simulate_case(2, float("nan"), 20_000, 0, rts_cts=True)
    assert metrics.throughput(b) > metrics.throughput(a)
