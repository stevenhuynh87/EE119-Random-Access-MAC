import numpy as np
import pytest

from macsim import bianchi
from macsim.core import DCF, SWEEP_N


def test_group_window_convention():
    assert bianchi.max_stage(DCF.cw_min, DCF.cw_max) == 5
    with pytest.raises(ValueError):
        bianchi.max_stage(31, 1023)


def test_half_probability_is_finite():
    assert np.isfinite(bianchi.attempt_probability(0.5, 32, 1024))


def test_single_station_closed_form():
    p = bianchi.solve(1)
    assert p.p == pytest.approx(0)
    assert p.tau == pytest.approx(2 / 33)
    assert p.throughput == pytest.approx(50 / (64 + 15.5))


@pytest.mark.parametrize("n", SWEEP_N)
def test_fixed_point_and_normalization(n):
    p = bianchi.solve(n)
    assert p.p == pytest.approx(1 - (1 - p.tau) ** (n - 1), abs=1e-10)
    assert p.tau == pytest.approx(bianchi.attempt_probability(p.p, 32, 1024))
    assert (
        p.idle_probability + p.success_probability + p.collision_slot_probability
        == pytest.approx(1)
    )
    assert 0 < p.throughput <= 50 / 64
