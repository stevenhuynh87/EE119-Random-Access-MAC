import numpy as np
import pytest

from macsim import aloha, theory
from macsim.core import mean_ci
from macsim.metrics import collision_probability, jain_index, throughput


def test_theory_maxima():
    assert theory.pure_aloha(0.5) == pytest.approx(1 / (2 * np.e))
    assert theory.slotted_aloha(1.0) == pytest.approx(1 / np.e)


def test_jain_bounds():
    assert jain_index(np.array([5, 5, 5, 5])) == pytest.approx(1.0)
    assert jain_index(np.array([10, 0, 0, 0])) == pytest.approx(0.25)


def test_mean_ci_constant_data_has_zero_width():
    mean, half = mean_ci([2.0] * 10)
    assert mean == 2.0 and half == pytest.approx(0.0)


def test_counters_are_consistent():
    r = aloha.simulate_slotted(n_stations=10, offered_load=1.0, n_slots=5000, seed=1)
    assert r.successes + r.collisions == r.attempts
    assert r.per_station_successes.sum() == r.successes
    assert r.access_delays.size == r.successes


def test_same_seed_same_result():
    a = aloha.simulate_pure(20, 0.5, 5000, seed=7)
    b = aloha.simulate_pure(20, 0.5, 5000, seed=7)
    assert a.successes == b.successes


@pytest.mark.parametrize("g", [0.5, 1.0, 2.0])
def test_slotted_matches_finite_n_theory(g):
    r = aloha.simulate_slotted(n_stations=50, offered_load=g, n_slots=50_000, seed=0)
    assert throughput(r) == pytest.approx(theory.slotted_aloha_finite(g, 50), abs=0.01)


@pytest.mark.parametrize("g", [0.25, 0.5, 1.0])
def test_pure_matches_theory(g):
    r = aloha.simulate_pure(n_stations=50, offered_load=g, n_slots=50_000, seed=0)
    assert throughput(r) == pytest.approx(theory.pure_aloha(g), abs=0.01)


def test_collision_probability_grows_with_load():
    low = aloha.simulate_slotted(50, 0.2, 20_000, seed=3)
    high = aloha.simulate_slotted(50, 2.0, 20_000, seed=3)
    assert collision_probability(high) > collision_probability(low)


def test_csv_schema_and_grid():
    from macsim.core import CSV_COLUMNS, SWEEP_N
    from macsim.validation import collect

    df = collect(seeds=[0, 1])
    assert list(df.columns) == list(CSV_COLUMNS)
    assert set(SWEEP_N) <= set(df.N)
    assert not df.duplicated(["protocol", "N", "G", "seed"]).any()


def test_validation_peaks_within_two_percent():
    from macsim.validation import collect, validation_table

    table = validation_table(collect(seeds=range(10)))
    assert (table.rel_error_pct.abs() < 2.0).all()


def test_dcf_params_are_consistent():
    from macsim.core import DCF, slots_to_frame_times

    assert DCF.cw_min * 2**DCF.max_backoff_stage == DCF.cw_max
    assert DCF.success_slots > DCF.collision_slots > DCF.frame_slots
    assert slots_to_frame_times(DCF.frame_slots) == 1.0


def test_csma_params_are_consistent():
    from macsim.core import CSMA

    assert 0 < CSMA.prop_delay < 1
    assert CSMA.contention_slot == 2 * CSMA.prop_delay
    assert CSMA.max_attempts > CSMA.max_backoff_exp
