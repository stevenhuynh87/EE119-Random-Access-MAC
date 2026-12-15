import csv

import numpy as np
import pytest

from macsim import core, csma_1p, csma_cd
from macsim._csma import advance, backoff_window


@pytest.mark.parametrize("module", [csma_1p, csma_cd])
def test_zero_load_and_one_station(module):
    zero = module.simulate(4, 0, 100, 0)
    assert zero.attempts == zero.successes == zero.collisions == 0
    assert zero.access_delays.size == 0

    one = module.simulate(1, 0.6, 1_000, 1)
    assert one.attempts == one.successes > 0
    assert one.collisions == 0
    assert np.all(one.access_delays >= 1)
    assert one.per_station_successes.tolist() == [one.successes]


@pytest.mark.parametrize("module", [csma_1p, csma_cd])
def test_counting_and_seed_reproducibility(module):
    result = module.simulate(25, 1.2, 1_000, 23)
    repeated = module.simulate(25, 1.2, 1_000, 23)

    assert result.duration == 1_000
    assert result.collisions > 0
    assert result.attempts == result.successes + result.collisions
    assert result.successes == result.per_station_successes.sum()
    assert result.successes == len(result.access_delays)
    assert result.successes <= result.duration
    assert (result.attempts, result.successes) == (
        repeated.attempts,
        repeated.successes,
    )
    np.testing.assert_array_equal(result.per_station_successes, repeated.per_station_successes)
    np.testing.assert_array_equal(result.access_delays, repeated.access_delays)


def test_waiting_stations_transmit_together_when_channel_clears():
    source = [(0, 0), (2, 1), (8, 2)]
    attempts, successes, delays = advance(3, source, 32, np.random.default_rng(0), False)
    assert attempts == 3
    assert successes.tolist() == [1, 0, 0]
    assert delays.tolist() == [1.0]


class FixedBackoff:
    def __init__(self, draws):
        self.draws = iter(draws)

    def integers(self, upper):
        value = next(self.draws)
        assert 0 <= value < upper
        return value


def test_collision_detection_releases_channel_earlier():
    source = [(0, 0), (0, 1)]
    cd = advance(2, source, 34, FixedBackoff([0, 1]), True)
    basic = advance(2, source, 34, FixedBackoff([0, 1]), False)

    assert cd[0] == 4
    assert cd[1].tolist() == [1, 1]
    assert cd[2].tolist() == [18 / 16, 34 / 16]
    assert basic[0] == 3
    assert basic[1].tolist() == [1, 0]


def test_arrival_before_future_retry_is_not_delayed_to_retry_tick():
    # Stations 0 and 1 collide at tick 0 (no CD: channel busy until 16) and back off
    # r = 1 contention slot (2 ticks). Station 2 arrives at 15 and, being
    # 1-persistent, sends at 16, before the retries at 18.
    source = [(0, 0), (0, 1), (15, 2)]
    result = advance(3, source, 31, FixedBackoff([1, 1]), False)
    assert result[0] == 2
    assert result[2].size == 0

    result = advance(3, source, 32, FixedBackoff([1, 1]), False)
    assert result[0] == 3
    assert result[1].tolist() == [0, 0, 1]
    assert result[2].tolist() == [17 / 16]


def test_new_arrival_precedes_backed_off_stations():
    source = [(0, 0), (0, 1), (2, 2)]
    result = advance(3, source, 18, FixedBackoff([1, 1]), True)
    assert result[1].tolist() == [0, 0, 1]
    assert result[2].tolist() == [1.0]


def test_retry_debits_fresh_source_opportunity():
    source = [(0, 0), (0, 1), (5, 0), (5, 1)]
    attempts, successes, _ = advance(2, source, 80, FixedBackoff([0, 1]), True)
    assert attempts == 4
    assert successes.tolist() == [1, 1]


def test_binary_backoff_window_and_retry_limit():
    assert [backoff_window(k) for k in (1, 2, 3, 10, 16)] == [2, 4, 8, 1024, 1024]

    attempts, successes, _ = advance(2, [(0, 0), (0, 1)], 100, FixedBackoff([0] * 30), True)
    assert attempts == 32
    assert not successes.any()


@pytest.mark.parametrize("module", [csma_1p, csma_cd])
def test_csv_schema_and_sweep(tmp_path, monkeypatch, module):
    monkeypatch.setattr(core, "N_SLOTS", 100)
    monkeypatch.setattr(core, "SWEEP_LOADS", (0.5, 1.0))
    monkeypatch.setattr(core, "SWEEP_N", (2, 50))

    module.run(tmp_path, seeds=(3, 4))
    protocol = module.__name__.split(".")[-1]
    with (tmp_path / "data" / f"{protocol}.csv").open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)
        assert reader.fieldnames == [
            "protocol",
            "N",
            "G",
            "seed",
            "S",
            "collision_prob",
            "delay_mean",
            "delay_p95",
            "jain",
        ]

    assert len(rows) == 8
    assert {
        (row["protocol"], int(row["N"]), float(row["G"]), int(row["seed"])) for row in rows
    } == {(protocol, n, g, seed) for n in (2, 50) for g in (0.5, 1.0) for seed in (3, 4)}


def test_delay_counts_from_head_of_queue_not_arrival():
    # Station 0 gets two frames at tick 0; the second waits in the queue during the
    # first transmission (16 ticks), so its access delay is one frame time, not two.
    source = [(0, 0), (0, 0)]
    _, successes, delays = advance(1, source, 64, np.random.default_rng(0), True)
    assert successes.tolist() == [2]
    assert delays.tolist() == [1.0, 1.0]


def test_parameters_come_from_core_csma():
    from macsim import _csma

    assert _csma.SLOTS_PER_FRAME == round(1 / core.CSMA.prop_delay)
    assert _csma.CONTENTION_SLOT_TICKS == round(core.CSMA.contention_slot * _csma.SLOTS_PER_FRAME)
    assert _csma.MAX_ATTEMPTS == core.CSMA.max_attempts
    assert _csma.MAX_BACKOFF_EXPONENT == core.CSMA.max_backoff_exp


def test_backoff_waits_whole_contention_slots():
    # One collision, draws r = 1 for both: retries start 2a = 2 ticks after the CD abort.
    attempts, successes, delays = advance(2, [(0, 0), (0, 1)], 100, FixedBackoff([1, 0]), True)
    assert successes.tolist() == [1, 1]
    assert attempts == 4
