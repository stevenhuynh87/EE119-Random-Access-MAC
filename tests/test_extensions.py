import json

import numpy as np
import pandas as pd

from macsim import core, extensions


def fixture_csv(folder):
    # Synthetic test fixture only; never published as Duy's simulation.
    meta = dict(
        slot_us=20,
        sifs_slots=1,
        difs_slots=3,
        frame_slots=50,
        ack_slots=10,
        success_slots=64,
        collision_slots=53,
        duration_frame_times=20000,
        cw_convention="cardinality",
        traffic="saturation",
        retry_limit=None,
        throughput_unit="frames/frame_time",
        delay_unit="frame_time",
        rts_cts=False,
    )
    (folder / "dcf_parameters.json").write_text(json.dumps(meta))
    rows = [
        dict(
            protocol="dcf",
            N=n,
            G=np.nan,
            seed=seed,
            S=0.5,
            collision_prob=0.2,
            delay_mean=2.0,
            delay_p95=3.0,
            jain=0.9,
            cw_min=32,
            cw_max=1024,
            mode="saturation",
        )
        for n in core.SWEEP_N
        for seed in (0, 1)
    ]
    pd.DataFrame(rows).to_csv(folder / "dcf_saturation.csv", index=False)


def test_official_gate_accepts_valid_schema(tmp_path):
    fixture_csv(tmp_path)
    d, _ = extensions.read_official(tmp_path, [0, 1])
    assert d is not None and len(d) == 12
    assert "S_theory" in d


def test_official_gate_rejects_legacy_timing(tmp_path):
    fixture_csv(tmp_path)
    path = tmp_path / "dcf_parameters.json"
    m = json.loads(path.read_text())
    m["slot_us"] = 9
    path.write_text(json.dumps(m))
    d, reason = extensions.read_official(tmp_path, [0, 1])
    assert d is None and "slot_us" in reason


def test_official_gate_rejects_missing_seed(tmp_path):
    fixture_csv(tmp_path)
    path = tmp_path / "dcf_saturation.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    d, reason = extensions.read_official(tmp_path, [0, 1])
    assert d is None and "Incomplete" in reason


def test_run_schema_and_missing_input(tmp_path, monkeypatch):
    monkeypatch.setattr(extensions, "N_SLOTS", 100)
    extensions.run(tmp_path, seeds=(0, 1))
    for path in (tmp_path / "data").glob("*.csv"):
        assert list(pd.read_csv(path).columns[:9]) == list(core.CSV_COLUMNS)
    h = pd.read_csv(tmp_path / "data/task4_hidden_terminal.csv")
    assert len(h) == 8 and set(h.seed) == {0, 1}
    assert h.G.isna().all()
    assert not json.loads((tmp_path / "task4_status.json").read_text())["task3_comparison"]
    assert not (tmp_path / "data/task4_bianchi_validation.csv").exists()
