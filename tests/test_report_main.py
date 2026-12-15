import numpy as np
import pandas as pd
import pytest

from macsim import report_main
from macsim.core import CSV_COLUMNS


def _write(data_dir, name, protocol, extra=None):
    rows = []
    for n, g in ((50, 0.5), (50, 1.0), (2, 1.0), (100, 1.0)):
        for seed in (0, 1):
            rows.append(
                dict(
                    protocol=protocol,
                    N=n,
                    G=g,
                    seed=seed,
                    S=0.3 + 0.01 * seed,
                    collision_prob=0.2,
                    delay_mean=2.0,
                    delay_p95=5.0,
                    jain=0.9 + 0.01 * seed,
                )
            )
    df = pd.DataFrame(rows, columns=list(CSV_COLUMNS))
    if extra is not None:
        df["mode"] = extra
    df.to_csv(data_dir / name, index=False)


@pytest.fixture
def results(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write(data_dir, "aloha.csv", "slotted_aloha")
    _write(data_dir, "csma_1p.csv", "csma_1p")
    _write(data_dir, "csma_cd.csv", "csma_cd")
    _write(data_dir, "dcf.csv", "dcf", extra="load")
    return tmp_path


def test_run_writes_all_outputs(results):
    report_main.run(results, seeds=(0, 1))
    for name in ("comparison_S_vs_G", "comparison_collision_vs_N", "comparison_delay_vs_G"):
        assert (results / "figures" / f"{name}.png").stat().st_size > 0
    table = pd.read_csv(results / "data" / "comparison_jain.csv", index_col=0)
    assert table.loc["CSMA/CD", "100"] == pytest.approx(0.905)
    assert (results / "data" / "comparison_jain.md").exists()


def test_saturation_rows_are_ignored(results):
    data_dir = results / "data"
    sat = pd.read_csv(data_dir / "dcf.csv")
    sat["mode"], sat["G"], sat["S"] = "saturation", np.nan, 0.99
    pd.concat([pd.read_csv(data_dir / "dcf.csv"), sat]).to_csv(data_dir / "dcf.csv", index=False)
    df = report_main.load_results(data_dir)
    assert df[df.protocol == "dcf"].S.max() < 0.99


def test_missing_input_is_reported(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(FileNotFoundError):
        report_main.run(tmp_path)
