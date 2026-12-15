"""Task 1 experiment: ALOHA sweeps and validation against theory.

Outputs (called from run_all.py through run()):
- results/data/aloha.csv: one row per (protocol, N, G, seed) in CSV_COLUMNS order.
- results/figures/aloha_validation.png: simulated S vs. G over the closed forms.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from macsim import aloha, theory  # noqa: E402
from macsim.core import (  # noqa: E402
    CSV_COLUMNS,
    DEFAULT_SEEDS,
    LOADS_FOR_N_SWEEP,
    N_FOR_LOAD_SWEEP,
    N_SLOTS,
    SWEEP_LOADS,
    SWEEP_N,
    Simulator,
    mean_ci,
    run_seeds,
)
from macsim.metrics import summarize  # noqa: E402

SIMULATORS: dict[str, Simulator] = {
    "pure_aloha": aloha.simulate_pure,
    "slotted_aloha": aloha.simulate_slotted,
}
LABELS = {"pure_aloha": "Pure ALOHA", "slotted_aloha": "Slotted ALOHA"}
COLORS = {"pure_aloha": "tab:orange", "slotted_aloha": "tab:blue"}


def _rows(simulate: Simulator, n: int, g: float, seeds: Sequence[int]) -> list[dict]:
    results = run_seeds(simulate, seeds, n_stations=n, offered_load=g, n_slots=N_SLOTS)
    return [{**summarize(r), "seed": seed} for seed, r in zip(seeds, results, strict=True)]


def collect(seeds: Sequence[int]) -> pd.DataFrame:
    """Load sweep (N fixed) plus station sweep (G fixed), without duplicate points."""
    points = {(N_FOR_LOAD_SWEEP, g) for g in SWEEP_LOADS}
    points |= {(n, g) for n in SWEEP_N for g in LOADS_FOR_N_SWEEP}
    rows = []
    for simulate in SIMULATORS.values():
        for n, g in sorted(points):
            rows.extend(_rows(simulate, n, g, seeds))
    return pd.DataFrame(rows)[list(CSV_COLUMNS)]


def plot_validation(df: pd.DataFrame, path: Path) -> None:
    """Overlay simulated S (mean ± 95% CI) on the closed-form curves."""
    sweep = df[df.N == N_FOR_LOAD_SWEEP]
    g_fine = np.linspace(0, max(SWEEP_LOADS), 300)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.plot(
        g_fine,
        theory.pure_aloha(g_fine),
        color=COLORS["pure_aloha"],
        label="Pure ALOHA, theory  G·e^(−2G)",
    )
    ax.plot(
        g_fine,
        theory.slotted_aloha(g_fine),
        color=COLORS["slotted_aloha"],
        label="Slotted ALOHA, theory  G·e^(−G)",
    )
    for name in SIMULATORS:
        stats_by_g = sweep[sweep.protocol == name].groupby("G")["S"].apply(mean_ci)
        ax.errorbar(
            stats_by_g.index,
            [m for m, _ in stats_by_g],
            yerr=[h for _, h in stats_by_g],
            fmt="o",
            ms=4,
            color=COLORS[name],
            label=f"{LABELS[name]}, simulation (mean ± 95% CI)",
        )
    ax.annotate(
        "max 1/e ≈ 0.368 at G = 1",
        xy=(1, 1 / np.e),
        xytext=(1.5, 0.39),
        arrowprops={"arrowstyle": "->"},
        fontsize=8,
    )
    ax.annotate(
        "max 1/(2e) ≈ 0.184 at G = 0.5",
        xy=(0.5, 1 / (2 * np.e)),
        xytext=(0.9, 0.22),
        arrowprops={"arrowstyle": "->"},
        fontsize=8,
    )
    ax.set_xlabel("Offered load G (frames per frame time)")
    ax.set_ylabel("Throughput S (successful frames per frame time)")
    ax.set_title(f"ALOHA validation: simulation matches theory (N = {N_FOR_LOAD_SWEEP})")
    ax.set_ylim(0, 0.42)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def validation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Peak throughput: simulation vs. theory, for the report and slides."""
    sweep = df[df.N == N_FOR_LOAD_SWEEP]
    rows = []
    for name, g_peak, s_theory in (
        ("pure_aloha", 0.5, 1 / (2 * np.e)),
        ("slotted_aloha", 1.0, 1 / np.e),
    ):
        values = sweep[(sweep.protocol == name) & np.isclose(sweep.G, g_peak)]["S"]
        mean, half = mean_ci(values)
        rows.append(
            {
                "protocol": name,
                "G": g_peak,
                "S_theory": s_theory,
                "S_theory_finite_n": (
                    theory.slotted_aloha_finite(g_peak, N_FOR_LOAD_SWEEP)
                    if name == "slotted_aloha"
                    else s_theory
                ),
                "S_sim_mean": mean,
                "S_sim_ci95": half,
                "rel_error_pct": 100 * (mean - s_theory) / s_theory,
            }
        )
    return pd.DataFrame(rows)


def run(out_dir: Path, seeds: Sequence[int] = DEFAULT_SEEDS) -> None:
    """Entry point called by run_all.py."""
    data_dir, fig_dir = out_dir / "data", out_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = collect(seeds)
    df.to_csv(data_dir / "aloha.csv", index=False)
    validation_table(df).to_csv(data_dir / "aloha_validation.csv", index=False)
    plot_validation(df, fig_dir / "aloha_validation.png")


if __name__ == "__main__":
    run(Path("results"))
