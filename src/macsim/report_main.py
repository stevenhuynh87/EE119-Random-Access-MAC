"""Task 2 comparison figures and tables across all five protocols.

Reads the CSVs written by the protocol modules (run it last in run_all.py):
aloha.csv, csma_1p.csv, csma_cd.csv and dcf.csv (mode == "load").

Outputs:
- figures/comparison_S_vs_G.png          throughput vs offered load, N = 50
- figures/comparison_collision_vs_N.png  collision probability vs N, G = 1.0
- figures/comparison_delay_vs_G.png      access delay (mean and p95) vs load, N = 50
- data/comparison_jain.csv, data/comparison_jain.md  Jain's index table

Note on G: ALOHA and the CSMA family count retransmissions in G (textbook
convention); DCF uses the arrival rate of new frames. Figure captions say so.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from macsim import theory  # noqa: E402
from macsim.core import (  # noqa: E402
    DEFAULT_SEEDS,
    N_FOR_LOAD_SWEEP,
    SWEEP_N,
    mean_ci,
)

SOURCES = ("aloha.csv", "csma_1p.csv", "csma_cd.csv", "dcf.csv")
PROTOCOLS = {
    "pure_aloha": ("Pure ALOHA", "tab:orange", "o"),
    "slotted_aloha": ("Slotted ALOHA", "tab:blue", "s"),
    "csma_1p": ("1-persistent CSMA", "tab:green", "^"),
    "csma_cd": ("CSMA/CD", "tab:red", "D"),
    "dcf": ("802.11 DCF (CSMA/CA)", "tab:purple", "v"),
}
G_NOTE = "G: ALOHA and CSMA count retransmissions; DCF counts new frames only."
JAIN_G = 1.0


def load_results(data_dir: Path) -> pd.DataFrame:
    """Concatenate the standard-schema rows of every protocol (DCF: load mode only)."""
    frames = []
    for name in SOURCES:
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run the protocol modules first")
        df = pd.read_csv(path)
        if "mode" in df.columns:
            df = df[df["mode"] == "load"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df[df.protocol.isin(PROTOCOLS)]


def summarize(df: pd.DataFrame, by: Sequence[str], keys: Sequence[str]) -> pd.DataFrame:
    """Mean and 95% CI half-width of each metric, per group (over seeds)."""
    rows = []
    for group, sub in df.groupby(list(by)):
        row = dict(zip(by, group if isinstance(group, tuple) else (group,), strict=True))
        for key in keys:
            row[f"{key}_mean"], row[f"{key}_ci95"] = mean_ci(sub[key].dropna())
        rows.append(row)
    return pd.DataFrame(rows)


def _errorbar(ax, sub: pd.DataFrame, x: str, key: str, protocol: str) -> None:
    label, color, marker = PROTOCOLS[protocol]
    sub = sub.sort_values(x)
    ax.errorbar(
        sub[x],
        sub[f"{key}_mean"],
        yerr=sub[f"{key}_ci95"],
        marker=marker,
        ms=4,
        capsize=2,
        color=color,
        label=label,
    )


def plot_throughput(df: pd.DataFrame, path: Path) -> None:
    stats = summarize(df[df.N == N_FOR_LOAD_SWEEP], ["protocol", "G"], ["S"])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for protocol in PROTOCOLS:
        _errorbar(ax, stats[stats.protocol == protocol], "G", "S", protocol)
    g = np.linspace(0, stats.G.max(), 300)
    ax.plot(g, theory.pure_aloha(g), "--", color="tab:orange", lw=1, label="Pure ALOHA theory")
    ax.plot(g, theory.slotted_aloha(g), "--", color="tab:blue", lw=1, label="Slotted ALOHA theory")
    ax.set_xlabel("Offered load G (frames per frame time)")
    ax.set_ylabel("Throughput S (successful frames per frame time)")
    ax.set_title(f"Throughput vs offered load, N = {N_FOR_LOAD_SWEEP} (mean ± 95% CI)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.text(0.01, 0.01, G_NOTE, fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_collisions(df: pd.DataFrame, path: Path) -> None:
    sub = df[np.isclose(df.G, JAIN_G) & df.N.isin(SWEEP_N)]
    stats = summarize(sub, ["protocol", "N"], ["collision_prob"])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for protocol in PROTOCOLS:
        _errorbar(ax, stats[stats.protocol == protocol], "N", "collision_prob", protocol)
    ax.set_xscale("log")
    ax.set_xticks(list(SWEEP_N), [str(n) for n in SWEEP_N])
    ax.set_xlabel("Number of stations N (log scale)")
    ax.set_ylabel("Collision probability (collided / attempted)")
    ax.set_title(f"Collision probability vs number of stations, G = {JAIN_G}")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, G_NOTE, fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_delay(df: pd.DataFrame, path: Path) -> None:
    stats = summarize(df[df.N == N_FOR_LOAD_SWEEP], ["protocol", "G"], ["delay_mean", "delay_p95"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, key, title in (
        (axes[0], "delay_mean", "Mean access delay"),
        (axes[1], "delay_p95", "95th-percentile access delay"),
    ):
        for protocol in PROTOCOLS:
            _errorbar(ax, stats[stats.protocol == protocol], "G", key, protocol)
        ax.set_yscale("log")
        ax.set_xlabel("Offered load G (frames per frame time)")
        ax.set_title(f"{title}, N = {N_FOR_LOAD_SWEEP}")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Access delay (frame times, log scale)")
    axes[1].legend(fontsize=8)
    fig.text(0.01, 0.01, G_NOTE, fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def jain_table(df: pd.DataFrame) -> pd.DataFrame:
    """Jain's index (mean over seeds) per protocol and N, at G = 1.0."""
    sub = df[np.isclose(df.G, JAIN_G) & df.N.isin(SWEEP_N)]
    stats = summarize(sub, ["protocol", "N"], ["jain"])
    table = stats.pivot(index="protocol", columns="N", values="jain_mean")
    table = table.reindex([p for p in PROTOCOLS if p in table.index])
    table.index = [PROTOCOLS[p][0] for p in table.index]
    table.index.name = "protocol"
    return table


def write_jain(table: pd.DataFrame, data_dir: Path) -> None:
    table.round(4).to_csv(data_dir / "comparison_jain.csv")
    header = "| Protocol | " + " | ".join(f"N = {n}" for n in table.columns) + " |"
    lines = [
        f"Jain's fairness index at G = {JAIN_G} (mean over seeds; 1 = perfectly fair)",
        "",
        header,
        "|---|" + "---:|" * len(table.columns),
    ]
    for name, row in table.iterrows():
        cells = " | ".join("–" if np.isnan(v) else f"{v:.3f}" for v in row)
        lines.append(f"| {name} | {cells} |")
    (data_dir / "comparison_jain.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(out_dir: Path, seeds: Sequence[int] = DEFAULT_SEEDS) -> None:
    """Entry point called by run_all.py after all protocol modules."""
    data_dir, fig_dir = out_dir / "data", out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load_results(data_dir)
    df = df[df.seed.isin(list(seeds))]
    plot_throughput(df, fig_dir / "comparison_S_vs_G.png")
    plot_collisions(df, fig_dir / "comparison_collision_vs_N.png")
    plot_delay(df, fig_dir / "comparison_delay_vs_G.png")
    write_jain(jain_table(df), data_dir)
