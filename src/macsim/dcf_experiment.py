"""Task 3 C1-C8 sweeps and reproducible handoff files."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from macsim import core, dcf, metrics

EXTRA = ["cw_min", "cw_max", "mode", "attempts", "successes", "collisions", "duration_frame_times"]
# Full factorial; all ratios are powers of two for Bianchi.
CW_PAIRS = [(w, m) for w in (16, 32, 64) for m in (256, 1024)]
KEYS = ["S", "collision_prob", "delay_mean", "delay_p95", "jain"]


def collect(seeds=core.DEFAULT_SEEDS, n_slots=None):
    n_slots = core.N_SLOTS if n_slots is None else n_slots
    seeds = tuple(seeds)
    points = {(core.N_FOR_LOAD_SWEEP, g) for g in core.SWEEP_LOADS}
    points |= {(n, g) for n in core.SWEEP_N for g in core.LOADS_FOR_N_SWEEP}
    load, sat = [], []

    def row(n, g, seed, w, m, mode):
        r = dcf.simulate_case(n, g, n_slots, seed, cw_min=w, cw_max=m)
        return dict(
            metrics.summarize(r),
            seed=seed,
            cw_min=w,
            cw_max=m,
            mode=mode,
            attempts=r.attempts,
            successes=r.successes,
            collisions=r.collisions,
            duration_frame_times=r.duration,
        )

    for n, g in sorted(points):
        for seed in seeds:
            load.append(row(n, g, seed, core.DCF.cw_min, core.DCF.cw_max, "load"))
    for w, m in CW_PAIRS:
        for n in core.SWEEP_N:
            for seed in seeds:
                sat.append(row(n, float("nan"), seed, w, m, "saturation"))
    cols = [*core.CSV_COLUMNS, *EXTRA]
    return pd.DataFrame(load, columns=cols), pd.DataFrame(sat, columns=cols)


def summary(df, groups):
    rows = []
    for group, sub in df.groupby(groups, dropna=False):
        row = dict(zip(groups, group if isinstance(group, tuple) else (group,), strict=True))
        row["n_seeds"] = len(sub)
        for key in KEYS:
            row[key + "_mean"], row[key + "_ci95"] = core.mean_ci(sub[key])
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df, x, groups, folder, prefix):
    for key in KEYS:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for group, sub in df.groupby(groups):
            sub = sub.sort_values(x)
            label = ", ".join(
                f"{k}={v}"
                for k, v in zip(
                    groups, group if isinstance(group, tuple) else (group,), strict=True
                )
            )
            ax.errorbar(
                sub[x],
                sub[key + "_mean"],
                yerr=sub[key + "_ci95"],
                marker="o",
                capsize=3,
                label=label,
            )
        ax.set(
            xlabel=x,
            ylabel={
                "S": "Successful frames / frame time",
                "collision_prob": "Failed attempts / attempts",
                "delay_mean": "Mean HOL delay (frame times)",
                "delay_p95": "P95 HOL delay (frame times)",
                "jain": "Jain index",
            }[key],
            title=f"DCF {prefix}: {key}",
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f"dcf_{prefix}_{key}.png", dpi=150)
        plt.close(fig)


def run(out_dir: Path, seeds=core.DEFAULT_SEEDS) -> None:
    start = perf_counter()
    out_dir = Path(out_dir)
    seeds = tuple(seeds)
    data = out_dir / "data"
    figures = out_dir / "figures"
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    load, sat = collect(seeds)
    load.to_csv(data / "dcf.csv", index=False)
    sat.to_csv(data / "dcf_saturation.csv", index=False)
    ls = summary(load, ["N", "G"])
    ss = summary(sat, ["N", "cw_min", "cw_max"])
    ls.to_csv(data / "dcf_load_summary.csv", index=False)
    ss.to_csv(data / "dcf_saturation_summary.csv", index=False)
    p = core.DCF
    meta = dict(
        slot_us=p.slot_us,
        sifs_slots=p.sifs_slots,
        difs_slots=p.difs_slots,
        frame_slots=p.frame_slots,
        ack_slots=p.ack_slots,
        success_slots=p.success_slots,
        collision_slots=p.collision_slots,
        duration_frame_times=core.N_SLOTS,
        physical_slots=core.N_SLOTS * p.frame_slots,
        cw_convention="cardinality",
        traffic="saturation",
        retry_limit=None,
        throughput_unit="frames/frame_time",
        delay_unit="frame_time",
        rts_cts=False,
        cw_min=p.cw_min,
        cw_max=p.cw_max,
        seeds=list(seeds),
        station_list=list(core.SWEEP_N),
        cw_pairs=CW_PAIRS,
    )
    (data / "dcf_parameters.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    plot(ls[ls.N == core.N_FOR_LOAD_SWEEP], "G", ["N"], figures, "load")
    plot(ls[ls.G.isin(core.LOADS_FOR_N_SWEEP)], "N", ["G"], figures, "station")
    plot(ss, "N", ["cw_min", "cw_max"], figures, "saturation")
    print(
        f"DCF: {len(load)} load + {len(sat)} saturation runs; {perf_counter()-start:.2f} s",
        flush=True,
    )
