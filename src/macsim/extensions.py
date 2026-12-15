"""Task 4 orchestration; call run(Path('results')) after Task 3."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from macsim import bianchi, hidden_terminal, metrics
from macsim.core import (
    CSV_COLUMNS,
    DCF,
    DEFAULT_SEEDS,
    N_SLOTS,
    RUNTIME_BUDGET_PER_MODULE_S,
    SWEEP_N,
    mean_ci,
)

EXTRA = ["cw_min", "cw_max", "mode"]


def write_csv(rows, path, extra):
    pd.DataFrame(rows, columns=[*CSV_COLUMNS, *extra]).to_csv(path, index=False)


def theory_rows():
    rows = []
    for n in SWEEP_N:
        p = bianchi.solve(n)
        rows.append(
            dict(
                protocol="bianchi_theory",
                N=n,
                G=np.nan,
                seed=np.nan,
                S=p.throughput,
                collision_prob=p.p,
                delay_mean=np.nan,
                delay_p95=np.nan,
                jain=np.nan,
                cw_min=DCF.cw_min,
                cw_max=DCF.cw_max,
                mode="saturation",
                tau=p.tau,
            )
        )
    return rows


def collect_hidden(seeds):
    rows = []
    for hidden in (False, True):
        for rts in (False, True):
            for seed in seeds:
                result = hidden_terminal.simulate_case(
                    2, float("nan"), N_SLOTS, seed, hidden=hidden, rts_cts=rts
                )
                rows.append(
                    dict(
                        **metrics.summarize(result),
                        seed=seed,
                        cw_min=DCF.cw_min,
                        cw_max=DCF.cw_max,
                        mode="saturation",
                        topology="hidden" if hidden else "visible",
                        access="rts_cts" if rts else "basic",
                        duration_frame_times=N_SLOTS,
                        attempts=result.attempts,
                        successes=result.successes,
                        collisions=result.collisions,
                    )
                )
    return rows


def plot_hidden(rows, fig_dir):
    df = pd.DataFrame(rows)
    for key, title, ylabel in (
        ("S", "Throughput", "Successful frames / frame time"),
        ("collision_prob", "Collision probability", "Failed attempts / attempts"),
        ("delay_mean", "Mean access delay", "Frame times"),
        ("delay_p95", "95th-percentile access delay", "Frame times"),
        ("jain", "Jain fairness", "Jain index"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        x = np.arange(2)
        for index, access in enumerate(("basic", "rts_cts")):
            vals = [
                mean_ci(df[(df.topology == topo) & (df.access == access)][key])
                for topo in ("visible", "hidden")
            ]
            ax.bar(
                x + (index - 0.5) * 0.34,
                [v[0] for v in vals],
                width=0.34,
                yerr=[v[1] for v in vals],
                capsize=4,
                label="Basic access" if index == 0 else "RTS/CTS",
            )
        ax.set_xticks(x, ["Visible stations", "Hidden stations"])
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}: two saturated stations (C5 timing)")
        ax.set_ylim(bottom=0)
        ax.legend(title="Mean ± 95% CI")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / f"task4_hidden_{key}.png", dpi=160)
        plt.close(fig)


def read_official(data_dir, seeds):
    """Strict validation gate: never compare a legacy dataset to C5 theory.
    Task 3 must provide dcf_saturation.csv and dcf_parameters.json. The
    JSON contract is documented in docs/DCF_HANDOFF.md. No changes to Task 3.
    """
    csv_path = data_dir / "dcf_saturation.csv"
    meta_path = data_dir / "dcf_parameters.json"
    if not csv_path.exists() or not meta_path.exists():
        return None, "Waiting for C5 dcf_saturation.csv and dcf_parameters.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = dict(
            slot_us=DCF.slot_us,
            sifs_slots=DCF.sifs_slots,
            difs_slots=DCF.difs_slots,
            frame_slots=DCF.frame_slots,
            ack_slots=DCF.ack_slots,
            success_slots=DCF.success_slots,
            collision_slots=DCF.collision_slots,
            duration_frame_times=N_SLOTS,
            cw_convention="cardinality",
            traffic="saturation",
            retry_limit=None,
            throughput_unit="frames/frame_time",
            delay_unit="frame_time",
            rts_cts=False,
        )
        missing = [k for k, v in expected.items() if k not in meta or meta[k] != v]
        if missing:
            raise ValueError("C5 metadata mismatch: " + ", ".join(missing))
        df = pd.read_csv(csv_path)
        if list(df.columns[: len(CSV_COLUMNS)]) != list(CSV_COLUMNS):
            raise ValueError("CSV schema mismatch")
        if not set(EXTRA) <= set(df.columns):
            raise ValueError("Missing cw_min/cw_max/mode")
        df = df[(df.protocol == "dcf") & (df["mode"] == "saturation")].copy()
        df = df[df.seed.isin(seeds)]
        if df.empty or not df.G.isna().all():
            raise ValueError("No valid saturation rows (G must be NaN)")
        if df.duplicated(["N", "cw_min", "cw_max", "seed"]).any():
            raise ValueError("Duplicate configuration/seed")
        for col in ("N", "cw_min", "cw_max", "seed"):
            if not np.isfinite(df[col]).all() or not (df[col] % 1 == 0).all():
                raise ValueError(f"Invalid integer {col}")
        for col in ("S", "collision_prob", "jain"):
            if not df[col].between(0, 1).all():
                raise ValueError(f"Invalid {col}")
        for col in ("delay_mean", "delay_p95"):
            if not (np.isfinite(df[col]) & (df[col] >= 0)).all():
                raise ValueError(f"Invalid {col}")
        for _, group in df.groupby(["N", "cw_min", "cw_max"]):
            if set(group.seed) != set(seeds):
                raise ValueError("Incomplete seed set")
        baseline = df[(df.cw_min == DCF.cw_min) & (df.cw_max == DCF.cw_max)]
        if not set(SWEEP_N) <= set(baseline.N):
            raise ValueError("Missing C5 baseline station sweep")
        predictions = [
            bianchi.solve_timing(
                int(r.N),
                int(r.cw_min),
                int(r.cw_max),
                DCF.frame_slots,
                DCF.success_slots,
                DCF.collision_slots,
            )
            for r in df.itertuples()
        ]
        df["S_theory"] = [p.throughput for p in predictions]
        df["p_theory"] = [p.p for p in predictions]
        df["S_error"] = df.S - df.S_theory
        return df, "C5 Task 3 comparison generated"
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return None, str(exc)


def plot_bianchi(theory, comparison, hidden_rows, fig_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(
        [r["N"] for r in theory],
        [r["S"] for r in theory],
        "o-",
        label=f"Bianchi, W={DCF.cw_min}, Wmax={DCF.cw_max}",
    )
    if comparison is not None:
        base = comparison[(comparison.cw_min == DCF.cw_min) & (comparison.cw_max == DCF.cw_max)]
        grouped = base.groupby("N").S.apply(mean_ci)
        ax.errorbar(
            grouped.index,
            [x[0] for x in grouped],
            yerr=[x[1] for x in grouped],
            fmt="s",
            capsize=4,
            label="Task 3 DCF (mean ± 95% CI)",
        )
    else:
        vals = [
            r["S"] for r in hidden_rows if r["topology"] == "visible" and r["access"] == "basic"
        ]
        m, h = mean_ci(vals)
        ax.errorbar(
            [2], [m], yerr=[h], fmt="s", capsize=4, label="Task 4 visible control (not Task 3)"
        )
    ax.set_xlabel("Number of stations N")
    ax.set_ylabel("Successful frames / frame time")
    ax.set_title(
        "Saturated DCF: Bianchi prediction"
        if comparison is None
        else "Saturated DCF: theory vs Task 3 simulation"
    )
    ax.set_xticks(list(SWEEP_N))
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "task4_bianchi.png", dpi=160)
    plt.close(fig)


def write_summary(theory, hidden, comparison, out_dir):
    """Human-readable values derived from the raw rows via shared mean_ci."""
    df = pd.DataFrame(hidden)
    lines = [
        "# Task 4 generated results",
        "",
        "C5 timing; saturated two-station extension. Mean ± 95% Student-t CI.",
        "",
        "| Topology | Access | S (frames/frame time) | Failed-attempt probability | Mean delay (frame times) | p95 delay (frame times) | Jain |",  # noqa: E501
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (topology, access), sub in df.groupby(["topology", "access"]):
        cells = []
        for key in ("S", "collision_prob", "delay_mean", "delay_p95", "jain"):
            m, h = mean_ci(sub[key])
            cells.append(f"{m:.6f} ± {h:.6f}")
        lines.append("| " + " | ".join([topology, access, *cells]) + " |")
    lines += [
        "",
        "## Bianchi baseline (deterministic; no seed or CI)",
        "",
        "| N | S | Conditional collision p | tau |",
        "|---:|---:|---:|---:|",
    ]
    for row in theory:
        lines.append(
            f"| {row['N']} | {row['S']:.6f} | {row['collision_prob']:.6f} | {row['tau']:.6f} |"
        )
    control = df[(df.topology == "visible") & (df.access == "basic")]
    m, h = mean_ci(control.S)
    lines += [
        "",
        f"Task 4 visible control N=2: S={m:.6f} ± {h:.6f}; Bianchi S={bianchi.solve(2).throughput:.6f}. This is NOT Task 3.",  # noqa: E501
    ]
    if comparison is None:
        lines += ["", "Task 3 official validation: PENDING compatible C5 input."]
    else:
        lines += [
            "",
            "## Task 3 official comparison",
            "",
            "| N | CWmin | CWmax | S theory | S simulation mean ± 95% CI | Error (sim - theory) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        errors = []
        for (n, w, wm), group in comparison.groupby(["N", "cw_min", "cw_max"]):
            m, h = mean_ci(group.S)
            pred = group.S_theory.iloc[0]
            errors.append(abs(m - pred))
            lines.append(f"| {n} | {w} | {wm} | {pred:.6f} | {m:.6f} ± {h:.6f} | {m-pred:+.6f} |")
        lines += [
            "",
            f"MAE across configurations: {np.mean(errors):.6f}; maximum absolute error: {max(errors):.6f}.",  # noqa: E501
        ]
    (out_dir / "task4_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(out_dir: Path, seeds=DEFAULT_SEEDS) -> None:
    started = perf_counter()
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique and nonempty")
    data_dir, fig_dir = out_dir / "data", out_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    theory = theory_rows()
    write_csv(theory, data_dir / "task4_bianchi_theory.csv", EXTRA + ["tau"])
    hidden = collect_hidden(seeds)
    write_csv(
        hidden,
        data_dir / "task4_hidden_terminal.csv",
        EXTRA
        + ["topology", "access", "duration_frame_times", "attempts", "successes", "collisions"],
    )
    plot_hidden(hidden, fig_dir)
    comparison, message = read_official(data_dir, seeds)
    compare_path = data_dir / "task4_bianchi_validation.csv"
    if comparison is None:
        compare_path.unlink(missing_ok=True)
    else:
        comparison[[*CSV_COLUMNS, *EXTRA, "S_theory", "p_theory", "S_error"]].to_csv(
            compare_path, index=False
        )
    plot_bianchi(theory, comparison, hidden, fig_dir)
    write_summary(theory, hidden, comparison, out_dir)
    elapsed = perf_counter() - started
    status = dict(
        task3_comparison=comparison is not None,
        reason=message,
        seeds=list(seeds),
        elapsed_seconds=elapsed,
        runtime_budget_seconds=RUNTIME_BUDGET_PER_MODULE_S,
        runtime_pass=elapsed <= RUNTIME_BUDGET_PER_MODULE_S,
    )
    (out_dir / "task4_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    if elapsed > RUNTIME_BUDGET_PER_MODULE_S:
        raise RuntimeError("Task 4 exceeded runtime budget")
