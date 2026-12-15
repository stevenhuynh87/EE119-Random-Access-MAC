"""Regenerate every figure and metrics table: python run_all.py

Each module exposes run(out_dir, seeds). Add new modules to EXPERIMENTS
when they are ready (see docs/interface.md).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from macsim import csma_1p, csma_cd, dcf, extensions, report_main, validation  # noqa: E402
from macsim.core import DEFAULT_SEEDS  # noqa: E402

EXPERIMENTS = [
    ("Task 1 - ALOHA validation", validation.run),
    ("Task 2 - 1-persistent CSMA", csma_1p.run),
    ("Task 2 - CSMA/CD", csma_cd.run),
    ("Task 3 - 802.11 DCF and CW sweep", dcf.run),
    ("Task 4 - Bianchi and hidden terminal", extensions.run),
    ("Task 2 - Comparison figures and Jain table", report_main.run),
]


def main() -> None:
    out_dir = ROOT / "results"
    start = time.perf_counter()
    for name, run in EXPERIMENTS:
        t0 = time.perf_counter()
        run(out_dir, DEFAULT_SEEDS)
        print(f"{name}: done in {time.perf_counter() - t0:.1f} s")
    print(f"All experiments finished in {time.perf_counter() - start:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
