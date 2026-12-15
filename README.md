# Random-Access MAC: ALOHA → CSMA/CD → CSMA/CA

EE119IU Telecommunication Networks – Mini Project, Topic 6
Team: Quân · Lan · Duy · Đăng · Chi

How do many devices share one channel without a central controller, and why does Wi-Fi slow down in a crowded room? This repository simulates five random-access MAC protocols in Python and measures throughput, collision probability, access delay and fairness.

## Install

```bash
pip install -r requirements.txt
```

Python 3.10 or newer.

## Run

```bash
python run_all.py      # regenerates every figure (results/figures) and table (results/data)
python -m pytest       # unit tests
```

## Repository layout

```
src/macsim/      simulators and shared metrics (importable package)
tests/           pytest unit tests
results/         generated figures (.png) and metrics (.csv)
docs/            project description and team interface (docs/interface.md)
slides/          presentation (PDF + PPTX)
run_all.py       one command to regenerate all results
```

## Status

| Part | Module | Owner | Status |
|---|---|---|---|
| Simulation core, metrics, ALOHA, validation | `core.py`, `metrics.py`, `aloha.py`, `theory.py`, `validation.py` | Quân | done |
| 1-persistent CSMA, CSMA/CD, comparison figures | | Lan | in progress |
| 802.11 DCF, CWmin/CWmax sweep | | Duy | in progress |
| Bianchi model, hidden terminal, RTS/CTS | | Đăng | in progress |
| run_all.py, integration, README, docs | | Chi | in progress |

## Results summary

ALOHA validation (N = 50, 10 seeds, mean ± 95% CI):

| Protocol | G | Theory | Simulation |
|---|---|---|---|
| Pure ALOHA | 0.5 | 0.1839 | 0.1842 ± 0.0011 |
| Slotted ALOHA | 1.0 | 0.3679 (0.3716 for N = 50) | 0.3721 ± 0.0029 |

Other results will be added as the remaining modules are completed.

## References

B. A. Forouzan, *Data Communications and Networking*, 5th ed., McGraw-Hill, 2015.
