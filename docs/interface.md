# Team interface (owned by Task 1)

Every protocol module follows the same contract so that metrics, CSVs and figures line up.

## 1. Simulator signature

```python
from macsim.core import SimResult

def simulate(n_stations: int, offered_load: float, n_slots: int, seed: int) -> SimResult: ...
```

- `offered_load` = G, arrival rate of **new** frames for the whole network, in frames per frame time; each station receives new frames at rate G/N. Retransmissions come from the protocol's own backoff. For ALOHA (no explicit backoff) G also counts retransmissions, as in the textbook. In saturation mode (every station always busy) use `float("nan")`.
- `n_slots` = simulated duration in frame times. Use `macsim.core.N_SLOTS`.
- Same `seed` must give exactly the same result (use `np.random.default_rng(seed)` only).

## 2. SimResult fields

| Field | Type | Meaning |
|---|---|---|
| `protocol` | str | `pure_aloha`, `slotted_aloha`, `csma_1p`, `csma_cd`, `dcf`, ... |
| `n_stations` | int | N |
| `offered_load` | float | G |
| `duration` | float | simulated time in frame times |
| `attempts` | int | all transmission attempts |
| `successes` | int | attempts received without collision |
| `collisions` | int | `attempts - successes` |
| `per_station_successes` | np.ndarray (N,) | successes per station (for Jain) |
| `access_delays` | np.ndarray | one delay per successful frame, in frame times: from the moment the frame reaches the head of its station's queue until it is received successfully (DCF: end of ACK), including DIFS, backoff, collisions and retransmissions |

## 3. Metrics: always call `macsim.metrics`

`throughput`, `collision_probability`, `delay_mean`, `delay_p95`, `jain_index`, and `summarize(result)` which returns one CSV row. Never recompute a metric in your own module.

## 4. Shared grid (`macsim.core`)

| Constant | Value |
|---|---|
| `DEFAULT_SEEDS` | 0..9 (10 runs) |
| `N_SLOTS` | 20 000 |
| `SWEEP_LOADS` | G = 0.1, 0.2, ..., 3.0 (with N = `N_FOR_LOAD_SWEEP` = 50) |
| `SWEEP_N` | 2, 5, 10, 20, 50, 100 (with G in `LOADS_FOR_N_SWEEP` = 0.5, 1.0) |

Use `macsim.core.mean_ci(values)` for mean ± 95% CI (Student t).

## 5. Shared 802.11 DCF parameters (`macsim.core.DCF`)

Task 3 (DCF simulation) and Task 4 (Bianchi model) must use these values so their results can be compared. Times are in backoff slots (σ = 20 µs).

| Parameter | Value |
|---|---|
| Slot σ | 1 slot = 20 µs |
| SIFS | 1 slot |
| DIFS | 3 slots |
| Data frame (= 1 frame time) | 50 slots |
| ACK | 10 slots |
| CWmin / CWmax | 32 / 1024 (m = 5) |
| Ts (success, basic access) | DIFS + frame + SIFS + ACK = 64 slots |
| Tc (collision, basic access) | DIFS + frame = 53 slots |

Convert slot counts to the team time unit with `macsim.core.slots_to_frame_times(slots)` before filling `SimResult`.

## 5b. Shared CSMA / CSMA/CD parameters (`macsim.core.CSMA`)

| Parameter | Value |
|---|---|
| Propagation delay a = t_prop / T_frame | 1/16 = 0.0625 (simulation tick = a, 16 ticks per frame time) |
| Contention (backoff) slot | 2a = 2 ticks = 0.125 frame time (also the CSMA/CD abort time) |
| Binary exponential backoff (both CSMA and CSMA/CD) | after n-th collision wait r contention slots, r uniform in [0, 2^k − 1], k = min(n, 10) |
| Max attempts before drop | 16 |
| Duration per run | `N_SLOTS` = 20 000 frame times |
| G for CSMA and CSMA/CD | counts new frames **and** retransmissions, like ALOHA (textbook convention) |

Run-time budget: each module's `run()` must finish within 120 s so that `run_all.py` stays under 10 min.

## 6. CSV schema

Each module writes `results/data/<module>.csv` with columns, in this order:

```
protocol, N, G, seed, S, collision_prob, delay_mean, delay_p95, jain
```

Modules may append extra columns **after** these (for example `cw_min`, `cw_max`, `mode` = `load` or `saturation`); never reorder or rename the standard ones. In saturation mode `G` is `NaN`.

## 7. Entry point

Each module exposes `run(out_dir: Path, seeds=DEFAULT_SEEDS) -> None`, writing CSV to `out_dir/"data"` and figures to `out_dir/"figures"`. `run_all.py` calls these in order.

Example (Task 1): `macsim.validation.run(Path("results"))`.
