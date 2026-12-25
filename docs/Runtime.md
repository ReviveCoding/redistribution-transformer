# RDT v0.1a–v0.1c runtime benchmarks

The benchmark compares two implementations on the same four-class data, using three downstream seeds and 300 rows each for training and validation. Both use the same models and reference scores. The baseline is research archive version 2 (SHA-256 `aaf02e517c394cd460562d6e3a157ef4b529532d22cf9dc0fe83430609f36002`).

## Replication with the full [experiment archive](Archive.md)

```bash
sha256sum --quiet -c SHA256SUMS
bash verify.sh --check
bash verify.sh --jobs 4 --exact
bash verify.sh --jobs 4 --suite
bash verify.sh --jobs 4 --expert-cache --suite
bash verify.sh --jobs 4 --expert-cache --suite
bash verify.sh --jobs auto --memory-mib 112 --frozen
```

The two consecutive `--expert-cache` commands measure an initial run and a repeat with cached fits. Omit `--expert-cache` for independent training. The `--suite` mode shares trees only within groups. To retrain in separate processes, run `bash verify.sh`, `bash verify.sh --rebuild` and `bash verify.sh --grid` in sequence. Add `--no-cache` before the mode to disable build reuse as well.

## 1. Numerical equivalence

| Component | Test result |
|---|---|
| Inputs and archived materials | Reconstructed 924 arrays from 108 inputs and checked their hashes. The original model files and result tables were unchanged. |
| Refit and frozen inference | On each path 1,656 output arrays, or 5,009,472 four-class vectors, matched the preceding implementation byte for byte. Python-only refitting and training-cache reuse passed the same test. |
| NLL and constraints | Maximum absolute difference below 8.89 × 10⁻¹⁶ across 1,656 NLL values. Passed positivity, mass, winner, margin and cumulative checks as applicable. |
| Rebuilt models | All 72 models matched the stored trees, residual and a coefficients, b margin coefficients and both c policies. Mixture weights are discussed separately. |
| Policy selection | All 216 standard and 36 cumulative choices agreed. Maximum C++ vs. NumPy differences were below 4.45 × 10⁻¹⁶ for 18,396 scores and 5.56 × 10⁻¹⁶ for 5,518,800 true-class probabilities. |
| Single-row and selective execution | Compared three seeds and six raw blocks for 326,592 single rows on both paths. All five blocks matched in 979,776 separate legacy `run_abc` calls. Each of the six study outputs was checked against full execution three times. |
| Invalid inputs and boundaries | Checked 4,096 KL projections, ties, remainders of 32-row tiles, rejection of corrupted coefficients and inputs, and 126 output combinations spanning 63 active and 63 forced inactive cases. |

Of 432 reconstructed mixture coefficients, 116 differed from the stored values by at most 1.033 × 10⁻¹⁴. The two implementations produced identical coefficients when refit under the same conditions. Both used the original files and the 10⁻¹² tolerance.

`--exact` uses [reference hashes](../results/efficiency/runtime_reference.csv). Each original probability array contributes a SHA-256 digest of its C-order bytes. A second digest per stage includes stage, model, seed, output and row count. Platforms may differ at the bit level. The default checks separately apply numerical tolerances. Vector counts include multiple seeds and outputs per observation.

## 2. Time and memory

### Single-row and batch inference

| Unit | Original | After | Speedup | Faster trials |
|---|---:|---:|---:|---:|
| One input row, 3 seeds | 92.323 μs | 20.386 μs | 4.53× | 9/9 |
| One row in a batch, 3 seeds | 4.636 μs | 4.157 μs | 1.12× | 8/9 |

Both `Frozen.evaluate` calls used the same inputs after one model preparation. We chose the first training seed for each of 24 tasks in H through M, with 128 single rows and 3,072 batch rows per task. Nine trials alternated order, each covering 3,072 calls and 73,728 batch rows. Timing included input validation, array conversion, C++ invocation and six raw output blocks. It excluded file reads, initial preparation, cumulative P post-processing and upstream inference. The single-row ratio applies to this Python call.

### Command timings and integrated checks

| Operation | Original | After | Time saved |
|---|---:|---:|---:|
| Default command including expert refit | 13.756 s | 9.702 s | 29.5% |
| Full frozen verification command | 3.575 s | 1.523 s | 57.4% |
| Full verification with both builds precompiled | 1.369 s | 1.423 s | -3.9% |
| Three separate checks vs. integrated suite | 27.520 s | 13.273 s | 51.8% |
| Three separate checks vs. integrated suite with training cache | 27.520 s | 8.954 s | 67.5% |

The first three rows used three alternating trials on the same four logical CPUs. The optimized first two rows reused a built C++ library with training caches disabled. The original default selected policies in Python and its frozen command compiled each time. The optimized `--no-cache --frozen` command including compilation had a separate three-trial median of 3.040 s.

Excluding compilation on both sides, full-output verification slowed 3.9% in this trial. After the background load changed, seven more randomized comparisons on the same CPU set gave 0.969 s before and 0.956 s after. This path showed no consistent timing advantage.

The last two rows compare three separate commands with one `--suite` run. For each of three trials we summed the refit, rebuild and grid times before taking the median. The combined run starts Python and the worker pool once and shares fits within each group. Both timings exclude compilation and allow up to 4 processes, subject to available memory.

- Running the three optimized commands separately took a median total of 26.171 s.
- The suite reduced CatBoost fits from 1,775 to 710. One of 72 prefixes retained the missing-class exception. Each of the other 71 fits five models each on 300 and 600 rows.
- With an empty cache all 710 models trained and were saved. The first run including writes took 15.377 s. The next suite reused all 710 but still ran residual fitting, mixing, selection and reconstruction checks. Models occupied 38.0 MiB.
- For CatBoost training and tree inference alone on the 12 P inputs, the median total across three trials fell from 4.357 s to 3.817 s. All 36 pairs produced identical outputs.

### Single-output requests

| Output | Original full calculation then selection | Optimized selective calculation | Time saved |
|---|---:|---:|---:|
| a | 3.273 s | 1.622 s | 50.4% |
| b_winner | 3.064 s | 1.423 s | 53.6% |
| b_free | 2.758 s | 1.240 s | 55.0% |
| b_strict | 2.864 s | 1.248 s | 56.4% |
| c | 3.103 s | 1.737 s | 44.0% |
| c_cumulative | 0.514 s | 0.387 s | 24.7% |

Timings include file reads, model setup, outputs and constraint checks in `Frozen.predict`. Each row is a median of three trials. Each run for a through c used 108 files and 324 per-seed arrays. Cumulative P used 12 files and 36 arrays. Savings apply to the requested output and cannot be extrapolated to full-output workloads.

### Automatic parallelism

Immediately before starting the pool, the scheduler checks CPU and memory availability. It reserves headroom from the smaller of available Linux memory and detectable cgroup headroom. The default is one worker. Use `--jobs auto` for automatic selection. Estimates are 256 MiB per training worker and 64 MiB per frozen worker. Counts stay within available CPUs and groups. Estimates do not enforce hard limits or terminate running jobs.

With `--jobs auto --frozen`, a tight memory budget can favor threads. The scheduler allows 48 MiB of shared memory plus 16 MiB per thread and switches only if it can run more workers, up to 4 threads. Training and explicit worker counts use processes or serial execution.

Seven full frozen trials per configuration used 4 CPUs. At 512 MiB, 4 processes took 0.956 s with median peak RSS of 162.2 MiB. At 112 MiB, 4 threads took 1.120 s and 51.2 MiB. Lower memory use cost time. RSS samples included children about every 15 ms and may double-count shared pages or miss brief peaks.

## 3. Implementation and mathematical conditions

| Change | Code and invariants |
|---|---|
| 1. Combine Python and C++ calls | Prepared models in `src/frozen.py` retain read-only coefficients and addresses. `native/all.cpp` checks finiteness, positivity and probability sums during computation. Near ties in the free variant use the original NumPy summation order. |
| 2. Share training across checks | `src/suite.py` and `common/experts.py` share trees and validation predictions only within groups with identical training features, teacher probabilities, labels and seeds. Evaluation labels are separated before training. |
| 3. Reuse C++ builds | `common/cache.py` checks source and header contents, compiler path, version, modification time, flags and platform. Two simultaneous requests triggered one compilation. Separate copies tested header changes, reversions and recovery from binary corruption. |
| 4. Select outputs | `run_selected` writes only the requested four-element blocks. The c numerical safeguard remains active. Cumulative execution also computes a and strict b. The array order of `run_abc` and `run_rows` is unchanged. |
| 5. Skip inactive policies | The kernel skips the trees if all three seeds are inactive and no other output needs them. A zero v0.1a blend retains the C++ log and normalization order. At β=0 the cumulative policy still applies historical floors and the upper bound. |
| 6. Reuse fitted models | `common/tree_fit.py` keys each 300- or 600-row fit by features, labels, teacher baseline, seed, code, settings, libraries and platform. The private cache stores only training CBM files. Corruption triggers a refit. |
| 7. Automatic parallelism | `common/execution.py` considers estimated memory for the operation, available CPUs, group count and user budget. |
| 8. CatBoost fitting | Each depth-4 model runs for 130 or 65 iterations with its original loss and seed. The model logs metrics at the final iteration and computes feature importance on one thread. Early stopping and best-iteration selection remain disabled. |

The two implementations use the same maximin objective for v0.1a and the same three constraints for v0.1b. In v0.1c, a first-step recipient cannot donate in the second step. Validation scores the 73 candidates in the same order with a 10⁻¹² tie tolerance.

The strict variants bound each winner-to-competitor log margin between its reference value and that value plus log(4). The cumulative variant also enforces historical floors. `b_winner` can reduce margins while retaining the top class. `b_free` can change the top class.

## 4. Measurement records

- Linux x86-64, AMD EPYC 9V74, Python 3.12.16, GCC 14.2.0 and libraries pinned in `requirements.txt`. Builds used `-ffp-contract=off`. Single-row and individual outputs ran on one logical CPU. Speed ratios are observations under varying background load.
- In [run records](../results/efficiency/runtime_runs.csv), `paired` alternates versions, `default` refits, `shell` runs the frozen command and `frozen` uses a prebuilt library. `timeold` and `timenew` cover all stages, with `refit`, `rebuild`, `grid` and `suite` precompiled. `prime` is the first run. `hit` and `hot_refit` reuse training caches. `finish` covers additional checks. `bounded` and `compact` use auto mode at 512 and 112 MiB. `nocache` includes compilation without cache reuse. NLL error cells are blank for reconstruction and candidate checks.
- In [single-row and batch averages](../results/efficiency/runtime_calls.csv), [output comparisons](../results/efficiency/runtime_outputs.csv) and [CatBoost comparisons](../results/efficiency/runtime_trees.csv), `old` and `new` identify the two implementations. `cpu` records process CPU time.
- The measurements cover CPU execution on archived inputs. They exclude GPU inference and full service latency against v19. Predictive performance on new tasks requires a separate evaluation.
