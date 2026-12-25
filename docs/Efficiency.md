# Shared computation in RDT v0.1a–v0.1c

The refit benchmark measures the cost of fitting each distinct training prefix once. The frozen benchmark loads stored policies and weights, then evaluates the experts once per input for all three seeds. The workloads differ, so their timings are reported separately.

## 1. Runtime by workload

| Same 9 stages and 1,656 NLL checks | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) | Speedup vs. original |
|---|---:|---:|---:|---:|---:|
| Before consolidation, separate stages | 109.44 | 89.32 | 88.38 | 89.32 | 1.00 |
| After consolidation, separate stages | 53.28 | 53.10 | 52.08 | 53.10 | 1.68 |
| After consolidation, shared training prefixes | 40.48 | 36.95 | 33.82 | 36.95 | 2.42 |
| Inference with saved coefficients and policies | 3.28 | 3.30 | 3.21 | 3.28 | Separate operation |

The first three rows reuse the original a coefficients, refit b and c experts and select policies on validation data. The second row removes redundant operations. Training each common prefix once cut the third row by another 30.4% compared with separate stages. Row four skips training and search, so its ratio describes a different workload.

- AMD EPYC 9V74, Linux x86-64, Python 3.12.16, GCC 14.2.0, one logical core per worker. NumPy, SciPy and CatBoost used the versions in `requirements.txt`. Numerical libraries and CatBoost ran single-threaded.
- Timings included input reads, returned predictions, probability and margin checks and lazy imports. They excluded startup, preloading, compilation, saving and comparing reference predictions and reading result tables. Shared-prefix and frozen runs used one process each. Separate stages used a process per stage. Ratios compare medians of three actual trials and depend on the environment.
- The 5,009,472 four-class vectors include model, seed and output combinations. They are repeated predictions. We stored original probabilities separately on the first run. Uncollected measurements, including original and per-run integrated NLL errors, are blank. A separate final check verified integrated NLL.

## 2. Shared computation

| Component | Problem and change | Remaining work and rationale |
|---|---|---|
| Common inputs and features | Three a seeds and the residual expert previously built features four times per input. `common/math_ops.py` now builds them once. | Stages with different evaluation rows load separately and share only the training prefix. |
| v0.1a | Of 216 seed-specific fits, 116 have zero transport weight. These return the reference immediately. Unused moments and flow histories are diagnostic only. | Compute the maximin target and two transfers only for active policies. `realize(..., audit=True)` retains the transfer trace. |
| v0.1b | Free, winner-preserving and strict variants share six experts and a mixture. Compute only the requested projections. | The free variant can change the winner. Winner preservation and full margin protection have different feasible sets. |
| v0.1c | Both variants share a two-step search. Of 96 combinations, 24 with β=0 do nothing. Evaluating only the first of these leaves 73 scores per path. | The cumulative variant has its own envelope and initial distribution, so selection runs separately. Use `select2`, `final2` and `candidates` for controls. |
| Integrated checks | 108 inputs use 72 training prefixes. Removed 12 repeated fits across H, I, J, L and P and 24 across M, N and O. | Combine different evaluation rows, then split them by original stage. Fit and select on the first 600 rows only. |
| C++ | Active c used to recalculate b experts. Shared headers now implement features, experts, probability operations, winner projection and bounds. | Retain the single-row and policy comparison interfaces. A separate multi-seed function evaluates experts once for three seeds. |

Each stage minimizes mean validation loss plus 0.4 times the standard error of paired differences against the reference. `common/selection.py` controls candidate order and the 10⁻¹² tie tolerance. A margin is the log probability ratio of the reference winner to each competitor. Cumulative inference starts from the largest margin per competitor across the reference, a, strict b and three historical paths. It therefore requires both a and strict b.

### Stage P runtime profile

We ran the 12 inputs for P three times and took the median fraction of total time for each component.

| Component | Share |
|---|---:|
| Expert fitting, inference and mixing | 50.43% |
| Selection, application and cumulative bounds for both c variants | 41.24% |
| a transport and inference | 2.38% |
| Post-processing for three b constraints | 1.77% |
| Input loading | 1.68% |
| Validation | 0.90% |
| Feature construction and loading a weights | 0.61% |

Separate medians need not sum to 100%. Shared expert time counts once. The cost of c includes selecting and applying two policies, so it exceeds the scope of a single redistribution. Freeze selected policies for repeated evaluation. Reselect on validation data when changing training.

## 3. Single-row C++ inference

We used the same `run_abc` interface for 180 model-seed combinations across H, I, J, L and P. Sampling every twelfth row gave 256 of 3,072 rows per combination and 46,080 calls per trial. The timed C++ loop excluded array preparation, Python calls and compilation. After 8 warm-up rows per combination, we alternated execution order. Flags were `-std=c++17 -O3 -DDIRECT_CONTROL -ffp-contract=off -shared -fPIC`.

| Condition | Calls per trial | Before (µs) | After (µs) | Ratio of median times |
|---|---:|---:|---:|---:|
| c inactive | 18,944 | 2.577 | 2.382 | 1.08 |
| c active | 27,136 | 5.595 | 3.088 | 1.81 |
| Overall | 46,080 | 4.394 | 2.811 | 1.56 |

Cells show medians of nine trial means per call. Active policies benefit more because experts run once instead of twice. The measurements cover five outputs after shared inputs are available. The study did not time raw preprocessing, the Transformer front end, GPU inference or full latency against v19.

## 4. Data integrity and output equivalence

- Compressed inputs fell 18.58% from 88,068,046 to 71,706,075 bytes. This compares inputs alone. The model set grew from 48 C++ packs to 72 by adding 24.
- The archive separates 72 training and validation prefixes by model and 36 sets of evaluation labels, identifiers and groups by stage and task. Each path retains distinct features and reference probabilities. Cross-seed and historical probabilities use XOR differences of floating-point bits. A float32 round trip restored the exact original bytes of x and the archive records its original dtype. Deduplication within each model left 146 of 288 weight matrices.
- Sharing requires matching names and actual training prefixes. A common key requires identical array types, shapes and bytes. All 924 arrays across 108 reconstructed inputs matched the originals. `results/input_hashes.csv` stores their reference SHA-256 digests.
- Policies train on the first 300 rows and use the next 300 for selection. Trees refit on the first 600 for evaluation. We compared 108 earlier mixture records and 180 C++ policies with the shared packs. Rebuilding all 72 packs of weights and policies gave the same result.
- Stage-by-stage probabilities matched exactly. Maximum absolute differences were below 8.11×10⁻¹⁵ for integrated execution and 6.67×10⁻¹⁶ for frozen inference. No winner changed. Maximum absolute error across 1,656 NLL checks was below 8.89×10⁻¹⁶.
- During development, summation order changed tie decisions for 738 rows of `vietnam_2202` in a nearly uniform free mixture, or 2,214 cases across three seeds. The final frozen path recomputes mixtures in the original NumPy order if at least two probabilities lie within 8 machine epsilons of the maximum. It uses the same six experts without evaluation labels. Direct C++ calls retain C++ tie handling.
- The five legacy outputs matched for all 552,960 single-row calls. A separate sample matched 1,080 a traces and 7,560 cases across seven c modes. Maximum first-order gain was below 3.98×10⁻¹⁶ in 4,096 optimality checks.

Equivalence applies to the archived inputs and tested environment. This audit leaves predictive improvements and generalization open. Per-seed NLL values and historical findings remain unchanged.

## 5. Benchmark records

In `results/efficiency`, `python.csv` records run times and errors, `native.csv` records repeated calls and `profile.csv` breaks down P. Integrated runs in `python.csv` use one row for H through P. The `active` indicator in `native.csv` is 0 for inactive and 1 for active. Use `bash verify.sh --profile P 3` with the archive to repeat profiling. The package omits duplicate copies of the original source.

The original pre-consolidation RDT_v0.1abc.zip had SHA-256 `9e99718b583da4d177fc395c22499513d91a1705b84e8229f039a8071fc329b6`.
