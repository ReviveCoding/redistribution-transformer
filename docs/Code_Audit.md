# RDT v0.1a–v0.1c reproducibility and runtime audit

We compared the refit and frozen paths against their counterparts in the preceding build using the same 108 inputs and 72 models from H through P. All 5,009,472 four-class probability vectors matched exactly on each path.

## 1. Cost by operation

| Operation | Before, 1 worker | After, 1 worker | Time saved, 1 worker | After, 4 workers |
|---|---:|---:|---:|---:|
| Default command including compilation in the new version | 37.017 s | 32.360 s | 12.6% | Unmeasured |
| Expert refit and policy selection excluding compilation | 38.407 s | 27.464 s | 28.5% | 9.969 s |
| Weight and policy reconstruction excluding compilation | 41.270 s | 29.633 s | 28.2% | 10.785 s |
| Frozen model verification including compilation | 5.091 s | 4.676 s | 8.1% | Unmeasured |
| Frozen model verification excluding compilation | 3.278 s | 2.784 s | 15.1% | 1.147 s |

Each cell reports the median of three fresh processes, including startup, loading and validation. A refit reuses the v0.1a coefficients and fits the experts and policies for v0.1b and v0.1c. Reconstruction also refits v0.1a and checks all 72 models. Frozen inference uses the saved parameters. Separate trials with and without compilation ran under different system loads.

During refitting, median peak RSS summed across processes rose from 172.6 MiB with one worker to 682.1 MiB with four, excluding compilation.

With one frozen worker, peak RSS fell from 85.8 to 34.6 MiB when reusing the library. Including compilation, it rose from 94.2 to 101.0 MiB.

## 2. Stage P timing breakdown

We timed the same 12 inputs from P in three pairs of runs, alternating the order and excluding compilation and module loading. Each percentage is the median of the three within-run shares.

| Component | Before | After | Share after optimization |
|---|---:|---:|---:|
| Expert fitting, inference and mixing | 3.4909 s | 3.8363 s | 75.4% |
| Selection, application and envelope for both c variants | 3.0073 s | 0.6175 s | 13.6% |
| a transport and inference | 0.1669 s | 0.1549 s | 3.4% |
| Three b variants | 0.1249 s | 0.0919 s | 1.8% |
| Input loading | 0.1055 s | 0.1349 s | 2.6% |
| Feature construction | 0.0271 s | 0.0216 s | 0.4% |
| Reading a coefficients | 0.0065 s | 0.0105 s | 0.2% |
| Probability and margin checks | 0.0623 s | 0.0598 s | 1.3% |
| Other | 0.0288 s | 0.0242 s | 0.5% |
| Total for P | 6.9916 s | 4.8929 s | 100.0% |

The two v0.1c paths took 79.5% less time. Expert fitting and prediction then accounted for most of the runtime. In three randomized rounds of 12 paired tests on identical P features, median expert time was 3.316 s before and 3.329 s after sharing CatBoost prediction pools. All 36 pairs produced the same predictions and mixture weights. Sharing pools had no consistent timing benefit. The number of fits, tree depth, class handling and training data stayed fixed.

## 3. Single-row and batch processing

| Path and unit | Median before | Median after | Time saved | Faster trials |
|---|---:|---:|---:|---:|
| C++ run_abc, 1 call, 1 seed | 2,809.6 ns | 2,717.5 ns | 3.3% | 9/9 |
| Frozen.evaluate, 1 row, 3 seeds | 4,257.7 ns | 3,353.9 ns | 21.2% | 9/9 |

For each of the 24 tasks in H through M, we used the first training seed. Single-row calls took every third row out of 3,072 for each of three downstream seeds. Batches used all 3,072 rows and all seeds together. Each of nine trials alternated the order for 73,728 calls and 73,728 batched rows. Single-row timings cover the inner C++ loop. Batch timings include Python conversion, preparation and checks. Both exclude file reads, compilation, upstream models and feature generation. The paths return different numbers of outputs. Neither timing measures full service latency against the 100× v19 target or GPU throughput.

## 4. Implementation and mathematical invariants

| Area | Implementation change | Conditions preserved |
|---|---|---|
| Training and input | `read_training` in `common/data.py` uses only the first 600 rows for reconstruction. P restores historical probabilities over the same range. Reading compressed arrays can require full decompression. | Separate 300 training rows from 300 validation rows. Reconstruction never reads evaluation labels. |
| Shared features | `common/math_ops.py` writes directly to the design matrix to avoid temporary magnitude and excess arrays. | Feature order and floating-point precision stay fixed. |
| v0.1a | All three seeds reuse four regularized fits during reconstruction. Sharing the 0.06 fit with the residual expert cuts linear solves from 14 to 4 per prefix. The maximin solver skips the second projection when the derivative at the first endpoint determines the solution. | Seed-specific selection, bisection tolerance, expected gain checks at both endpoints and two transport steps remain intact. |
| v0.1b | Project only the required evaluation rows. The cumulative variant retains the rows needed for strict margins. Ties use the first maximum. | Free, winner-preserving and strict variants remain independent. |
| v0.1c | `native/selection.hpp` and `native/c.hpp` visit only eligible subsets. Two strengths reuse the first transfer and feedback from six experts. Scoring returns only true-class probabilities. | Keep 73 candidates, validation loss, the standard error of paired differences, candidate order and a tie tolerance of 10⁻¹². Recheck close non-ties with NumPy. |
| Frozen weights | Evaluate tree splits in blocks of 32 rows and handle the remainder one row at a time. `Frozen.prepare` validates and copies the model into reusable read-only arrays. Outside cumulative inference, recompute only near ties instead of retaining all expert outputs. | Accumulate tree values in the original order. Keep the `run_abc` and control interfaces. |
| Parallel execution | `common/execution.py` groups shared training prefixes, assigns independent groups to processes and returns compact checks to the parent. | Sequential by default. Numerical libraries and CatBoost use one thread per process. |
| Check | Validate array lengths, split indices, input dimensions, finiteness and probabilities at the Python/C++ boundary. Errors remain active in optimized Python. | Direct C callers supply correctly sized buffers and validated coefficients. |

### Tied reference probabilities

With reference (0.4, 0.4, 0.1, 0.1) and proposal (0.3, 0.4, 0.2, 0.1), the old Python winner-preserving path treated both maxima as winners and returned mass 1.7. NumPy and C++ now select the first maximum. Tests cover two-, three- and four-way ties and a first maximum in the second column. Archived evaluation probabilities remained unchanged.

## 5. Equivalence tests

| Check | Result |
|---|---|
| Input reconstruction | Checked 924 arrays from 108 inputs against saved hashes. |
| Evaluation probabilities before and after | Compared 5,009,472 vectors per path for refitting, Python-only refitting and frozen inference against their respective predecessors. Maximum absolute difference 0, winner changes 0. Counts include seeds and outputs. |
| Archived NLL | Checked 1,656 reference values per full run. Maximum absolute difference below 8.89 × 10⁻¹⁶. |
| Single-row C++ | Across five outputs for 979,776 cases, maximum absolute difference 0 and winner changes 0. |
| Full policy grid | All 216 standard and 36 cumulative policies matched. Risk differences for 18,396 candidates stayed below 4.45 × 10⁻¹⁶. Differences for 5,518,800 true-class probabilities stayed below 5.56 × 10⁻¹⁶. |
| Reconstruction | Compared coefficients, experts, mixtures and policies for 72 models. Absolute tolerance was 10⁻¹² for params, flow and mix, zero elsewhere. |
| Projection and invalid inputs | Maximum first-order improvement below 3.98 × 10⁻¹⁶ across 4,096 KL projections. Truncated trees, invalid indices and NaNs were rejected. Processing 65 rows together matched splits of 1, 31 and 33 rows. |

The exact comparisons pair each implementation with its predecessor on the archived inputs. Python and C++ evaluate some sums in different orders, which accounts for the small differences in candidate scores.

## 6. Replication and reuse

The environment used Linux x86-64, AMD EPYC 9V74, Python 3.12.16, GCC 14.2.0 and `requirements.txt`. We assigned one logical CPU per worker, measured elapsed process time and sampled summed RSS including children about every 12 ms. This can miss short peaks or double-count shared pages. Missing RSS values for earlier single-worker refits and reconstructions are blank. Extra measurements carry `_rss_only`. One overlapping reconstruction on the same CPU was repeated in isolation. Three trials cannot establish significance under varying system load.

Run the required checks in the extracted `RDT` directory with the separate research archive.

```bash
bash verify.sh --check
bash verify.sh --jobs 4 --grid
bash verify.sh --jobs 4 --rebuild
bash verify.sh --jobs 4
bash verify.sh --jobs 4 --frozen
bash verify.sh --python
bash verify.sh --profile P 3
```

For repeated measurements, build a temporary library for multiple processes and rebuild it after source changes. The version of `verify.sh` tested here recompiled on every run, so this example calls Python directly.

```bash
(
    set -eu
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=1
    export RDT_JOBS=1
    work=$(mktemp -d)
    trap 'rm -f "$work/abc.so" && rmdir "$work"' EXIT
    export RDT_KERNELS="$work/abc.so"
    g++ -std=c++17 -O3 -DDIRECT_CONTROL -ffp-contract=off -shared -fPIC native/all.cpp -o "$RDT_KERNELS"
    time python src/run.py P H I J K L M N O
    time python src/rebuild.py
    time python native/test.py "$RDT_KERNELS" P H I J K L M N O
)
```

For repeated inference in one process, create `engine = Frozen(library)` and call `prepared = engine.prepare(load_pack(stem, full=True))` once. Pass only features and reference probabilities to `engine.evaluate(d, prepared)`. Use `engine.predict` to include cumulative P verification. Use the supplied models and trusted inputs.

### Measurement records

- [Run times and memory](../results/efficiency/audit_runs.csv)
- [Stage P timing breakdown](../results/efficiency/audit_profile.csv)
- [Paired expert timings](../results/efficiency/audit_experts.csv)
- [Single-row and batch C++ timings](../results/efficiency/audit_native.csv)
- [Reference NLL](../results/expected.csv)
