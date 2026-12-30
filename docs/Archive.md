# Experiment archive

The [synthetic example](../README.md#quickstart) runs from a public checkout. The remaining commands require the original input arrays and fitted models.

For the current code, validate the extracted archive against its own `SHA256SUMS` first. In a clean checkout, copy only `inputs/`, `common/prefix/`, `common/labels/` and `common/models/` from the archive, keeping those paths. Run the commands below at the repository root.

```bash
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c docs/weights.sha256
python -m pip install -r requirements.txt
bash verify.sh
```

| Command | Purpose |
|---|---|
| `bash verify.sh` | Refit and select policies from H through P with shared training data, then compare 1,656 NLL values. Variant a uses stored coefficients. |
| `bash verify.sh P` | Verify 216 scores in P. Multiple stage letters are accepted. |
| `bash verify.sh --frozen` | Verify all stages with C++ and frozen weights. Skip training and policy search. |
| `bash verify.sh --check` | Check 924 original arrays, 4,096 KL projections, ties, separate outputs and transport. With g++, also check malformed models, 32-row boundaries, cache invalidation and 126 output combinations. |
| `bash verify.sh --jobs 4 --suite` | Combine refitting, 72 model reconstructions and 252 policy checks so each tree is trained once. |
| `bash verify.sh --jobs 4 --exact` | Compare probabilities byte for byte with the previous version. With C++, check refitting and frozen inference. |
| `bash verify.sh --jobs 4 --parity` | Compare the NumPy refit, frozen interface and direct C++ by file, seed and output. Require identical class decisions. |
| `bash verify.sh --jobs 4 --reference` | Run both historical hash checks with the reference CPU dispatch, then require parity with no adjustment to raw refit probabilities. |
| `bash verify.sh --jobs auto --memory-mib 1024 --suite` | Use available memory and a 1,024 MiB working budget. |
| `bash verify.sh --expert-cache --jobs 4 --suite` | Cache fitted CatBoost models after the first run and reuse matching inputs and settings. |
| `bash verify.sh --outputs b_winner,b_free --frozen P` | Compute only the winner-preserving and free outputs for P. |
| `bash verify.sh --jobs 4` | Verify all stages with up to 4 processes assigned to independent training prefixes. |
| `bash verify.sh --jobs 4 --grid` | Compare 18,396 standard and cumulative candidates between Python and C++ and check 252 stored policies. |
| `bash verify.sh --python P` | Select policies for P in NumPy without g++. |
| `bash verify.sh --rebuild` | Rebuild weights and policies including a for 72 training prefixes and compare against stored values without overwriting them. |
| `bash verify.sh --profile P 3` | Time the components of P three times and print results to standard output. |

The default is one worker. Put `--jobs N`, `--jobs auto` and any `--memory-mib N` option before the mode. The scheduler checks available CPUs, memory and independent model groups at startup. Even a small memory budget allows one worker. Profiling always runs serially.

The build cache reuses a C++ library when its source, headers, compiler and flags match. By default, CatBoost fits are independent across runs. Pass `--expert-cache` to reuse them. Both caches live under `$XDG_CACHE_HOME/rdt-v01` or `~/.cache/rdt-v01`. Set `RDT_CACHE_DIR` to choose a private directory or pass `--no-cache` to disable persistent caching.

Use `--python` for NumPy policy selection. The `--frozen`, `--grid` and `--suite` modes require `g++`. Run `bash verify.sh --help` for the full option list.

The original entry points still work, including `python src/run.py P`, `python src/check.py` and `bash native/verify.sh P H I J L`. With no stage arguments, `native/verify.sh` checks P. The top-level `verify.sh` limits numerical libraries to one thread.

## Numerical parity and exact reproduction

The archive covers 108 input files and 72 fitted models, with seeds 201, 202 and 203. Each stage has five outputs, and P has the history needed for a sixth, `c_cumulative`. The checks cover 1,656 arrays and 5,009,472 four-class vectors. Each path must reproduce the archived NLLs within an absolute difference strictly below 1e-8. Pairwise probability differences must be at most 1e-10 with zero relative tolerance. The parity check also compares every winner and checks individual output requests against joint inference.

The C++ scalar, batch and selected-output entry points resolve near ties in `b_free` in the kernel. For rows whose two largest values differ by at most eight binary64 epsilons, both languages group the six weighted terms as `((t0 + t2) + (t1 + t3)) + (t4 + t5)`. This keeps a small residual from changing the final rounding through a different addition order. A remaining exact tie goes to the first maximum.

At the uniform solution, different SLSQP runs can leave tiny nonzero weights on other experts. For archive replay, only when both mixtures are within eight epsilons of the uniform vertex and each other, the refit uses the original training weights to break ambiguous ties on freshly computed expert channels. The solver, the other heads, and the stored coefficients stay unchanged. The parity command reports how many raw decisions this affected before repeating the three seeds. On an AVX2 host it affected 2,005 rows of one model. On the reference host it affected zero.

The strict check hashes the unadjusted refit and frozen arrays independently against [the original digests](../results/efficiency/runtime_reference.csv). Use Linux x86-64 with glibc 2.41, Python 3.12.16, GCC 14.2.0 and the pinned requirements to reproduce the tested setup. The reference run used AMD EPYC 9V74 with NumPy AVX-512 and the SkylakeX kernel in OpenBLAS. `--reference` requires AVX512_SKX support and sets dispatch for that process only. It checks all 18 stage digests and rejects any difference between raw and replayed free probabilities.

The NumPy vector math and BLAS kernels affect refitting. The system math library also affects the C++ `log1p` calls in the redistribution step. For example, glibc 2.35 and 2.41 produced different last bits on the same host. Use `--exact` to test the current environment without overriding CPU dispatch. A hash mismatch remains a failure even when the numerical checks pass.

## Selective execution

For each seed, `src.run.predict` yields the seed number, a dictionary of four-column probability matrices and the evaluation labels. Omitting `outputs` selects all available predictions. A request for `c_cumulative` also computes `a` and `b_strict` to establish the margin floors.

```python
from common.data import paths, read_input
from src.run import predict

f = paths("P")[0]
for seed, outputs, y in predict(f, "P", outputs=("b_winner", "b_free")):
    winner = outputs["b_winner"]
    free = outputs["b_free"]

original_arrays = read_input(f)
```

For repeated calls, prepare the model once. `Frozen.evaluate` returns the raw blocks in `LAYOUT` order. `Frozen.select` accepts `a`, `b_winner`, `b_free`, `b_strict`, `c` and `c_cumulative`. Only P has the historical probabilities needed for `c_cumulative`.

```python
from common.cache import build
from common.data import paths, read_input
from common.models import load_pack
from src.frozen import Frozen

f = paths("P")[0]
engine = Frozen(build())
prepared = engine.prepare(load_pack(f.stem, full=True))
data = read_input(f, evaluation_only=True, metadata=False)
data.pop("y")
result = engine.select(data, prepared, ("b_winner", "c_cumulative"))
```

The `inputs` files contain stage-specific evaluation features and reference probability differences. Use `read_input(f)` to restore the original keys, types, order and values for older analyses that read individual NPZ files. Retrieve weights with `common.models.load_pack(f.stem, full=True)`. Both functions expect trusted archive data.

## Archive layout

- `common/prefix` holds 300 training and 300 validation rows. `common/labels` holds evaluation labels, identifiers, groups and new-cohort flags where applicable. Predictions run separately from evaluation labels. `inputs/P` stores historical protected probabilities as lossless differences.
- `common/models` holds coefficients, trees, mixture weights and selected policies for 72 models. The historical exception for `life_2103` uses teacher predictions because training lacks one class.
- `common/native` contains shared mathematics, experts and safeguards. In `native/all.cpp`, `run_abc` returns four values each for a, free b, winner-preserving b, raw c and guarded c, in that order. `run_rows` appends four values for strict b. On P, `run_cumulative` independently checks the history envelope, transfer and margin cap computed by `src/frozen.py`.
- `results/expected.csv` contains per-seed reference values. `scores.csv` breaks down results by task. The `fresh` subset in `b_O.csv` covers new groups. See `c_P.csv` and `c_history.csv` for controls and `c_cumulative.csv` for the cumulative variant. Historical checks are in `c_timing.csv`, `native_checks.txt` and `python_checks.txt`. In `results/efficiency`, `runtime_` files are the latest measurements and `audit_` files are from the preceding study.
- Paths in the reports refer to the original study directories. The archive starts at the shared inputs. It excludes raw preprocessing, earlier baseline training and the original end-to-end latency environment.
