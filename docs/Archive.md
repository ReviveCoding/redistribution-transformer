# Replaying the archived experiments

The original experiments require the separate input arrays and model packs. For the public example, see the [quickstart](../README.md#quickstart). To replay the full study, extract the archive and run commands from its `RDT` directory. The verified environment used Linux x86-64, Python 3.12.16, GCC 14.2.0 and packages pinned in `requirements.txt`.

```bash
sha256sum --quiet -c SHA256SUMS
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
| `bash verify.sh --jobs auto --memory-mib 1024 --suite` | Use available memory and a 1,024 MiB working budget. |
| `bash verify.sh --expert-cache --jobs 4 --suite` | Cache fitted CatBoost models after the first run and reuse matching inputs and settings. |
| `bash verify.sh --outputs b_winner,b_free --frozen P` | Compute only the winner-preserving and free outputs for P. |
| `bash verify.sh --jobs 4` | Verify all stages with up to 4 processes assigned to independent training prefixes. |
| `bash verify.sh --jobs 4 --grid` | Compare 18,396 standard and cumulative candidates between Python and C++ and check 252 stored policies. |
| `bash verify.sh --python P` | Select policies for P in NumPy without g++. |
| `bash verify.sh --rebuild` | Rebuild weights and policies including a for 72 training prefixes and compare against stored values without overwriting them. |
| `bash verify.sh --profile P 3` | Time the components of P three times and print results to standard output. |

The default is one worker. Put `--jobs N`, `--jobs auto` or `--memory-mib N` before the mode. Parallelism depends on independent groups, logical CPUs and available memory at startup. The memory budget is an estimate. It always permits at least one worker. Profiling runs serially.

With g++, the build cache reuses libraries when sources, headers, compiler and flags match. Use `--expert-cache` to reuse CatBoost fits or omit it for independent training. The default cache is `$XDG_CACHE_HOME/rdt-v01` or `~/.cache/rdt-v01`. Set `RDT_CACHE_DIR` to a private directory or `--no-cache` to disable persistent caches. Use `--python` for NumPy selection. The `--frozen`, `--grid` and `--suite` modes require g++. See `bash verify.sh --help`.

Existing entry points include `python src/run.py P`, `python src/check.py` and `bash native/verify.sh P H I J L`. Without arguments, `native/verify.sh` checks P only. Use `verify.sh` to keep numerical libraries single-threaded during replication.

## Selective execution

`src.run.predict` takes an input path and a stage letter and yields a seed, a dictionary of probability matrices with four columns and evaluation labels. Omit `outputs` for all available outputs. Selecting one path skips independent work for other paths. The cumulative variant still runs a and strict b to construct its margin floors.

```python
from common.data import paths, read_input
from src.run import predict

f = paths("P")[0]
for seed, outputs, y in predict(f, "P", outputs=("b_winner", "b_free")):
    winner = outputs["b_winner"]
    free = outputs["b_free"]

original_arrays = read_input(f)
```

Reuse prepared weights for repeated inference. `Frozen.evaluate` retains the original output order. `Frozen.select` returns only requested outputs. Valid names are `a`, `b_winner`, `b_free`, `b_strict`, `c` and `c_cumulative`. The last requires historical probabilities available only for P.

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
- `common/native` contains shared mathematics, experts and safeguards. In `native/all.cpp`, `run_abc` returns four values each for a, free b, winner-preserving b, raw c and guarded c, in that order. `run_rows` appends four values for strict b. `src/frozen.py` computes cumulative c on P.
- `results/expected.csv` contains per-seed reference values. `scores.csv` breaks down results by task. The `fresh` subset in `b_O.csv` covers new groups. See `c_P.csv` and `c_history.csv` for controls and `c_cumulative.csv` for the cumulative variant. Historical checks are in `c_timing.csv`, `native_checks.txt` and `python_checks.txt`. In `results/efficiency`, `runtime_` files are the latest measurements and `audit_` files are from the preceding study.
- The research records retain earlier method identifiers. Historical paths refer to the original environment. The archive excludes raw preprocessing before the shared inputs, earlier baseline training and the original end-to-end latency environment.
