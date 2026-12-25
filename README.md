# Redistribution Transformer (RDT)

[Quickstart](#quickstart) · [Results](#stage-p-results) · [Research reports](docs/) · [Release v0.1.0](https://github.com/ReviveCoding/redistribution-transformer/releases/tag/v0.1.0)

RDT adjusts the probabilities of a four-class classifier. The six output rules differ in whether they can change the top class and how much they can reduce its lead over each competitor.

On [Stage P](results/scores.csv), two rules applied to the same expert mixture made identical top-class predictions on every row. Mean negative log-likelihood (NLL) was 1.146985 with the top class fixed and 1.164600 with all three margins protected. Both rules had 45.27% accuracy.

## Quickstart

The synthetic example runs on Linux with Bash and Python 3.12. When `g++` is available, the script also builds and tests the C++17 backend.

```bash
git clone https://github.com/ReviveCoding/redistribution-transformer.git
cd redistribution-transformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh --demo
```

The [example](src/demo.py) uses 300 training rows, 300 validation rows and 65 test rows. It reports NLL and the number of top-class changes for each output. Only `b_free` allows a change.

| Command | Checks |
|---|---|
| `bash verify.sh --python --demo` | 4,096 projection cases, tied maxima and the constraints on all six outputs |
| `bash verify.sh --demo` with `g++` | Python checks, 438 candidate comparisons, Python/C++ agreement and consistency between single and joint output requests |
| `sha256sum --quiet -c SHA256SUMS` | Integrity of the files in the current checkout |

The [original experiments](docs/Archive.md) require separate inputs and fitted models. The public release contains aggregate results and excludes individual records, identifiers and evaluation labels.

## Winner and margin constraints

A classifier assigns 0.50 to its top class and 0.25 to the runner-up. Changing those probabilities to 0.44 and 0.34 keeps the winner but reduces the ratio from 2.00 to 1.29. The strict rule requires a ratio of at least 2.00 for this pair.

<details>
<summary>Python example with a fixed target</summary>

```python
import numpy as np
from common.math_ops import top
from src.b import strict

p = np.array([[0.50, 0.25, 0.15, 0.10]])
target = np.array([[0.44, 0.34, 0.16, 0.06]])

print(top(p, target).round(4))              # [[0.44   0.34   0.16   0.06  ]]
print(strict(p, target, beta=1).round(4))   # [[0.5222 0.2611 0.1567 0.06  ]]
```

For reference probabilities $p$, corrected probabilities $q$ and reference winner $j$, define $m_i(p)=\log(p_j/p_i)$ for each competitor $i$. The [strict checks](common/validation.py) enforce

$$
m_i(p) \leq m_i(q) \leq m_i(p) + \log 4.
$$

The cumulative variant also protects the largest historical margin against each competitor. Ties in the reference use the first maximum.

</details>

## Stage P results

Stage P comprises 12,288 held-out rows across four tasks. Each row contributes the mean NLL over nine seed combinations. The four task means carry equal weight. Lower NLL indicates better predictions.

| Method | Output | Rule | Mean NLL |
|---|---|---|---:|
| [v0.1a](src/a.py) | `a` | Moves mass toward a minimax target in two steps | 1.167283 |
| [v0.1b](src/b.py) | `b_free` | Uses the expert mixture directly | 1.141763 |
| v0.1b | `b_winner` | Preserves the winning class | 1.146985 |
| v0.1b | `b_strict` | Preserves every reference margin | 1.164600 |
| [v0.1c](src/c.py) | `c` | Uses the first transfer to guide the second under the same margins | 1.164349 |
| v0.1c | `c_cumulative` | Also protects earlier margins | 1.164377 |

### Matched-margin comparison

Two-step redistribution (`c`) reduced mean NLL by 0.000251 relative to `b_strict`. Direct KL projection with the same margin constraints scored 1.164216. Ball, which can reduce individual margins, scored 1.145349.

![Stage P differences in NLL between v0.1c and direct KL. Exam favors v0.1c, television favors direct KL, and the interval for the mean includes zero.](docs/stage-p.svg)

The mean NLL difference (v0.1c minus direct KL) was +0.000133. The 99% interval [−0.000067, +0.000337] includes zero, so the comparison gives no clear advantage to either method. The interval uses 20,000 paired bootstrap samples of groups within each task, with tasks and seeds held fixed.

[Paired comparisons](results/c_P.csv) · [Seed-level scores](results/expected.csv) · [Group overlap checks](results/groups.csv) · [Study design and limitations](docs/RDT_v0.1c.md)

## CPU performance

With model weights loaded, `Frozen.evaluate` took 20.386 µs per row, down from 92.323 µs in the preceding implementation (4.53×). Each call evaluated three seeds. These figures are medians of nine run averages. They exclude file reads, model setup, upstream predictions and cumulative post-processing.

[Timing records](results/efficiency/runtime_calls.csv) · [Benchmark protocol](docs/Runtime.md) · [C++ inference](native/all.cpp) · [Python interface](src/frozen.py)

## Technical reports

The experiment tables identify v0.1a as v26, v0.1b as v27 and v0.1c as v28.

- [v0.1a · Minimax targets and protected transfers](docs/RDT_v0.1a.md) and [baseline tests](docs/RDT_v0.1a_Tests.md)
- [v0.1b · The cost of keeping the winner and its margins](docs/RDT_v0.1b.md)
- [v0.1c · Two-step redistribution and direct controls](docs/RDT_v0.1c.md)
- [Runtime optimization](docs/Runtime.md), [code audit](docs/Code_Audit.md) and [shared computation](docs/Efficiency.md)
