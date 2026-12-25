# Redistribution Transformer (RDT)

[Quickstart](#quickstart) · [Results](#stage-p-results) · [Research reports](docs/) · [Release v0.1.0](https://github.com/ReviveCoding/redistribution-transformer/releases/tag/v0.1.0)

How much can a classifier improve its probabilities while keeping the same top prediction?

RDT studies this question at the output of a four-class classifier. It combines expert predictions and redistributes probability across classes. You can let the winner change, keep the winner, or also preserve its lead over each competitor. This repository covers the probability correction stage of the research.

In the [held-out evaluation](results/scores.csv), the winner-only and strict variants of v0.1b made identical top predictions. Preserving only the winner gave a mean negative log-likelihood (NLL) of 1.146985. Preserving every margin raised it to 1.164600. Accuracy alone would have missed that difference.

## Quickstart

Run the synthetic experiment on Linux with Bash and Python 3.12. If `g++` is available, the script builds the C++17 backend and checks it against Python.

```bash
git clone https://github.com/ReviveCoding/redistribution-transformer.git
cd redistribution-transformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash verify.sh --demo
```

The [demo](src/demo.py) generates 300 training rows, 300 validation rows and 65 test rows. It prints NLL and winner changes for all six outputs. Only `b_free` may change the winner.

| Command | What it checks |
|---|---|
| `bash verify.sh --python --demo` | 4,096 projection cases, tied maxima and the constraints on all six outputs |
| `bash verify.sh --demo` with `g++` | The same checks plus 438 candidate comparisons, Python/C++ agreement and separate vs. joint output calls |
| `sha256sum --quiet -c SHA256SUMS` | Integrity of the files in the current checkout |

The public package includes source code, reports, aggregate results and the synthetic example. The [archived experiment commands](docs/Archive.md) require separate research inputs and fitted models. Individual records, identifiers and evaluation labels are excluded.

## What a margin protects

Suppose the first two classes have probabilities 0.50 and 0.25. Their ratio is 2 to 1. A correction to 0.44 and 0.34 keeps the same winner, but the ratio falls to 1.29 to 1. A strict correction must keep it at least 2 to 1.

<details>
<summary>Try both corrections on one prediction</summary>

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

The original study evaluated four tasks on 12,288 held-out rows. Each row was scored under nine seed combinations. The table averages the task means with equal weight. Lower NLL is better.

| Study | Output | What the correction does | Mean NLL |
|---|---|---|---:|
| [v0.1a](src/a.py) | `a` | Moves mass toward a minimax target in two steps | 1.167283 |
| [v0.1b](src/b.py) | `b_free` | Uses the expert mixture directly | 1.141763 |
| v0.1b | `b_winner` | Preserves the winning class | 1.146985 |
| v0.1b | `b_strict` | Preserves every reference margin | 1.164600 |
| [v0.1c](src/c.py) | `c` | Uses the first transfer to guide the second under the same margins | 1.164349 |
| v0.1c | `c_cumulative` | Also protects earlier margins | 1.164377 |

### Does redistribution itself help?

v0.1c improved on strict v0.1b by 0.000251 NLL. Direct KL projection under the same margins reached 1.164216, slightly lower than v0.1c. The more flexible Ball baseline reached 1.145349.

![Stage P differences in NLL between v0.1c and direct KL. Exam favors v0.1c, television favors direct KL, and the interval for the mean includes zero.](docs/stage-p.svg)

The mean difference was +0.000133 with a 99% interval of [−0.000067, +0.000337]. The study found no clear advantage for redistribution over direct KL. The intervals use 20,000 paired group resamples within tasks, holding tasks and seeds fixed.

[Paired comparisons](results/c_P.csv) · [Seed-level scores](results/expected.csv) · [Group overlap checks](results/groups.csv) · [Study design and limitations](docs/RDT_v0.1c.md)

## CPU performance

For a prepared model, median time per single-row call across nine runs fell from 92.323 µs to 20.386 µs (4.53×) compared with the preceding implementation. Each call evaluated three seeds. Timing excludes file reads, model setup, upstream predictions and cumulative post-processing.

[Timing records](results/efficiency/runtime_calls.csv) · [Benchmark protocol](docs/Runtime.md) · [C++ inference](native/all.cpp) · [Python interface](src/frozen.py)

## Research notes

Older tables use v26, v27 and v28 for v0.1a, v0.1b and v0.1c respectively.

- [v0.1a · Minimax targets and protected transfers](docs/RDT_v0.1a.md) and [baseline tests](docs/RDT_v0.1a_Tests.md)
- [v0.1b · The cost of keeping the winner and its margins](docs/RDT_v0.1b.md)
- [v0.1c · Two-step redistribution and direct controls](docs/RDT_v0.1c.md)
- [Runtime optimization](docs/Runtime.md), [code audit](docs/Code_Audit.md) and [shared computation](docs/Efficiency.md)
