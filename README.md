# Redistribution Transformer (RDT)

[Research brief (PDF)](docs/RDT_Research_Brief.pdf) · [Technical report (PDF)](docs/RDT_Technical_Report.pdf) · [LaTeX source](docs/RDT_Technical_Report.tex) · [Quickstart](#quickstart) · [Prediction results](#stage-o-results) · [Margin bounds](#winner-and-margin-constraints) · [Redistribution](#stage-p-results) · [CPU timings](#cpu-performance) · [Release v0.1.0](https://github.com/ReviveCoding/redistribution-transformer/releases/tag/v0.1.0)

RDT adjusts the probabilities of a four-class classifier. The Python and C++17 implementations let the correction change the predicted class, keep the winner fixed, or preserve its lead over each competitor.

On [held-out groups in three tasks](#stage-o-results), the v0.1b ensemble kept every top-1 prediction and reduced mean negative log-likelihood (NLL) by 4.94% relative to temperature scaling with equal task weights. Giving each observation equal weight reduced the gain to 2.14%. The ensemble used additional features and tree models. It could reduce individual margins.

Preserving all three margins limits how much probability a correction can assign to the true class after a mistake. On a separate set of four tasks, the resulting [lower bound on NLL](#winner-and-margin-constraints) exceeded the loss achieved by temperature scaling.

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

The [synthetic dataset](src/demo.py) has 300 training rows, 300 validation rows and 65 test rows. The script reports NLL and counts changes to the winning class across three anchors. Only `b_free` can change the winner.

| Command | Checks |
|---|---|
| `bash verify.sh --python --demo` | 4,096 projection cases, tied maxima and the constraints on all six outputs |
| `bash verify.sh --demo` with `g++` | Python checks, 438 candidate comparisons, probability and winner agreement on all six outputs, native tie handling and single versus joint requests |
| `sha256sum --quiet -c SHA256SUMS` | Integrity of the files in the current checkout |

[Frozen inference](docs/Weights.md) uses [72 trained models](https://github.com/ReviveCoding/redistribution-transformer/releases/download/weights-v0.1.0/rdt-models.zip) ([release notes and checksums](https://github.com/ReviveCoding/redistribution-transformer/releases/tag/weights-v0.1.0)) without refitting. Replaying the [original experiments](docs/Archive.md) also requires the study inputs. The public release contains aggregate results and excludes individual records, identifiers and evaluation labels.

With the full archive, `bash verify.sh --jobs 4 --parity` compares 5,009,472 four-class forecasts across NumPy, the frozen interface and direct C++ inference. The [reference check](docs/Archive.md#numerical-parity-and-exact-reproduction) also verifies the original probability hashes and requires the raw refit to agree without a tie adjustment.

## Stage O results

The primary analysis used 3,660 observations in 2,841 new groups across three tasks (age, maximum temperature and case counts). The fourth task, call volume, had no new groups. We averaged each observation’s scores across nine seed combinations and gave each task equal weight. The split tests interpolation within known sources. It does not test forecasting or transfer to new sources. Lower NLL and Brier scores are better.

| Method | Mean NLL | Accuracy | Brier score |
|---|---:|---:|---:|
| v0.1a, all margins protected | 1.141174 | 46.85% | 0.62744 |
| Temperature scaling | 1.089921 | 46.85% | 0.60896 |
| Earlier general Ball | 1.078138 | 46.85% | 0.60196 |
| Earlier residual model, fixed winner | 1.048779 | 46.85% | 0.59217 |
| v0.1b `b_winner` | 1.036079 | 46.85% | 0.58466 |
| Earlier residual model, free winner | 1.043967 | 48.49% | 0.58961 |
| v0.1b `b_free` | 1.028640 | 50.25% | 0.57963 |

### Keeping the original decision

The ensemble combines predictions from a teacher, tree models and a residual model with a uniform distribution. Projecting that mixture with `b_winner` preserved the top class in all 32,940 predictions. At least one margin shrank in 31,783 of them.

The [one-page research brief](docs/RDT_Research_Brief.pdf) compares two rules applied to the same fitted ensemble. Both kept every predicted label. Mean NLL was 1.036079 for `b_winner` and 1.141174 for `b_strict`, a 9.21% reduction relative to the strict rule. The strict rule prevented every margin from shrinking, capped its growth and blended the constrained forecast with the original probabilities.

| Baseline | NLL reduction | Paired 99% interval for NLL difference (RDT minus baseline) |
|---|---:|---:|
| Temperature scaling | 4.94% | [−0.081614, −0.031331] |
| Earlier general Ball | 3.90% | [−0.074792, −0.019250] |
| Earlier residual model, fixed winner | 1.21% | [−0.025112, −0.003755] |

Temperature scaling used only the original probabilities. The ensemble trained and evaluated extra trees, so the comparisons with temperature scaling and the earlier Ball model used different compute budgets. The ensemble could also exceed the Ball model’s limit on log displacement. A [post hoc comparison](docs/RDT_v0.1b.md#7-sensitivity-to-mixture-weights-and-margin-floors) found no clear advantage for fitted weights over a simple average on these groups.

### Allowing the decision to change

`b_free` uses the mixture directly. Relative to the earlier free residual model, NLL fell 1.47% (difference −0.015327, 99% interval [−0.028673, −0.005467]). Accuracy rose 1.76 percentage points and the Brier score fell 1.69%. Accuracy and Brier score were secondary measures.

Each NLL interval uses 10,000 paired bootstrap resamples of groups within tasks, holding tasks and fitted models fixed.

[Scores](results/b_O.csv) · [Paired differences](results/b_pairs.csv) · [Data splits and methods](docs/RDT_v0.1b.md)

## Winner and margin constraints

A classifier assigns 0.50 to its top class and 0.25 to the runner-up. Changing those probabilities to 0.44 and 0.34 keeps the winner but reduces the ratio from 2.00 to 1.29. The strict rule requires a ratio of at least 2.00 for this pair.

For positive reference probabilities $p$, positive corrected probabilities $q$ and reference winner $j$, define $m_i(p)=\log(p_j/p_i)$ for each competitor $i$. The [strict checks](common/validation.py) enforce

$$
m_i(p) \leq m_i(q) \leq m_i(p) + \log 4.
$$

The cumulative variant also protects the largest historical margin against each competitor. Ties in the reference use the first maximum.

<details>
<summary>Python example with a fixed target</summary>

```python
import numpy as np
from common.math_ops import top
from src.b import strict

p = np.array([[0.50, 0.25, 0.15, 0.10]])
target = np.array([[0.44, 0.34, 0.16, 0.06]])

print(top(p, target).round(4))              # [[0.44 0.34 0.16 0.06]]
print(strict(p, target, beta=1).round(4))   # [[0.5222 0.2611 0.1567 0.06  ]]
```

</details>

### Choosing a target under two estimates

For each candidate distribution $q$, v0.1a computes the expected reduction in log loss under two estimates of the class probabilities. It maximizes the smaller of the two gains. Since the gain is linear in the class probabilities, the same guarantee holds for any mixture of the two estimates.

In exact arithmetic, [22 bisection steps](docs/RDT_v0.1a.md#32-optimizing-worst-case-expected-nll-across-two-estimates) leave a gap below $1.66 \times 10^{-7}$ nats to the optimum before blending with the reference. The true class distribution can lie outside that range of mixtures, so the bound gives no assurance of lower test NLL.

### Minimum mass in two steps

[The v0.1a construction](docs/RDT_v0.1a.md#33-reaching-every-feasible-target-with-minimum-movement) reaches any target $q$ in the strict region in two transfers. Each donor sends at most half its current mass per step. The intermediate distribution lies on the segment from $p$ to $q$, so no recipient becomes a donor. The total mass moved equals the sum of the deficits, $\tfrac12\lVert q-p\rVert_1$. Any transfer plan must move at least that much. This result measures mass alone and assumes no distance costs between classes.

### A lower bound on log loss

If the true class $y$ differs from the original winner $j$, preserving their margin requires $q_j/q_y \ge p_j/p_y$. Since $q_j+q_y \le 1$, the loss on that row satisfies

$$
-\log q_y \ge \log(1+p_j/p_y).
$$

For [Stage N](docs/RDT_v0.1a_Tests.md#margin-imposed-lower-bound-on-nll), we assigned zero loss to correct predictions and used the bound above for errors. Across 12,288 observations in four tasks, the resulting NLL floor was 1.175923. Temperature scaling scored 1.045104 by allowing margins to shrink. Only call volume had a task-specific floor above its temperature scaling score.

## Stage P results

Stage P used 12,288 new rows from four previously studied sources (exam, family, survey and television). We averaged nine losses per row and weighted the four tasks equally. Both `b_winner` and `b_strict` had 45.27% accuracy. Requiring all three margins to hold raised mean NLL from 1.146985 to 1.164600.

| Method | Output | Rule | Mean NLL |
|---|---|---|---:|
| [v0.1a](src/a.py) | `a` | Moves mass toward a minimax target in two steps | 1.167283 |
| [v0.1b](src/b.py) | `b_free` | Uses the expert mixture directly | 1.141763 |
| v0.1b | `b_winner` | Preserves the winning class | 1.146985 |
| v0.1b | `b_strict` | Preserves every reference margin | 1.164600 |
| [v0.1c](src/c.py) | `c` | Uses the first transfer to guide the second under the same margins | 1.164349 |
| v0.1c | `c_cumulative` | Also protects earlier margins | 1.164377 |

### Matched-margin comparison

Across 110,592 predictions, `c` preserved every winner and every reference margin within numerical tolerance. It reduced mean NLL by 0.000251 relative to `b_strict` (99% interval [−0.000479, −0.000013]). Omitting the survey task reversed the sign of that difference.

![Stage P differences in NLL between v0.1c and direct KL. Exam favors v0.1c, television favors direct KL, and the interval for the mean includes zero.](docs/stage-p.svg)

With the same estimators, margin constraints and validation search budget, direct Kullback–Leibler (KL) projection scored 1.164216. The NLL difference (`c` minus direct KL) was +0.000133 (99% interval [−0.000067, +0.000337]). That interval includes zero. A [scalar calculation](docs/RDT_v0.1c.md#23-conservation-and-direct-reconstruction) also reproduced the pair feedback without a transfer matrix. These tests found no independent NLL benefit from explicit transfers.

General Ball kept the winner but reduced at least one margin in 84.39% of predictions. It scored 1.145349, beating `c` in all nine seed combinations. The Stage P intervals use 20,000 paired group resamples within tasks, with tasks and seeds fixed.

The [cumulative policy](results/c_cumulative.csv) met all historical margin floors on the same 110,592 predictions. Direct KL with those floors scored 1.164264, slightly below the cumulative policy’s 1.164377.

[Paired comparisons](results/c_P.csv) · [Seed-level scores](results/expected.csv) · [Group overlap checks](results/groups.csv) · [Study design and limitations](docs/RDT_v0.1c.md)

## CPU performance

With weights in memory, `Frozen.evaluate` processed one row across three seeds in 20.386 µs, down from 92.323 µs in the preceding implementation (4.53×). The optimized call was faster in all nine trials. Each figure is the median of nine run means on an AMD EPYC 9V74. Timing excludes file reads, model preparation, upstream inference and cumulative post-processing.

The [replay checks](results/efficiency/runtime_reference.csv) compared refitting and frozen inference with their respective earlier implementations. All 5,009,472 four-class probability vectors on each path matched byte for byte.

A [separate benchmark](results/c_timing.csv) timed the path from an encoded row to four output probabilities on 1,256 requests across 48 models. Weighted mean latency fell from 303.63 µs for v19 to 100.49 µs for v0.1c (3.02×). Both used the same C++ input processing. The v19 correction ran in Python and NumPy. The v0.1c correction used C++17. General Ball took 98.08 µs and direct KL took 97.49 µs.

These measurements cover tabular classification on CPUs. They do not measure GPU throughput or sequence-model performance.

[Timing records](results/efficiency/runtime_calls.csv) · [Benchmark protocol](docs/Runtime.md) · [C++ inference](native/all.cpp) · [Python interface](src/frozen.py)

## Technical reports

[The cost of preserving a classifier’s decision](docs/RDT_Technical_Report.pdf) derives sharp log-loss bounds and proves how to reach a feasible target with the least probability mass moved. Sections 6.2 and 6.3 compare the transfer rule with scalar reconstruction and direct KL projection.

Appendix C.3 reports a replay of 5,009,472 predictions from frozen models and a separate grouped bootstrap for three comparisons. The [LaTeX source](docs/RDT_Technical_Report.tex) builds with two runs of `pdflatex`. Its numerical tests use the public code. The replay also requires the [original data and fitted models](docs/Archive.md).

The experiment tables identify v0.1a as v26, v0.1b as v27 and v0.1c as v28.

- [v0.1a · Minimax targets and protected transfers](docs/RDT_v0.1a.md) and [baseline tests](docs/RDT_v0.1a_Tests.md)
- [v0.1b · The cost of keeping the winner and its margins](docs/RDT_v0.1b.md)
- [v0.1c · Two-step redistribution and direct controls](docs/RDT_v0.1c.md)
- [Runtime optimization](docs/Runtime.md), [code audit](docs/Code_Audit.md) and [shared computation](docs/Efficiency.md)
