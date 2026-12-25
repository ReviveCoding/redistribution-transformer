# Separate tests of three claims about RDT v0.1a (v26)

December 24, 2026 · Additional evaluation N · Original coefficients and margin constraints retained

## Summary

The clearest contribution of v26 is a proof of feasible transport and its limits under protection constraints. None of the three performance claims met its adoption criterion on new rows. The reasons differ for standard calibration, matched constraints and the value of explicit transport.

| Research question | Key finding | Verdict |
|---|---|---|
| 1. Does it outperform standard probability calibration? | v26 1.506213, temperature scaling 1.045104, validation-selected calibrator 1.036984 | Standard calibration significantly better |
| 2. Does redistribution help under the same protection constraints? | v26 minus direct KL projection, NLL +0.00002888, 99% interval [−0.00012975, +0.00018247] | No established advantage |
| 3. Does transport produce gains that direct computation cannot reproduce? | Changing donor and recipient connections altered 10,378 predictions. A direct formula reproduced final state-dependent probabilities within $6.94\times10^{-16}$. | Path sensitivity confirmed. No independent NLL gain established. |

The strongest result concerns standard calibration. Even an oracle with unlimited transport and computation cannot bring the N mean below 1.175923 if it preserves every v25 winner margin. Temperature scaling reached 1.045104. This conclusion conditions on the sample, reference probabilities and task weights. General Ball scored 1.376236, so the argument leaves improvement over Ball possible.

## 1. Evaluation design

### 1.1 Separating new examples from earlier evaluation

We used M to reproduce results and check code. N sampled remaining groups from the same public sources after excluding the M threshold block, memory, calibration, fitting and selection blocks for three base seeds and the original evaluation block. Against 8,072 prior rows per task, overlap in source rows, groups, feature combinations and encodings was zero. New sources and future periods remain untested.

| Task | Public source | Source rows in N | Primary groups | Sensitivity analysis with coarser groups |
|---|---|---:|---|---|
| Age | [causaldata credit_cards](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/credit_cards.html) | 3,072 | 3,072 source rows | 3,072 source rows |
| Maximum temperature | [stevedata clemson_temps](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/clemson_temps.html) | 3,072 | 803 year-months | 91 years |
| Call volume | [fpp3 bank_calls](https://vincentarelbundock.github.io/Rdatasets/doc/fpp3/bank_calls.html) | 3,072 | 108 UTC dates | 35 consecutive seven-day blocks |
| Case counts | [dslabs us_contagious_diseases](https://vincentarelbundock.github.io/Rdatasets/doc/dslabs/us_contagious_diseases.html) | 3,072 | 1,555 US state-years | 51 states or districts |

N contains 12,288 new source rows in 5,538 groups. Three base models crossed with three downstream initializations yielded 9 combinations per task, 36 total and 110,592 repeated outputs. The independent sample size is smaller. Group definitions follow the earlier study. Age has no person identifier to detect repeated individuals. Random dates measure interpolation and case counts include positive observations only. All four targets use four classes defined by training quartiles. Language models and GPU throughput fall outside this experiment.

Reconstructing the original seeds and rows gave maximum development errors below $1.65\times10^{-13}$ for reference and teacher predictions. The first 600 rows matched the archived values exactly. We froze predictions and margins from v22 through v25 before attaching N labels. Downstream fitting accessed only the first 600 labels, fitting on 300 and selecting on the next 300. Earlier layers share some development data. No coefficient was chosen on N.

### 1.2 Decision rules and reproducibility

- Questions 1 and 2 use the primary v26 design A. Question 3 also tests design C, in which received state modifies the second transfer.
- NLL uses natural logs. Differences are experimental minus control, so negative favors the experiment. Keep all nine outputs per row together, resample groups within tasks and weight the four task means equally. Intervals use the 0.5% and 99.5% quantiles of 10,000 resamples.
- Adoption requires favorable results and upper endpoints below zero for all designated two-sided 99% intervals within each question. Numerical noise counts as a tie. This intersection rule bounds the sum of false adoption probabilities at 3% across three questions given valid individual intervals. It gives no simultaneous coverage for supplementary analyses.
- We froze criteria and primary code internally before scoring N, without external preregistration. Bounds, shared temperature, task exclusions and coarser grouping are supplementary. Intervals condition on the selected tasks and models and exclude full training resampling uncertainty.
- Repeating downstream fits, predictions and statistics for M and N in an isolated directory matched hashes for 160 files and 192 internal arrays. We reran memory-interrupted reconstruction and statistics sequentially. The rerun uses the same sample.

## 2. Comparison with standard calibration

Each method retained its normal calibration capabilities. v26 used teacher and reference distributions and input features. Standard calibrators received only v25 probabilities. This measures practical performance without isolating architecture under matched inputs and compute.

| Method on N | NLL | Multiclass Brier score | 15-bin ECE | Accuracy |
|---|---:|---:|---:|---:|
| v25 | 1.506181 | 0.64687 | 0.15784 | 50.68% |
| RDT v26 A | 1.506213 | 0.64757 | 0.16135 | 50.68% |
| Standard calibrator selected on validation data | 1.036984 | 0.57762 | 0.06060 | 50.94% |
| Temperature Scaling | 1.045104 | 0.57946 | 0.05337 | 50.68% |
| Ensemble Temperature Scaling | 1.044320 | 0.57950 | 0.05360 | 50.68% |
| Vector scaling on log probabilities | 1.064236 | 0.58487 | 0.07111 | 51.11% |
| Dirichlet Calibration | 1.344471 | 0.60858 | 0.10596 | 51.57% |
| Entropy-dependent temperature | 1.359874 | 0.58168 | 0.05553 | 50.68% |
| Log-probability-dependent temperature | 9.339182 | 0.59542 | 0.07416 | 50.68% |
| One-vs-rest isotonic regression | 1.127291 | 0.59007 | 0.07308 | 50.46% |
| Scaling each adjacent sorted log gap | 1.055152 | 0.58185 | 0.05374 | 50.68% |
| Temperature based on the top-two margin | 1.046672 | 0.57987 | 0.05477 | 50.68% |

Brier averages summed squared error over four classes. ECE averages per-model calibration errors from 15 equal-width confidence bins. Their rankings can differ from NLL. Log-probability-dependent temperature could assign extremely low true-class probabilities, hurting NLL. The result pertains to these implementations, regularizers and floors.

Validation selection allowed six blends with the original prediction for each of nine methods and chose once per model combination. Individual calibrator scores omit that blend. Selection adds 0.4 times the standard error of paired loss differences against the reference to validation NLL.

| Primary comparison | NLL difference for A | Paired 99% interval |
|---|---:|---|
| Temperature Scaling | +0.46110871 | [+0.40327346, +0.52431523] |
| Validation-selected standard calibrator | +0.46922907 | [+0.41269206, +0.53004779] |

Temperature scaling lowered NLL by 30.61% vs. A with zero top-class changes. However, 33 of 36 combinations selected inverse temperatures below 1. Margins shrank in 101,376 of 110,592 predictions. The validation-selected standard calibrator also changed 6,529 winners. These differences motivated question 2.

| Task | v25 | v26 A | Temperature Scaling | Validation-selected standard calibrator | Margin-preserving direct KL projection |
|---|---:|---:|---:|---:|---:|
| Age | 1.386180 | 1.385957 | 1.384873 | 1.385363 | 1.385800 |
| Maximum temperature | 0.950937 | 0.949565 | 0.877911 | 0.850595 | 0.949483 |
| Call volume | 2.887330 | 2.889946 | 1.121760 | 1.114323 | 2.890006 |
| Case counts | 0.800276 | 0.799385 | 0.795874 | 0.797656 | 0.799449 |

Call volume explained 95.9% of the gap between A and temperature scaling. Even after removing that task, the difference was +0.025416 [approximately +0.018576, +0.032308]. Overconfidence could be reduced without changing the top class.

### How much of the result follows from the mathematical limit?

Consider original probabilities $p$, winner $j$, label $y$ and new probabilities $P$. For a true label among competitors, margin protection requires $P_j/P_y\ge p_j/p_y$. Since $P_j+P_y\le1$,

$$
-\log P_y\ \ge\
L_\infty=
\begin{cases}
0 & y=j,\\
\log(1+p_j/p_y)&y\ne j.
\end{cases}
$$

The bound is approached as probabilities outside the winner and label tend to zero. Keeping the two-step ratio limits as well gives the following bound for $S=\{j,y\}$.

$$
 L_4=\log\frac{\sum_{i\in S}p_i+\tfrac14\sum_{i\notin S}p_i}{p_y}
$$

Attain it by preserving the true-class to winner ratio and maximally suppressing other competitors. These are oracle limits.

| Lower bound on attainable NLL in N | Age | Maximum temperature | Call volume | Case counts | Mean |
|---|---:|---:|---:|---:|---:|
| Original margins only | 0.615204 | 0.733386 | 2.829408 | 0.525694 | 1.175923 |
| Original margins and two-step limits | 0.878800 | 0.796425 | 2.845455 | 0.606919 | 1.281900 |

Even the first floor exceeded temperature scaling by +0.130819. The grouped 99% interval was [+0.075195, +0.193292] and the coarser interval approximately [+0.083175, +0.180759]. The inequality on this sample needs no statistical assumptions. Generalization is uncertain. Only call volume had an individual floor above temperature scaling.

Relaxing each original margin by at most $\epsilon$ gives the optimistic mean bound $\mathbb E[1_{y\ne j}\log(1+e^{-\epsilon}p_j/p_y)]$. It equals temperature scaling at $\epsilon$ of about 0.382. A competitor-to-winner ratio increase of up to 1.465× is necessary. We did not apply that relaxation, and the condition alone cannot guarantee a learned improvement.


## 3. Does redistribution help with matched protection?

### Controlled conditions

Let $m_i=\log(p_j/p_i)$ be the reference winner margin. For each final distribution $P$ we enforced

$$
 0\le \log(P_j/P_i)-m_i\le\log4,\qquad
 \|\operatorname{center}\log(P/p)\|_2\le2\log2
$$

for every competitor and checked historical margins from v22 through v25. A had zero violations at tolerance $10^{-8}$. Competitors can still change rank relative to each other.

Input-matched controls share encodings, reference probabilities, teacher distributions, logits and residual fitting. Each reselected among 48 candidates from four ridge penalties, two estimate blends and six final blends. A common function ran all branches at the selected coefficients and returned the corresponding result. Graphs and search budgets matched. Optimized standalone latency can differ.

A maximizes the worst expected NLL gain along the segment between two estimates, followed by two transfers. For their midpoint $c$, simple minimizes $D_{\rm KL}(c\Vert P)$ over the same set. Local adjusts log ratios independently. MarginBall first projects under the margins, then shrinks the log displacement along its direction to meet radius and margin-increase limits. This particular Ball policy does not exhaust all possible learners.

### Primary results on N

| Control | Control NLL | A minus control | 99% interval | A wins/ties/losses |
|---|---:|---:|---|---:|
| Direct KL projection | 1.506184 | +0.00002888 | [−0.00012975, +0.00018247] | 12·15·9 |
| Independent log-ratio adjustment | 1.506383 | −0.00017014 | [−0.00057307, +0.00026094] | 16·12·8 |
| Margin-preserving Ball | 1.506229 | −0.00001562 | [−0.00018658, +0.00014821] | 13·14·9 |
| Validation selection among projected calibrators | 1.507097 | −0.00088414 | [−0.00176663, +0.00004031] | 24·3·9 |

Combination wins treat differences within $10^{-12}$ as ties. Grouped intervals determine significance. The final comparison matches probability protection but uses only v25 probabilities, with different inputs and compute. All four intervals included zero. This does not establish equivalence.

All 9 individual protected calibrators without extra blending had higher NLL than A. Projected temperature scaling reached 1.507241, with an A difference of −0.001028 [−0.001755, −0.000207]. Selecting both calibrator and blend made superiority uncertain. The M advantage of −0.001675 [−0.003000, −0.000316] against that selection control did not replicate at the same level on N.

Even with A’s estimator and blend held fixed, differences of +0.00001059 vs. direct projection, −0.00002731 vs. local and +0.00005147 vs. marginBall all had 99% intervals crossing zero. Reoptimized winner-only cappedBase gave −0.00012945 [−0.00063390, +0.00043609].

### Where conditional gains disappear

With $I=1[y=j]$ and $h=p_j$, per-row NLL decomposes into binary winner loss and the conditional competitor contribution on mistakes.

$$
-\log p_y=-I\log h-(1-I)\log(1-h)
 -(1-I)\log\frac{p_y}{1-h}.
$$

Set the last term to zero for a correct winner and compute its denominator directly by summing the other classes. The differences on N follow.

| A minus v25 | Mean | 99% interval |
|---|---:|---|
| Binary winner loss | +0.00945646 | [+0.00743919, +0.01167770] |
| Overall contribution of conditional competitor loss | −0.00942424 | [−0.01174279, −0.00731242] |
| Total loss | +0.00003222 | [−0.00060666, +0.00074737] |

The competitor distribution improved again, but increasing winner probability erased the gain. The competitor contribution divides by all rows rather than only mistakes. We resampled row sums directly to compute intervals.

## 4. Does transport have an independent benefit?

### 4.1 Two direct replacements

A chooses its target $x$ before transport. The final two-step result $p+\beta(x-p)$ can be returned directly. Tests covered the same-coefficient formula and an independently reoptimized twin.

C uses imported state to reduce the second transfer. We checked whether its gate could be computed without constructing each donor and recipient state. With outer-product coupling all recipients receive the same proportional donor mixture.

Define target outflow $d_i=(p_i-x_i)_+$, inflow $a_i=(x_i-p_i)_+$ and $\alpha=2/(2+x_j/p_j)$. Let $t_i$ denote initial teacher state and $\nu_i$ the initial second moment minus $t_i^2$. Two statistics summarize the incoming distribution.

$$
 \mu=\frac{\sum_i d_i t_i}{\sum_i d_i},\qquad
 V=\frac{\sum_i d_i[\nu_i+(t_i-\mu)^2]}{\sum_i d_i}.
$$

Setting $b_i=\alpha a_i,\ r_i=b_i/(p_i+b_i)$ gives the squared change in mean and the mixture variance below.

$$
 D_i=b_i r_i^2(\mu-t_i)^2,\qquad
 S_i=b_i[(1-r_i)\nu_i+r_i V+r_i(1-r_i)(\mu-t_i)^2].
$$

Thus the second-transfer coefficient $g=(1-\sum D_i/\sum(D_i+S_i))^4$ can be computed directly to output

$$
 P_C=p+\beta[\alpha+(1-\alpha)g](x-p)
$$

Return $p$ if no mass moves. The implementation floors the denominator at $10^{-30}$. Donor information remains, but the 4×4 transport matrix and intermediate node states can be omitted. This equivalence is specific to the coupling and does not extend to arbitrary interlayer communication.

| Implementations on N | Maximum probability difference | Maximum row-level NLL difference | Probability difference above $10^{-10}$ |
|---|---:|---:|---:|
| A vs. same-coefficient endpoint | About $3.33\times10^{-16}$ | About $3.55\times10^{-15}$ | 0 |
| A vs. independently reoptimized twin | About $3.33\times10^{-16}$ | About $3.55\times10^{-15}$ | 0 |
| C vs. direct formula above | Below $6.94\times10^{-16}$ | Below $3.56\times10^{-15}$ | 0 |

### 4.2 Removing states and donor identity

With C weights fixed, C_full performs the entire second move without reading state. C_null replaces only outgoing values with shared first and second moments across four nodes, retaining residual states and the plan. Removing donor identity also changes message variance, so this intervention cannot isolate a pure connectivity effect.

| Comparison | C minus control NLL | 99% interval |
|---|---:|---|
| Direct form of C | Numerically zero | Numerically zero |
| Remove donor information | −0.00000286 | [−0.00002043, +0.00001435] |
| Remove state gate | −0.00001874 | [−0.00006100, +0.00002190] |

In a supplementary comparison C scored 1.506164, 0.00004969 below A with nominal 99% interval [−0.00009910, −0.00000116]. C and A were tuned separately. Removing only the gate at fixed C weights gave uncertain gains. C minus direct KL was −0.00002080 [−0.00018953, +0.00014327]. The small difference cannot establish a causal transport effect.

### 4.3 Rewiring at identical transfer volumes

We held donor and recipient totals fixed. Sort each side by teacher state and assign edge flow by overlap length of cumulative mass intervals. Compare identical ordering with reversing recipients alone. Both keep first-step probabilities and total movement fixed while altering the messages. The second target stays fixed, allowing only state-dependent execution rates to differ.

- Among 110,592 predictions, 18,733 had at least two donors and two recipients and could be rewired. Maximum errors in row sums, column sums and first-step arrivals stayed below $1.12\times10^{-16}$.
- Maximum probability changes exceeded $10^{-10}$ for 10,378 outputs. The largest individual probability and NLL differences were 0.007253 and 0.018499.
- Mean NLL for same minus reverse order was +0.00000016 [−0.00000244, +0.00000282]. Both comparisons of the original C with these alternatives also included zero.

Transport paths can change predictions. Evidence that the original path consistently chooses better predictions is insufficient. A direct formula reproduces the current outer-product coupling.

## 5. Additional findings and limitations

We applied the inverse temperature estimated on the first 300 v25 rows to every downstream method. This diagnostic preserves the winner but relaxes original margins. It leaves the primary v26 result intact.

| Apply a common temperature | M NLL | N NLL |
|---|---:|---:|
| v25 | 1.041166 | 1.045104 |
| v26 A | 1.039396 | 1.043522 |
| Direct KL projection | 1.039211 | 1.043440 |

On N, A minus v25 was −0.00158272 [−0.00196812, −0.00120498]. The difference vs. direct projection at the same temperature was +0.00008218 [−0.00004342, +0.00020358]. Reducing overconfidence exposed downstream gains without establishing that transport was necessary. Coarser grouping preserved both conclusions.

Keep full-margin experiments separate from winner-only calibration. The former test protection and efficiency, the latter calibration quality. To isolate the path, use both direct formulas and interventions preserving donor and recipient totals. The results did not warrant adoption of the three claims or replacement of v26.

## 6. Evidence and replication

Q1, Q2 and Q3 in the [results](../results/a_tests.csv) identify designated controls. Others are supplementary. The original archive included statistical and row-level paths, code, evaluation inputs, coefficients, search traces, donor interventions and rerun hashes. The public package contains aggregate tables.

External calibrators implement transformations from the papers below. The original calibration guide documented fits and numerical conventions. RankGap fits a positive scale to each of three adjacent sorted log-probability gaps. MarginTS fits a positive two-parameter inverse temperature to NLL using the top-two gap. These diagnostic models make no claim to reproduce complete published algorithms.

1. Guo et al., [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), ICML 2017.
2. Kull et al., [Beyond Temperature Scaling](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html), NeurIPS 2019.
3. Zhang et al., [Mix-n-Match](https://proceedings.mlr.press/v119/zhang20k.html), ICML 2020.
4. Balanya et al., [Adaptive Temperature Scaling for Robust Calibration of Deep Neural Networks](https://arxiv.org/abs/2208.00461).
