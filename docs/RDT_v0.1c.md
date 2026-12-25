# RDT v0.1c (v28) | Two-step redistribution and direct controls

This report retains the original experiment identifiers and paths. See the [current guide](../README.md) and [archive instructions](Archive.md). A correction to Section 3.2 gives 0 wins, 5 ties and 4 losses for television vs. v27 over 9 combinations. The task mean is unchanged.

## Study scope

December 24, 2026 · Four-class probability prediction · Single-row CPU inference · Research candidate

## Decision

v28 preserved all winner-to-competitor margins. On P, four tasks with groups disjoint from prior data, it reduced mean NLL by 0.000251 vs. strict v27, or 0.0215%. It scored 0.019000 above general Ball with the same inputs and 0.000133 above reoptimized direct KL with the same margins. An independent redistribution advantage remains unestablished.

| Test | Main result | Assessment |
|---|---|---|
| Existing margins | In 110,592 predictions on P, zero v22–v25 margin drops beyond tolerance and zero winner changes | Passed |
| Cumulative margins | Protecting all observed v22–v27 margins gave NLL 1.164377, direct KL 1.164264 and general Ball 1.144526 | Zero violations, behind both controls |
| Improvement over strict v27 | NLL 1.164600 → 1.164349. Ahead on 3/4 tasks and 5/9 seed combinations. | Small, uneven improvement |
| General Ball | 1.145349. A separate direction-optimized Ball scored 1.147031. | Behind both |
| Direct correction at matched margins | Reoptimized direct KL scored 1.164216. The 99% interval for the v28 difference included zero. | No established advantage |
| Distinct effect of the coupling | Maximum probability difference vs. scalar direct form below $5.56\times10^{-17}$ | Direct computation possible in this implementation |
| Full single-row time vs. v19 | Final mean 303.63 → 100.49 µs, 3.02×. Separate shared correction experiment 3.26×. | Below 100× |

Single-row time runs from one encoded row to four returned probabilities. Inputs and validation search budgets matched, while execution times varied. In the final comparison v28 took about 2.5% longer than general Ball and 3.1% longer than direct KL and lost on NLL to both. Timing excluded raw reads, encoding, server communication and GPU processing.

We retained v27 winner-preserving and free probabilities as distinct paths. Their results do not enter the margin-preserving v28 scores. The default model and weights stayed fixed. v28 was not adopted as the deployment default.

## 1. Why v27 stalled

### A wrong winner cannot give back probability

The primary protected reference $p$ is the v25 prediction used for strict v27 comparisons. Section 3.4 separately protects all margins raised by v26 and v27. Let $j$ denote the winner, $x$ the new distribution and $m_i=\log(p_j/p_i)$ the original log margin. For every competitor we require

$$
0\le \log(x_j/x_i)-m_i\le \log4
$$

The left inequality gives $x_i\le p_i x_j/p_j$. Summing implies $x_j\ge p_j$, precluding any reduction of winner overconfidence. More strongly, $x_j=p_j$ implies $x_i=p_i$ for all classes. Changing any competitor probability requires increasing the winner probability.

With conditional competitor distribution $r_i=x_i/(1-x_j)$, loss on an error is

$$
-\log x_y=-\log(1-x_j)-\log r_y.
$$

As the second term falls, the first increases or stays constant. Better competitor information can therefore coexist with higher total loss.

### How much can an oracle recover?

Fix the final v27 winner probability $H$. If competitor $y$ is correct, its maximum feasible probability is given below. The final blending coefficient is free in this calculation.

$$
x_y^{\max}=\min\left\{\frac{H p_y}{p_j},\quad
1-H-\frac{H}{4p_j}\sum_{i\notin\{j,y\}}p_i\right\}.
$$

The first term caps the true competitor. The second subtracts the minimum mass required by remaining competitors. When the winner is correct, loss already equals $-\log H$. For feasible $H$ this limit is attainable.

On new O groups, strict v27 at 1.141174 trailed general Ball with the same estimate at 1.075071 by 0.066103. Fixing $H$ and letting the oracle reallocate all competitor mass yielded 1.139133 at best, recovering only 3.09% of the gap. Separately, fixing only the validation blend gave an oracle score of 1.099458. Zero blends accounted for 70.37% with equal task weighting. The two bounds condition on different choices.

Projecting the same estimate $c$ by KL onto progressively tighter regions without labels also exposes the bottleneck.

| Constraints added in order for new O groups | Increment in $D_{\rm KL}(c\Vert x)$ from prior step | Observed NLL |
|---|---:|---:|
| Keep the winner on top | 0.006981 | 1.036079 |
| Original winner probability floor | 0.047804 | 1.094629 |
| Per-competitor margins | 0.036894 | 1.139331 |
| Two-step transport limits | 0.000022 | 1.139271 |
| Original validation blend | 0.002894 | 1.141174 |

Relaxing only the two-step capacity offered limited potential. The KL increments use estimated distributions and can differ from realized NLL increments. We checked bounds and optimality in 896 independent linear programs over 128 random problems. The original strict v27 theory note contains the derivation and historical calculations.

### Why strict redistribution cannot uniformly outperform general Ball

Let $a_i=\log(x_i/p_i)$. Its four components span at most $\log4$. Numbers spanning $L$ have variance at most $L^2/4$, so

$$
\|a-\bar a\mathbf 1\|_2^2
=4\,\operatorname{Var}(a)\le(\log4)^2.
$$

Every strict four-class output therefore lies inside a winner-preserving general Ball of centered log radius $\log4$. The reverse inclusion fails. Moving from $p=(0.7,0.1,0.1,0.1)$ to $x=(0.55,0.15,0.15,0.15)$ retains the winner and has centered log displacement about 0.56 but reduces its margins.

If general Ball policies on the same information can express every strict policy, their optimal NLL is at most the strict optimum. This does not decide a finite-budget comparison or equalize execution costs. We therefore tested performance and cheaper direct equivalents separately.

## 2. Design changes in v28

Earlier approaches could log transfers after choosing the endpoint. Here the first donor-recipient pairing identifies which experts support that move and changes the next transfer. The design reuses subset movement from v25, ratio protection from v26 and the experts and direct controls from v27.

### 2.1 Joint proposals over seven subsets and net movement

Let $m$ be the current distribution and $c$ a trusted prediction. Evaluate every nonempty subset $S$ of the three competitors, seven in total. With $u=m(S)$ and $v=c(S)$, scaling the original subset weights by $1-d$ gives

$$
x_i^S=m_i\frac{1-d\mathbf1_{i\in S}}{1-du},\qquad
G_S=-\log(1-du)+v\log(1-d).
$$

The quantity $G_S=\sum_i c_i\log(x_i^S/m_i)$ measures expected NLL reduction under the predictive distribution. Total outflow is $du(1-u)/(1-du)$. Weight positive values of $G_S$ to power 1 or 3 and blend with a no-movement option. First cancel opposing virtual flows at each node.

The single-aggregation `net` variant chooses $d\in\{0.25,0.5,0.75\}$ by validation. Realizing the target by two net transfers moves exactly $\|x-p\|_1/2$. Extra virtual proposals require no repeated transmission.

### 2.2 Revising the second transfer using evidence from the first

The primary `pair` policy differentiates gain at each step to obtain proposal strength.

$$
d_S=\operatorname{clip}\left(\frac{u-v}{u(1-v)},0,d_{\max}\right),
\quad d_{\max}\in\{0.125,0.25,0.5\}.
$$

The sign of $G'_S$ equals that of $u-v-du(1-v)$, making the value optimal on the interval. Let $x$ be the blended first-step distribution and $M$ the total net mass sent and received. Normalize the two sides into $a,b$ and overlap cumulative intervals in class order to obtain coupling $F$. Actual movement is $MF$.

Experts $E_e$ comprise the original teacher, multiclass tree, teacher residual tree, ordinal model, ridge residual and uniform distribution. The first estimate uses the simple mean of the first five or an equal blend of that mean and the v27 validation mixture. Candidates share upstream computation, input seeds, training rows, teacher, trees and ridge coefficients.

$$
r_{ei}=\frac{E_{ei}-p_i}{E_{ei}+p_i},\qquad
s_e=\frac{M}{M+0.005}\sum_{i,k}F_{ik}[-r_{ei}]_+[r_{ek}]_+,
\qquad w'_e\propto w_e\exp(\eta s_e).
$$

Give more weight to experts that simultaneously see an overestimated donor and underestimated recipient. A small movement has a small effect. Set $\eta$ to 2 or 8. Compute $h=\sum_e w'_eE_e$ and use $v=\max(c(S),h(S))$ in step two. Exclude first-step recipients from all second-step donor sets.

For $d\ge0$, $G_S$ decreases with $v$. Retain only transfers with $G_S\ge0$ even under the less favorable distribution. By log concavity, blending proposals and then mixing with the original cannot worsen expected NLL under $c$. This does not guarantee improvement under the true distribution or retain the exact v26 minimax optimum across its two original estimates. The v26 computation remains a separate control.

### 2.3 Conservation and the limits of direct reproduction

Each proposal retains the competitor-to-winner ratio or multiplies it by $1-d$. With fixed input, linear protection inequalities survive probability mixing. With $d\le0.5$ at each step, every donor sends at most half its mass and each margin grows by at most $\log2$. Two steps preserve the original floors and the $\log4$ growth limit.

With four disjoint donor and recipient classes and fixed totals, the coupling has at most one degree of freedom. Only two donors and two recipients permit adjusting independent coupling $ab^\top$ by one term with coefficient $\rho=\min(a_1,b_1)-a_1b_1$. With donor evidence $L_1,L_2$ and recipient evidence $R_1,R_2$, the expert-specific correction is

$$
\rho(L_1-L_2)(R_1-R_2).
$$

Multiplying by the common mass factor reproduces the original message. More experts do not increase coupling freedom among four classes. `direct` uses this formula to remove the matrix. `marginal` removes the interaction term and reselects parameters. `static` removes feedback and reselects the second-step no-move weight.

## 3. New and historical evaluation

### 3.1 Data and procedure

H through M cover 24 tasks and 73,728 evaluation rows. N and O add samples for the four M tasks. We reconstructed v25, v26, strict v27, v27 Ball and winner-preserving v27 across 96 files. Across 480 comparisons, maximum absolute per-seed mean NLL error was below $1.7\times10^{-14}$. In H, `life_2103` lacked one class in its first 300 rows. The archived v27 procedure substituted teacher probabilities for three tree types. P has no such exception.

P uses previously unused rows. Among eligible stages with restorable models and sufficient samples, we selected tasks with the most remaining groups. Each source had zero overlap with its earlier 8,072 rows in row identifiers, defined groups, features and encodings.

| Task | Source | Group definition | New groups | New rows |
|---|---|---|---:|---:|
| family | wooldridge/labsup | Source row | 3,072 | 3,072 |
| survey | stevedata/anes_partytherms | Respondent uid | 2,957 | 3,072 |
| television | stevedata/TV16 | Respondent uid | 3,072 | 3,072 |
| exam | mlmRev/Chem97 | School | 1,147 | 3,072 |
| Total | | | 10,248 | 12,288 |

The four-class tasks use new samples from the same sources. Different family rows might represent the same person or household. Class order matters, so applications to unordered language tokens require separate evidence. External datasets and large language models remain untested.

We fixed inputs and prediction code before scoring P. The protocol and `frozen.sha256` were internal records without external preregistration. Crossing three base models with downstream seeds 201, 202 and 203 yielded 110,592 predictions on 12,288 observations. Trees trained on 300 rows and refit on 600 after 300 validation rows. We removed evaluation labels before prediction. Mixture and policy selection shared validation data and are dependent.

Two estimates, three strengths, two settings each for two more parameters and four blend rates yielded 96 validation combinations per policy, including duplicate inactive outputs. Selection minimized mean validation NLL plus 0.4 times the standard error of row differences vs. reference. v25 through v27 used their original rules. The main comparison matched estimators and search counts. CPU instructions and elapsed times differed.

- General Ball projects the corrected target to keep the winner, then caps centered log displacement at radius $\log4$. `rich_signed` optimizes bidirectional log displacement separately for seven subsets and weights by gain.
- `rich_joint` jointly projects onto the feasible margin set by KL. `rich_local` clips log ratios individually. Each reselects a temperature-related log coefficient from 0.8, 1 and 1.2 plus smoothing and residual strength.
- `rich_winner` fixes only the winner. `rich_unconstrained` removes both winner and margin constraints. Both diagnose constraint costs.
- `marginal` and `static` remove coupling or feedback and reselect. `fixed` and `no_feedback` intervene with the primary parameters fixed. These controls and the scalar reconstruction `direct` isolate transport.

Average the nine seed losses per row and weight task means by 1/4. Paired group resampling within each task used 20,000 draws. The 99% percentile intervals condition on tasks and training seeds. They do not generalize to new tasks or training seeds or give simultaneous coverage across comparisons.

### 3.2 Results on P

Differences subtract the comparator from v28. Negative values favor v28. Wins count seed combinations with a lower task-averaged loss.

| Comparator | Comparator NLL | Difference | 99% interval | Wins / 9 |
|---|---:|---:|---:|---:|
| v25 | 1.168530 | −0.004180 | [−0.004875, −0.003469] | 9 |
| v26 | 1.167283 | −0.002934 | [−0.003540, −0.002324] | 9 |
| Strict v27 | 1.164600 | −0.000251 | [−0.000479, −0.000013] | 5 |
| General Ball | 1.145349 | +0.019000 | [+0.016608, +0.021437] | 0 |
| Bidirectional subset Ball | 1.147031 | +0.017318 | [+0.015570, +0.019151] | 0 |
| Direct KL with equal margins | 1.164216 | +0.000133 | [−0.000067, +0.000337] | 3 |
| Individual clipping with equal margins | 1.164305 | +0.000044 | [−0.000425, +0.000512] | 5 |
| Reoptimized independent coupling | 1.164349319 | +0.000000072 | [−0.000000117, +0.000000277] | 3 |
| Reoptimized fixed estimate | 1.164392 | −0.000043 | [−0.000071, −0.000014] | 5 |
| Scalar direct formula without transport | 1.164349391 | 0 | [0, 0] | 0 |
| Winner only | 1.146940 | +0.017409 | [+0.014977, +0.019934] | 0 |
| Unconstrained direct correction | 1.140939 | +0.023410 | [+0.020504, +0.026428] | 0 |

| Task | Strict v27 | v28 | General Ball | Bidirectional subset Ball | Direct KL with equal margins |
|---|---:|---:|---:|---:|---:|
| exam | 1.044566 | 1.044067 | 1.044307 | 1.036618 | 1.045134 |
| family | 1.285999 | 1.285232 | 1.271543 | 1.272868 | 1.285384 |
| survey | 0.997383 | 0.996039 | 0.950403 | 0.963154 | 0.995917 |
| television | 1.330452 | 1.332060 | 1.315145 | 1.315484 | 1.330431 |

On exam, v28 scored 0.000240 below general Ball with a 99% interval [−0.005545, +0.005147]. Bidirectional Ball did better. Removing survey reverses the mean difference vs. v27 to +0.000113. On television, the corrected comparison vs. v27 is 0 wins, 5 ties and 4 losses across nine combinations. Every leave-one-task-out gap to general Ball was at least +0.010121.

Across H through M, v28 scored 1.235725 vs. 1.235913 for v27, a difference of −0.000188. Across 24 tasks there were 14 wins, 1 tie and 9 losses. The 99% interval from 50,000 task resamples was [−0.000571, +0.000131]. Against matched-margin direct KL the counts were 12 wins, 1 tie and 11 losses. General Ball won all 24 tasks. On all of N and O, v28 scored 1.504995 and 1.504152, slightly below v27 but above Ball at 1.371145 and 1.368961. N and O reuse sources and were excluded as eight additional independent tasks.

### 3.3 Decomposing gains and losses

On P both v28 and general Ball achieved 45.27% accuracy. Ball reduced at least one prior margin in 84.39% of predictions. The contributions below include the weight of each subset in total NLL.

| Comparison | Contribution from correct original winners | Contribution from incorrect original winners | Total |
|---|---:|---:|---:|
| v28 − general Ball | −0.026183 | +0.045183 | +0.019000 |
| v28 − v27 | −0.000520 | +0.000269 | −0.000251 |

In 68.80% of cases general Ball reduced the original winner probability. These cases contributed +0.016317 or 85.88% of the gap. This decomposition identifies the affected cases without estimating a causal constraint effect.

Actual movement occurred in 44,595 first steps and 44,090 second steps. Independent coupling changed expert messages in 17,432 cases. With primary parameters fixed, final probability changes exceeded $10^{-10}$ for only 2,233 predictions, or 2.02%. The conservative second step absorbed most changes. Removing only feedback at fixed parameters gave a v28 difference of $+2.88\times10^{-7}$ with an interval including zero. The small gain over a reoptimized static estimate cannot be attributed to coupling alone.

Minimum margin change on P vs. v22 through v25 was at least $-2.67\times10^{-15}$ and maximum increase vs. v25 about 0.990. The largest per-step outflow fraction stayed below 0.486361 and log movement below 0.693145 with zero retransmission. Recomputing in reverse order produced zero row-level loss differences. Across all seeds on fixed P inputs, seven C++ and Python downstream paths agreed in row NLL within $1.78\times10^{-15}$.

The two-step label oracle scored 0.8081675. Lifting only the increase cap gave a margin-only floor of 0.6387092. These are oracle limits. A particular trained Ball could be beaten mathematically, but the available information did not identify the right moves.


### 3.4 Sensitivity to cumulative protection from v22 through v27

For each prediction and competitor, use the maximum winner margin across v22, v23, v24, v25, v26 and strict v27. This post-hoc sensitivity check reused P after the primary results and differs from the fixed protocol in Section 3.1. The winner-changing v27 variant is outside this lineage.

$$
L_i=\max_{k=22,\ldots,27}\log\frac{p^{(k)}_j}{p^{(k)}_i},
\qquad U_i=m_i+\log4\quad(i\ne j),\qquad L_j=U_j=0.
$$

Start at $b=\operatorname{softmax}(-L)$, apply v28 and clip final margins at $U_i$. Reconstruct and check two-step net transport from $p$ to the endpoint. Virtual proposal midpoints and actual transfer midpoints are distinct. Cumulative floors apply to final outputs. After clipping we make no additional assumption about the predictive loss guarantee from Section 2.2.

For matched direct KL use $\ell_i=p_j\exp(-U_i), u_i=p_j\exp(-L_i)$. Projecting $c$ yields

$$
x_i=\operatorname{clip}(c_i,\lambda\ell_i,\lambda u_i),\quad \sum_i x_i=1.
$$

Include the winner in this expression. Free coordinates remain at $c_i$. Boundary coordinates share the remaining mass in proportion to their bounds. This satisfies the first-order NLL conditions. Maximum first-order gain over every vertex direction in 4,096 random problems was below $3.98\times10^{-16}$. Direct KL reselected its blend with $b$. General Ball interpolates in log coordinates between a corrected target within the allowed radius around $p$ and $b$. All three methods received identical floor information and searched 96 validation candidates each.

| Cumulative comparison | NLL | 99% interval for v28 minus comparator NLL |
|---|---:|---:|
| Combined lower bounds $b$ without further movement | 1.164886 | [−0.000654, −0.000364] |
| Strict v27 | 1.164600 | [−0.000643, +0.000204] |
| Cumulative v28 | 1.164377 | Reference |
| Reoptimized direct KL with equal cumulative margins | 1.164264 | [+0.000001, +0.000222] |
| General Ball with the same lower-bound information | 1.144526 | [+0.017539, +0.022119] |
| Scalar form of the same calculation | 1.164377 | [0, 0] |

Across 110,592 predictions there were zero floor violations and the minimum numerical difference was at least $-8.89\times10^{-16}$. There was no retransmission and maximum outflow fraction was at most 0.499072. There were 11,940 changes from $b$. Wins were 5/9 vs. v27, 1/9 vs. direct KL and 0/9 vs. general Ball. Reruns matched raw array and summary hashes. Direct correction using the same degrees of freedom also captured the improvement over bare cumulative floors. Single-row latency of this extension was not measured separately.

## 4. Single-row performance

### Measurement scope

We used 48 models from H, I, J and L where v19 could run on identical inputs, with downstream seed 201. This is separate from P scoring. From a resident encoded row to four probabilities, timing included invocation, shared attention, two tree ensembles, SVC, candidate and prior optimization, fallbacks and each downstream method. No predictions were retrieved by row number. Shared C++ outputs matched. The archived v19 backend uses Python and NumPy. Implementations differ in language and degree of C++ optimization.

Linux x86-64, AMD EPYC 9V74, GCC 14.2, one pinned CPU, C++17, O3, native instructions and floating-point contraction disabled. We corrected for branch sampling on H, I and J and used 32 requests per model on L. Methods rotated over the same 1,256 requests. Three final rounds gave 3,768 measurements per method and 30,144 across eight methods. Means and percentiles use model and branch weights.

### C++ changes and results

The shared linear program stores contiguous columns and compares reduced costs with SIMD while preserving tie order. Running 12,773 archived cases twice in different orders gave 25,546 matching return codes and results. A separate prior comparison lowered mean CPU time from 807.86 to 751.88 µs. Of 147,456 rows, 7,596 used this branch and 5 fell back to the previous optimizer. C++ also evaluated the tree and ridge experts.

| Final comparison | Mean (µs) | p50 μs | p95 μs | Speedup vs. v19 |
|---|---:|---:|---:|---:|
| v19 | 303.63 | 63.60 | 751.39 | 1.00 |
| Primary v28 model | 100.49 | 40.26 | 363.60 | 3.02 |
| Direct form with identical probabilities | 98.37 | 39.25 | 307.65 | 3.09 |
| Reoptimized independent coupling | 96.01 | 38.98 | 357.74 | 3.16 |
| Direct KL with equal margins | 97.49 | 39.12 | 328.67 | 3.11 |
| General Ball | 98.08 | 40.00 | 301.94 | 3.10 |

The three primary speedups were 3.023×, 3.059× and 2.982×. Mean thread CPU time fell from 302.66 µs for v19 to 99.77 µs for v28, or 3.03×. Reaching 100× from the final v19 mean requires 3.036 µs or less, another 33.1× for v28. The 2.12 µs difference from the direct formula may change on future hardware.

Initially the strict direct control also performed the final two transfers. That run measured 341.62 µs for v19 and 104.88 µs for the main model, or 3.26×. The final experiment removed redundant direct transfers and kept the same numerical boundary. Both measurements are retained. The reference timing changed too, so the code change cannot explain the full difference.

The original compact `lite_net` protocol reached 3.14× in three separate measurements. Here v19 took 362.462 µs and shared inputs alone took 50.718 µs. With the same shared cost and zero downstream time, the ceiling would be 7.15×. This estimate applies to the current serial CPU implementation. A different front end requires its own analysis. Timing the complete primary C++ backend extended the original plan.

### Cost of numerical safeguards

Across 147,456 rows from H, I, J and L, v19 reached 1.299691 NLL. Archived v28 reached 1.276672476 and unguarded native v28 reached 1.276672476. Guarded outputs scored 1.276673289. Small changes in earlier probabilities motivated tightening margin increases to $[10^{-5},\log4-10^{-5}]$. The minimum gain over the archived reference was 0.00000569 with no winner changes or violations. The safeguard cost about 0.000000812 NLL. Acceleration therefore retained a small numerical cost. The tested error range may change with hardware or data.

On this timing cohort, direct KL scored 1.277027 and general Ball 1.229605. The historical advantage over direct KL did not replicate on P. Keep these results separate from the primary P and cumulative comparisons.


## 5. Research assessment and hypotheses

The results worth retaining are cumulative per-competitor protection, two-step spending and retransmission checks, and interventions isolating how evidence from one transfer affects the next. The v26 protection path retained in v27 and other v27 probabilities remain available. These results do not justify replacing them.

Two bottlenecks differ. A wrong winner cannot lose probability, leaving fewer actions than general Ball. Under matched constraints the coupling among four outputs reduces to one scalar. If a new estimator detects more errors, direct KL and Ball must receive that signal too. Its gains cannot be credited to redistribution.

### 5.1 Estimate winner overconfidence cost before moving

Let $p_j$ be the current winner probability, $x_j>p_j$ the candidate and $a$ the conditional probability that the winner is correct. For conditional competitor log-score improvement $D$, the actual expected gain from switching is

$$
a\log(x_j/p_j)+(1-a)
\left[\log((1-x_j)/(1-p_j))+D\right].
$$

Therefore, for $a<1$ the required threshold for $D$ is

$$
D > \log\frac{1-p_j}{1-x_j}
-\frac{a}{1-a}\log\frac{x_j}{p_j}.
$$

Future work can cross-fit by training group to estimate $D$ and $a$ separately for each candidate and abstain on uncertain moves. This could mitigate error costs while preserving margins. Give the same estimator to general Ball and direct controls. The present study does not establish its superiority.

### 5.2 Test whether coupling retains useful information

First ask whether two assignments with identical donor and recipient totals produce different subsequent observations. For example, combine source-specific states received from evidence tokens with queries in the next layer. Measure coupling freedom before aggregation to four outputs and the change in next-layer loss. Train controls with equal node memory and direct interactions of equal size. Reject a distinct transport advantage if rewiring leaves downstream loss unchanged or a direct formula reproduces it at the same cost. This extends the state propagation tested in v20.

### 5.3 Entry requirements for the latency goal

The 100× target allows 3.036 µs for both stages combined. Time the shared front end independently first. Priorities are exact early termination for prior optimization, fused native tree and SVC calls and skipping work only when it cannot alter decisions. Measure cross-request caching and batching separately from independent batch-one inference. A learned approximate front end defines a new model. Rerun v19 and all redistribution controls with the same front end.

## 6. Evidence locations

- Historical v27 derivations, `theory/diagnostic_macro.csv` and `theory/lp_checks.csv` recorded the bounds. The final KL cost for new O groups in Section 1 rounds $0.09459352-0.09170001=0.00289351$.
- Historical split and replication records include `fresh/README.md`, `fresh/group_audit.csv`, `summary/replay.csv` and `summary/P_repeat.csv`. See the public [group audit](../results/groups.csv).
- Original primary comparisons used `summary/P_pairs.csv`, `summary/history24.csv` and `summary/seed_scores.csv`. Raw losses were in `relay/P` and `results/P` with decompositions in `summary/P_decomposition.csv` and `summary/relay.csv`. Public tables include [P comparisons](../results/c_P.csv) and [historical results](../results/c_history.csv).
- Cumulative replay originally used `envelope.py`, `envelope_scores.csv`, `envelope_audit.csv` and `envelope_raw.npz`. See the [aggregate table](../results/c_cumulative.csv).
- Historical timing files were `full/times.csv`, `full/raw`, `full/common_guard`, `full/deployment.csv` and `full/fresh_check.csv`. The historical speed guide covered only compact and shared paths. See [timing results](../results/c_timing.csv).
- See the [archive guide](Archive.md) for the retained replay procedures. Findings rely on project derivations and measurements without claiming priority over all prior work.
