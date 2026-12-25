# RDT v0.1b (v27) | Separating estimation from winner protection

This historical report retains original version numbers and paths. See the [current guide](../README.md) and [archive instructions](Archive.md).

## Study scope

December 24, 2026 · Rechecking earlier results, new evaluation O, mathematical limits and implementation tests

## What improved?

Keeping the original winner while changing the probabilities lowered mean NLL from 1.141174 for v26 to 1.036079 on 3,660 rows in unused groups, a 9.21% reduction. At identical top decisions this was 4.94% below temperature scaling and 1.21% below the earlier residual model with the same winner constraint. Accuracy stayed at 46.85%.

The decisive check removed transport. The previous winner index and the new estimate reproduced all 95,040 additional predictions exactly. Better estimates and relaxed margins explain the improvement. No independent NLL contribution from explicit mass movement was established.

If a single prediction must preserve every margin, retaining v26 remains reasonable. The strict candidate beat v26 on 19 of 24 historical tasks but effectively tied on new groups and still lost to general Ball with the same inputs. v27 remains a research candidate.

| Use case | Recommendation | Evidence and cost |
|---|---|---|
| Protect and audit decisions using existing margins | Keep v26 outputs intact | Retain historical bounds, transfer traces and the conditions for preserving decisions under adversarial logit perturbations |
| Report probabilities while keeping the top class | Test separate winner-preserving probabilities | NLL 1.036079 on new groups. Most cases lose some margin. |
| Reoptimize both accuracy and probabilities | Evaluate a separate unconstrained predictor | NLL 1.028640 and accuracy 50.25%. The winner may change. |
| Achieve all goals with a single margin-preserving prediction | Defer adoption | On new groups the strict candidate scored +0.0000004 vs. v26 and +0.063036 vs. general Ball. |

## 1. Recurring explanations in earlier results

We reviewed 16 original reports from v11 to v26, the Ball analysis, the separate v26 tests, 16 v12 checklist items and 600 follow-up comparisons. Original versions v1 through v9 were unavailable. Only replication records in v11 documented v10. The appendix lists results and conditions. Historical source paths and hashes appeared in the evidence archive under `history`. This review did not retrain every previous version.

| Period | Finding | Implication for the next design |
|---|---|---|
| v11~v13 | Expanded correction region | More recoverable mistakes also brought more incorrect corrections. Retain a predictor-only control. |
| v14~v19 | Improved direction cost, sparsity and margin protection on the same candidates | The probability advantage disappeared when general Ball received the same estimates and corrections. |
| v20~v23 | Forwarded node states, post-transfer decision changes and joint training | The path can affect the output. Superiority over a refitted direct model needs a separate test. |
| v24~v26 | Better conditional allocation to the true class when the winner was wrong | Winner overconfidence offset competitor gains. Prioritize total NLL against the preceding model. |

On N, the teacher distribution t alone reached 0.935148 and the free residual model 0.926293. Both beat v26 at 1.506213. This motivated measuring how much predictive information was lost to protection.

### Exact two-part loss decomposition

Let $j$ denote the prior winner, $y$ the true label and $x$ the output. Then $a=x_j$ and $r_i=x_i/(1-a)$ is the conditional distribution among competitors.

$$
-\log x_y =
-\mathbf{1}_{y=j}\log a-\mathbf{1}_{y\ne j}\log(1-a)
-\mathbf{1}_{y\ne j}\log r_y.
$$

The first two terms form a binary loss for the prior winner. The final term measures competitor loss for errors using all rows as denominator. Adding the two differences gives the total NLL difference.

| Evaluation set and comparison | Change in binary winner loss | Change in competitor contribution | Total |
|---|---:|---:|---:|
| M, v26 vs. v25 | +0.009832 | −0.010054 | −0.000222 |
| N, v26 vs. v25 | +0.009456 | −0.009424 | +0.000032 |
| All O, v26 vs. v25 | +0.010438 | −0.010662 | −0.000224 |
| New O groups, strict candidate vs. v26 | −0.000785 | +0.000785 | +0.0000004 |
| New O groups, winner-preserving candidate vs. v26 | −0.061784 | −0.043311 | −0.105095 |

Isolating an improving term overstates the gain. On N, call volume explained 95.87% of the deficit vs. temperature scaling and 74.82% vs. general Ball. Even excluding it, v26 was worse by 0.025416 and 0.043634 respectively. The investigation therefore covers both call-volume overconfidence and constraints elsewhere.

## 2. Mathematical limits of existing margins

Use v25 as reference $p$ and define $m_i=\log(p_j/p_i)$. The strict condition on each competitor is

$$
0\le \log(x_j/x_i)-m_i\le\log 4.
$$

The lower bound and unit mass imply $1\le x_j(1+\sum_{i\ne j}p_i/p_j)=x_j/p_j$, hence $x_j\ge p_j$. The winner probability cannot fall even with strong evidence of an error. On mistakes $x_y\le1/(1+\exp m_y)$. With known labels and unrestricted transport, loss still has the following floor.

$$
L_{\infty}=\mathbf{1}_{y\ne j}\log(1+\exp m_y).
$$

Under the two-step limits the optimum keeps winner and label weights unchanged and divides the others by four. The set $S=\{j,y\}$ avoids double counting a correct winner.

$$
L_4=\log\frac{\sum_{i\in S}p_i+\tfrac14\sum_{i\notin S}p_i}{p_y}.
$$

| Evaluation set | Lower bound with unrestricted transport | Two-step lower bound | General Ball | Temperature scaling |
|---|---:|---:|---:|---:|
| All N | 1.175923 | 1.281900 | 1.376236 | 1.045104 |
| All O | 1.174578 | 1.280860 | 1.372522 | 1.056729 |
| New O groups | 0.710940 | 0.850326 | 1.078138 | 1.089921 |

With fixed samples and references, full margin protection precludes matching temperature scaling on all of N and on all of O. The proof does not apply to new O groups alone or rule out beating general Ball on average. To tie general Ball on N requires recovering 57.94% of the distance from v26 to the two-step oracle floor.

Keeping the winner but allowing margin reductions of at most $\epsilon$ gives an error floor of $\log(1+\exp((m_y-\epsilon)_+))$. With ties forbidden this is an infimum. Summing gives a necessary minimum $\epsilon$ of 0.441425 to match temperature scaling on N. A learned method may still fail. A separate optimization minimizing the number of relaxed outputs required at least 774 of the 110,592 repeated predictions. The two bounds come from different optimizations.

## 3. Implemented changes

### 3.1 Separate estimation from protection

First estimate $c$ using the original teacher t, multiclass CatBoost on input features, residual CatBoost starting at teacher log probabilities, an ordinal model with three thresholds, ridge residuals on v26 features and a uniform distribution. Sort and difference three ordinal cumulative probabilities. Trees use depth 4 and learning rate 0.075, with 130 iterations for ordinary and ordinal models and 65 for teacher residuals.

$$
c=\sum_s w_s c^{(s)},\qquad
\hat w=\arg\min_{w\in\Delta}\frac1{300}\sum_{n\in V}-\log c_{n,y_n}
+0.025\lVert w-w_0\rVert_2^2.
$$

The initial weights are $w_0=(0.5,0.1,0.1,0.1,0.2,0)$. Train on 300 rows and predict on the next 300 for validation. Refit trees on 600 rows. The teacher retains cross-fitting and its 600-row refit. Ridge uses the initial 300. The predictor receives no evaluation labels. Additional tree training and inference make compute different from temperature scaling and the earlier Ball.

### 3.2 Three uses of the same estimate

| Code identifier | Rule | Properties retained |
|---|---|---|
| `mix` | Use $c$ directly | Unit probability mass. The top class may change. |
| `mix_top` | KL projection of $c$ subject to the original winner | Preserves the winner. Log margins may shrink. |
| `mix_flow` | Project under strict KL constraints, blend with the validation-selected weight and transfer in two steps | Historical margins, limits on their increases and per-step spending limits |
| `mix_strict` | Compute the same endpoint directly | Same protection without individual transfer records |
| `path` | Estimate residuals from features pairing donors with recipients in order | Same strict endpoint constraints. The original v26 minimax guarantee is a separate issue. |

For winner preservation set $b_i=\min(m_i,\delta)$ and $r_i=\exp(-b_i)$ and impose $x_i\le r_i x_j$. The default is $\delta=10^{-6}$. Minimizing $D_{\rm KL}(c\Vert x)$ gives

$$
x_j=h,\quad x_i=\min(c_i,r_i h),\quad
h+\sum_{i\ne j}\min(c_i,r_i h)=1.
$$

For active set $B$, $h=(c_j+\sum_{i\in B}c_i)/(1+\sum_{i\in B}r_i)$. Active indices are a prefix in decreasing order of $c_i/r_i$. The original `head.py` used this order while the experiment iterated to find the active set. The minimum prior margin in O was $6.8465\times10^{-6}$, above the default. A common ratio bound sufficed for every competitor, and using only the winner index reproduced all results. For new inputs with smaller margins the original rule needs the original probabilities too.

Strict projection enforces unit mass with $x_j=\lambda p_j$ and $x_i=\mathrm{clip}(c_i,\lambda p_i/4,\lambda p_i)$. Validation selects a blend from 0, 0.125, 0.25, 0.5, 0.75 and 1. Local correction and general Ball with the same estimates also reselect blends. Both transfers retain the v26 limit of half the donor mass per step and prevent resending received mass.

### 3.3 Separating estimation error from constraint cost

On a convex feasible region $K$, let the projection of positive distribution $c$ be $x_c$ and let the true conditional distribution be $\eta$. Write $R_\eta(x)=-\sum_i\eta_i\log x_i$. For any positive feasible comparator $q$, first-order optimality gives $\sum_i c_i q_i/x_{c,i}\le1$. Log concavity implies

$$
R_\eta(x_c)-R_\eta(q)
=D_{\rm KL}(\eta\Vert c)+
\sum_{\eta_i>0}\eta_i\log\frac{c_i q_i}{\eta_i x_{c,i}}
\le D_{\rm KL}(\eta\Vert c).
$$

This also bounds excess risk relative to the best feasible prediction. For $q=p$, convexity bounds the increase in loss from $x_\beta=(1-\beta)p+\beta x_c$ by $\beta D_{\rm KL}(\eta\Vert c)$. The theorem cannot remove strict margin costs or guarantee improvement on each observation because $\eta$ is unknown. It motivates reducing KL estimation error. The argument does not automatically extend to the v26 minimax solution.

Four constraints were tested on 100,000 independent sets of random distributions. The two projection implementations differed by less than $2.23\times10^{-16}$ and numerical violations stayed within $10^{-9}$. This check supplements the proof.

## 4. Validation and replication scope

H through M comprise 24 historical tasks with 3,072 evaluation rows, three input seeds and three downstream seeds per task. N contains 12,288 separate rows from the four M sources. H through N were used earlier. For H through L, 125 task and overall means for v26, v25, Ball, direct projection and local correction differed by less than $2.29\times10^{-14}$. The 10 primary controls on M and N matched stored row-level NLL.

On H the first 300 training rows of `life_2103` lacked the fourth class. Only for the historical H through L review, the teacher replaced three tree channels in that block, including the Tree column. O, M and N required no substitution.

O uses the same public sources without overlap in source rows, features or encodings with earlier training and evaluation. All M groups were excluded. Each task contributed 2,640 rows. Rows sharing groups with N are flagged separately.

| Task and source | Rows in new groups | New groups | Unused rows sharing groups with N |
|---|---:|---:|---:|
| Age, [credit_cards](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/credit_cards.html) | 2,640 | 2,640 source rows | 0 |
| Maximum temperature, [clemson_temps](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/clemson_temps.html) | 570 | 19 months | 2,070 |
| Call volume, [bank_calls](https://vincentarelbundock.github.io/Rdatasets/doc/fpp3/bank_calls.html) | 0 | 0 days | 2,640 |
| Case counts, [us_contagious_diseases](https://vincentarelbundock.github.io/Rdatasets/doc/dslabs/us_contagious_diseases.html) | 450 | 182 state-years | 2,190 |
| Total | 3,660 | 2,841 | 6,900 |

Age cannot distinguish repeated people. Case counts include only positive observations. Random time-group splits do not test forecasting. Generalization to new sources or large language models remains untested.

Three tasks with new groups form the primary O analysis. All four tasks are supplementary. Average 9 losses per row and weight task means equally. Among 3,660 rows, age with 2,640 and case counts with 450 each get one third. This differs from pooling rows. We jointly resampled candidate results by group within tasks 10,000 times for 99% percentile intervals. These condition on training data, seeds and tasks without simultaneous coverage across exploratory comparisons.

The first 600 archived M rows matched reconstructed outputs within $1.65\times10^{-13}$. For one incidence input, total C++ displacement exceeded the $10^{-9}$ tolerance by roughly $1.74\times10^{-11}$. Subtracting the common mean of four logits resolved it while preserving all pairwise differences. The row shares a group with N. No evaluation row was dropped. We froze decision rules and model and input hashes after reconstruction and before scoring O, without external preregistration. Complete rescoring of O matched every stored per-row metric in 12 files.

## 5. Decisions on three questions

### Question 1. Do probability estimates improve?

| Three tasks with new groups | NLL | Accuracy | Brier |
|---|---:|---:|---:|
| v26 A | 1.141174 | 46.85% | 0.62744 |
| Earlier general Ball | 1.078138 | 46.85% | 0.60196 |
| Temperature scaling (TS) | 1.089921 | 46.85% | 0.60896 |
| Validation-selected standard calibrator | 1.085231 | 47.44% | 0.61070 |
| Earlier free residual `free` | 1.043967 | 48.49% | 0.58961 |
| Earlier residual with fixed winner `free_top` | 1.048779 | 46.85% | 0.59217 |
| New fixed winner `mix_top` | 1.036079 | 46.85% | 0.58466 |
| New free prediction `mix` | 1.028640 | 50.25% | 0.57963 |

Brier is the mean sum of squared differences between class probabilities and one-hot labels. Accuracy and Brier are secondary. Differences subtract control from candidate.

| Primary comparison | NLL difference | Paired 99% interval |
|---|---:|---:|
| Fixed winner vs. TS | −0.053842 | [−0.081614, −0.031331] |
| Fixed winner vs. earlier teacher with fixed winner | −0.020510 | [−0.034131, −0.010657] |
| Fixed winner vs. earlier residual with fixed winner | −0.012700 | [−0.025112, −0.003755] |
| Free prediction vs. earlier teacher | −0.027691 | [−0.041513, −0.017080] |
| Free prediction vs. multiclass tree | −0.047110 | [−0.063823, −0.030829] |
| Free prediction vs. earlier free residual | −0.015327 | [−0.028673, −0.005467] |

Both candidates passed all three designated comparisons. The winner-preserving candidate beat its earlier residual counterpart for all three input seeds. Coarser year and state grouping gave a 99% interval of [−0.025667, −0.003869]. Leaving out one task at a time gave a minimum improvement of 0.008222. The coarse interval for temperature alone includes zero.

| Task with new groups | v26 | Earlier residual with fixed winner | New fixed winner | New free prediction |
|---|---:|---:|---:|---:|
| Age | 1.384515 | 1.382592 | 1.379118 | 1.380512 |
| Maximum temperature | 1.259463 | 0.996665 | 0.975011 | 0.953628 |
| Case counts | 0.779544 | 0.767078 | 0.754107 | 0.751780 |

Scope matters. The new winner-preserving method reduced at least one competitor margin in 31,783 of 32,940 primary predictions and 93,184 of 95,040 predictions on all O. Retaining the winner does not guarantee the previous perturbation tolerance.

### Question 2. Does redistribution help when all margins are protected?

| Compared with `mix_flow` on new groups | Comparator NLL | Candidate difference | Paired 99% interval |
|---|---:|---:|---:|
| v26 A | 1.141174 | +0.0000004 | [−0.001791, +0.001785] |
| Direct KL projection `simple` | 1.140853 | +0.000322 | [−0.001291, +0.001986] |
| Local adjustment of the same new estimate `mix_local` | 1.141874 | −0.000700 | [−0.001543, +0.000223] |
| General Ball with looser constraints | 1.078138 | +0.063036 | [+0.038484, +0.092230] |

The strict candidate reached 1.141174 on new groups. It failed the requirement to beat every primary comparator including margin-matched Ball and prior local adjustment. General Ball limits centered log displacement to Euclidean radius $\log4$ and keeps the winner while allowing individual margins to fall. With the same new estimate it reached 1.075071. The winner-preserving candidate can exceed the Ball radius, so their constraints differ.

Maximum probability difference between strict two-step transport and direct projection was below $3.34\times10^{-16}$ on O. Maximum per-step outflow fraction was 0.499680 and maximum log-ratio change 0.693147, within 0.5 and $\log2$. Labels did not determine movement.

### Question 3. Does the path add unique information?

With $a$ donors and $b$ recipients, fixed row and column totals leave at most $(a-1)(b-1)$ degrees of freedom. Four disjoint classes imply $a+b\le4$. Only a two-by-two split has one degree of freedom. The others have zero, including no movement.

For two donors and two recipients with first normalized proportions $u,v$, switching from independence to aligned ordering adds a single matrix.

$$
(\min(u,v)-uv)\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
$$

Multiply by total movement for actual mass. The difference of two donor feature vectors suffices to recover each linear message. The path variant uses pre-blend v26 movement as a virtual feature to select the endpoint, without spending the transport budget twice. This one-dimensional description does not cover 32 nodes, relays or nonlinear temporal states.

Holding weights fixed and switching to independent coupling on O changed probabilities by more than $10^{-10}$ in 3,725 of 95,040 predictions. On new groups, path loss was 1.141854 vs. 1.141743 for reoptimized independent coupling. The +0.000111 difference had 99% interval [−0.000152, +0.000439]. Maximum scalar reconstruction error was below $3.34\times10^{-16}$. Sensitivity to the path does not establish a performance gain requiring explicit transport.

## 6. Historical tasks and new groups

| Evaluation set | v26 | New strict candidate | General Ball | Temperature scaling | New fixed winner | New free prediction |
|---|---:|---:|---:|---:|---:|---:|
| H | 1.455237 | 1.453576 | 1.378964 | 1.226410 | 1.158205 | 1.151834 |
| I | 1.220012 | 1.216665 | 1.198742 | 1.225501 | 1.190280 | 1.184393 |
| J | 1.253230 | 1.249889 | 1.242782 | 1.256916 | 1.225888 | 1.221649 |
| K | 0.798293 | 0.797123 | 0.770906 | 0.786751 | 0.754974 | 0.748541 |
| L | 1.188676 | 1.186813 | 1.131212 | 1.130887 | 1.100870 | 1.100780 |
| M | 1.511469 | 1.511416 | 1.382399 | 1.041166 | 0.927016 | 0.901877 |
| N | 1.506213 | 1.505866 | 1.376236 | 1.045104 | 0.935883 | 0.906894 |
| New O groups, primary analysis | 1.141174 | 1.141174 | 1.078138 | 1.089921 | 1.036079 | 1.028640 |
| O groups shared with N | 1.523761 | 1.523175 | 1.352290 | 0.931998 | 0.784012 | 0.747875 |
| All O, secondary analysis | 1.505122 | 1.504837 | 1.372522 | 1.056729 | 0.942169 | 0.914881 |

Avoid comparing rows with different tasks directly. M, N and O share four sources, so the 24-task aggregate ends at M. Across H through M, winner preservation won 24 tasks against v26, 23 against TS and 20 against the prior winner-preserving residual. It lost the last comparison on vietnam, calendar, exam and temperature. Strict results were 19 wins, 1 tie and 4 losses vs. v26, 18 wins, 1 tie and 5 losses vs. direct KL, and 2 wins and 22 losses vs. general Ball.

Strict minus v26 averaged −0.001906 historically. Resampling 24 tasks gave an exploratory 99% interval [−0.003099, −0.000902]. It did not replicate on new O groups. Development used earlier results, so they cannot justify adoption on their own.

## 7. Counterexamples and possible improvements

### Can learned weights beat a simple mean?

After the primary O analysis we averaged the same five predictors equally, omitted the sixth uniform term and applied the same winner projection. Both approaches require the same inputs and base predictors at inference. Simple averaging avoids fitting validation weights. This was a post-hoc diagnostic.

| Subset | Validation weights | Simple mean | Weighted model minus simple mean |
|---|---:|---:|---:|
| New O groups | 1.036079 | 1.039577 | −0.003498, 99% interval [−0.008499, +0.001558] |
| All O | 0.942169 | 0.933145 | +0.009024, 99% interval [+0.004222, +0.014148] |
| Call volume in O | 0.786689 | 0.741324 | +0.045365 |
| All N | 0.935883 | 0.926523 | +0.009360 |
| All M | 0.927016 | 0.920501 | +0.006515 |

Simple averaging is a strong control. Learned weights won age, temperature and case counts across O, but their loss on call volume exceeded those three gains combined. Call-volume ridge weights varied across seeds at 0.227, 0 and 0.878. Unstable weights from 300 validation rows and a change in training size are plausible explanations. Causality remains open.

A next step is to shrink weights toward equal mixing. An exploratory half-and-half blend of learned and mean distributions before projection gave H through M averages of 1.059539 for learned weights, 1.057399 for the simple mean and 1.055230 for the blend. The blend beat learned weights on 20 tasks. On N it scored 0.926794 vs. 0.926523 for the simple mean. This historical analysis followed inspection of O and left its primary candidate unchanged. Both alternatives warrant fixed controls on independent data.

### How much margin protection is necessary?

Preserve small margins and apply a common floor $\delta$ to larger ones. Each corrected log ratio must be at least $\min(m_i,\delta)$. This $\delta$ is a floor, distinct from the allowed decrease.

| Preservation rule | NLL on new O groups | NLL on all O |
|---|---:|---:|
| Preserve all margins and two-step limits | 1.141174 | 1.504837 |
| Guarantee the lesser of the original margin and 1 | 1.062719 | 0.994597 |
| Guarantee the lesser of the original margin and 0.5 | 1.048946 | 0.965384 |
| Guarantee the lesser of the original margin and 0.25 | 1.041585 | 0.952566 |
| Guarantee the lesser of the original margin and 0.125 | 1.038509 | 0.947011 |
| Keep the winner only, default floor $10^{-6}$ | 1.036079 | 0.942169 |
| Free prediction | 1.028640 | 0.914881 |

Given original minimum log margin $m_{\min}$, coordinatewise logit perturbations of magnitude at most $\rho$ can shrink a pairwise difference by at most $2\rho$. Thus $2\rho<\min(m_{\min},\delta)$ preserves the top class. With $\delta=0.125$, inputs whose original minimum is at least 0.125 tolerate changes below 0.0625 per coordinate. This does not imply feature robustness or retention of a larger original radius.

Compared with default winner preservation, a 0.125 floor cost +0.002430 NLL on new groups. Against the prior winner-preserving residual, the difference was −0.010270 [−0.022654, −0.001255]. Multiple floors were explored, so future work should specify a required perturbation radius in advance. Limiting every margin decrease to 1 gave overall O NLL 1.377491. A limit of 4 gave 1.172237. Large-margin errors make reduction limits particularly restrictive.

## 8. Compute cost

The new C++17 test timed four probabilities given identical $p$ and teacher $t$. We selected the first downstream seed across three input seeds and four tasks in O and used the same shuffled order of 31,680 examples. Each method made five passes in each of 24 rounds. The historical `micro` directory holds details.

| Component | Median thread CPU time (ns/case) | Median elapsed time in shared environment (ns/case) |
|---|---:|---:|
| Probability copy | 2.33 | 2.33 |
| Winner-preserving KL projection | 28.56 | 53.46 |
| Direct projection preserving every margin | 37.95 | 63.41 |
| Same direct projection with two-step mass transfer | 54.57 | 104.78 |

The median paired CPU time ratio of the last two paths was 1.47× across rounds. Maximum log-probability difference was below $3.56\times10^{-15}$. An endpoint-only formula cannot replace an explicit transfer trace or intermediate states when required.

On the original shared C++ baseline v26 achieved overall single-row speedups of 11.39× on H, I and J and 6.14× on L. Giving v19 the same front-end acceleration yielded 3.39× and 2.58×. The new test excludes teacher inference, five predictors, full winner computation, feature extraction, I/O and GPU processing. Multiplying prior ratios by 1.47 is invalid. Neither 100× end-to-end speedup nor a 50% NLL reduction was demonstrated.

A future timing test can read the first finalized winner index and skip subsequent margin corrections when only probabilities are required. O supports this numerically. Preserve the original path for requests requiring full margins and traces. Measure actual latency including winner identification and tree prediction.

## 9. Research value and priorities

1. Compare simple averaging of five predictors, the half blend and validation weights on identical inputs. For call volume, train on earlier dates and evaluate later ones. Keep dates disjoint and compare validation with equal date weights.
2. Distinguish the original decision output from the probability report when margins matter. If one distribution has to serve both, use strict evaluation only. Prespecify the minimum protected radius and compare with the simplest direct projection under it.
3. Study transport beyond four-class endpoints, for instance when intermediate holdings constrain information or computation at the next step. Match inputs, memory and throughput across transported state, aggregate state and optimized direct updates. Record connection sensitivity, subsequent loss, reconstruction error and cost. More nodes alone need not confer an advantage.
4. Test language models separately. Early large decoder work mainly checked execution paths. Small language prediction tasks showed no general signed-attention advantage. The tabular results cannot be converted into token NLL, long-context reasoning or GPU efficiency.

The strongest contributions are the exact margin-cost lower bound, experiments separating winner protection from estimation, and reduction of the four-class path effect to a direct formula. Universal superiority or priority for a Transformer architecture remains unestablished.

## References and replication

Numerical findings come from RDT records and experiments. External work identifies the comparison methods and their scope.

- [Guo et al., On Calibration of Modern Neural Networks, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html). Temperature scaling.
- [Rahimi et al., Intra Order-preserving Functions for Calibration of Multi-Class Neural Networks, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/9bc99c590be3511b8d53741684ef574c-Abstract.html). Rank-preserving calibration. Our winner constraint permits competitors to change order.
- [Prokhorenkova et al., CatBoost, NeurIPS 2018](https://arxiv.org/abs/1706.09516). Tree predictors.
- [Yao et al., Using Stacking to Average Bayesian Predictive Distributions, 2018](https://arxiv.org/abs/1704.02030). Combining predictive distributions. Our implementation uses validation rows and a ridge penalty.

The historical `RDT_v27_Results.csv` recorded task and cohort metrics. `rdt27/summary` held primary 99% intervals, coarser grouping, 24 prior tasks, post-hoc averages, weights, exceptions and numerical errors. The study protocol and `freeze.sha256` preceded O scoring. Source references appeared in `previous` and `rdt27/history/evidence.csv`. Public results include [O scores](../results/b_O.csv) and [paired comparisons](../results/b_pairs.csv).

## Appendix. Key comparisons by earlier version

| History | Verified result | Remaining issue and changes to the comparison |
|---|---|---|
| v11 | The number of theoretically recoverable errors on HPC rose from 325 to 427. | 100 recoveries and 91 newly broken decisions gave a net gain of 9. Noisy Digits lost 2. |
| v12 | On 4,331 HPC cases, the reference got 3,227 right, earlier All32 3,236, new All 3,361 and Net 3,388. | Ball using the same predictor got 3,390 right and the predictor alone got 3,414. A stronger predictor explained much of the gain. |
| v13 | The post-hoc variant kept 7,091 correct decisions out of 10,664 while reducing NLL from 1.11793 to 1.10569. | The first continuous variant in a separate test scored 0.02361 above direction-optimized Ball with matching norm on 1,323 common replacements. |
| v14 | Three passes over 12,288 unique follow-up inputs produced 64 more correct predictions than v13. At 2,115 replacements the count matched Ball. | NLL was +0.000122 vs. direct correction matched on length, target and margin floor. |
| v15 | Transport realized 2,132 and 968 Ball targets in two evaluations. NLL differences at equal minimum margins fell to numerical noise. | Changing direction had a separate cost. Preserving the larger v14 margins left gaps of +0.002214 and +0.001090 vs. general Ball. |
| v16 | Direction change fell 12.74% across 1,125 new replacements. Maximum NLL error vs. margin-matched Ball was below 4.60×10⁻¹⁰. | Common replacements scored +0.003073 vs. general Ball. Charging 1% of cost yielded 657 preserved, at least 339 infeasible and 129 unresolved cases. |
| v17 | Overall NLL fell from 0.962372 for the reference to 0.955518. Direction change fell 6.82%. | Common replacements scored 0.989991 vs. 0.987996 for general Ball. Matching margins nearly eliminated the difference. |
| v17 follow-up | With partial margin relaxation and rotation coefficient 0.10, the differences were −0.000196 on A and −0.000895 on B. Only B had a 95% interval below zero. | Roughly 70% to 72% of cases retained their margins. General Ball won both tests with direction correction available to both methods. |
| v18 | Reproduced 2,799 cases and reduced direction change in 1,755 of them. | On 814 new C cases, −0.001894 vs. initial Ball became +0.001356 vs. Ball given the same auxiliary distribution and direction correction. |
| v19 | Positive transport edges fell 70.17% and direction change fell 4.73%. Introduced per-competitor margin checks. | Across 1,568 common replacements, −0.000515 for the winner and +0.002941 for competitors gave +0.002426 vs. general Ball. |
| v20 | Passed 32 post-transfer nodes to the next layer. Holding total mass and cost fixed changed the final movement in 1,467 of 2,747 common replacements. | Differences were +0.00000732 vs. direct correction at equal margins and +0.004760 vs. general Ball. |
| v21 | The fast variant cut direction change by 11.58%. Across 1,299 common replacements in H the difference vs. v20 was about −0.000023. | The 99% interval included zero. With margins and radius fixed, even an oracle could improve by at most 1.407%. |
| v22 | Additional mass and joint training exceeded the earlier radius. On I, NLL fell from 1.255614 for v21 to 1.224736. | The same model without transport scored 1.223934. The gap vs. general Ball was +0.009598. |
| v23 | Keeping only the winner on J gave −0.001686 vs. general Ball. | Adding +0.008714 for margin restoration and −0.000362 for refitting gave +0.006666. The 99% interval for −0.000442 vs. refitted no-transport included zero. |
| v24 | On K the gap vs. disabling transport in the same model was −0.000235 with 99% interval [−0.000383, −0.000098]. | Gains concentrated in births. Reoptimizing without transport gave a 99% interval of [−0.000313, +0.000032]. General Ball won all four tasks. |
| v25 | On L, matching winner probabilities gave a competitor effect of −0.001056. Its sign held after excluding temperature. | Winner cost offset 78.4%. The difference of −0.000195 vs. reoptimized no-transport was uncertain. The gap vs. general Ball was +0.051522. |
| v26 M | No historical margin violations in 663,552 repeated outputs across 24 tasks. Competitor contribution on M was −0.010054. | Winner cost of +0.009832 left −0.000222 vs. v25, +0.129071 vs. general Ball and +0.000180 vs. direct projection. |
| v26 N | The competitor contribution of −0.009424 replicated in unused groups from the same sources as M. | Winner cost of +0.009456 left +0.000032 vs. v25. Standard calibration, matched protection and the transport path all failed their adoption criteria. |
