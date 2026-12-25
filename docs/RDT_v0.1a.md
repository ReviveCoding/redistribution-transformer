# RDT v0.1a (v26) | Probability redistribution with protected margins

This report retains the original experiment identifiers and paths. See the [current guide](../README.md) for the public scope and [archive instructions](Archive.md) for replication.

## Study scope

December 24, 2026 · Four-class probability redistribution and single CPU requests · Decision rules recorded in `protocol.md`

## 1. Findings and adoption decision

v26 jointly optimizes the probabilities of three competitors and moves only the minimum required mass in two transfers. On the new M evaluation it preserved all existing winner margins. The conditional competitor distribution improved, but total NLL did not establish superiority to general Ball or the reoptimized model without redistribution. The single-row implementation eliminated the loss from skipping an earlier optimization within numerical tolerance. Full latency fell short of the 100× goal.

| Claim tested | Observation | Verdict |
|---|---|---|
| Preserve every winner-to-competitor log margin from v22 through v25 | 24 tasks, 663,552 repeated outputs and zero violations at tolerance $10^{-8}$ | Passed |
| Replacing only the competitor distribution on new data | NLL fell by 0.010054 relative to the control matched to the v26 winner probability | Conditional effect confirmed |
| Overall NLL improvement over v25 | 1.511692 to 1.511469. The 99% interval includes zero. | Inconclusive |
| General Ball with the same information and search budget | Ball reached 1.382399. v26 was 0.129071 higher. | Target missed |
| Reoptimized margin-preserving controls | 0.000192 below base and 0.000163 below local. 0.000180 above direct projection. | All inconclusive |
| Same deployment formula for v26 before and after acceleration | Maximum absolute row difference below $3.42\times10^{-10}$ over 147,456 cases | Numerical equivalence passed |
| Full single-row speed with the same C++ input processing as v19 | Mean 11.39× on H, I, J and 6.14× on L. With prior acceleration also available to v19, 3.39× and 2.58×. | Below 100× |

Even an oracle pays for preserving margins. On call volume, removing transport count and radius limits and providing the true label still leaves a mean NLL floor of 2.816285. General Ball reached 2.495377. All 9 seed combinations satisfy this inequality. The lower bound across M is 1.183528. The impossibility result applies to call volume and leaves the four-task mean open.

The original decision retained the implementations through v25. v26 is useful when all margins and minimum movement matter. Neither total NLL nor a 100× speedup justified replacing the default model. The experiment concerns small four-class calibration tasks. It makes no claims about language model token NLL, training time or GPU throughput.

## 2. Why the gains from v25 were offset

### Exact decomposition

Let $p$ denote the previous probabilities, $P$ the updated probabilities, $j$ the fixed winner and $y$ the observed label. Set $h=p_j,\ H=P_j,\ I=1[y=j]$. Conditional competitor distributions are $r_i=p_i/(1-h)$ and $R_i=P_i/(1-H)$. Compute the remaining mass by adding competitor probabilities to avoid the subtraction $1-h$. Define $t=\operatorname{logit}H-\operatorname{logit}h,\ \ell_i=\log(R_i/r_i)$. Then

$$
\Delta L=\log\frac{p_y}{P_y}
=\underbrace{(h-I)t+D_{\rm KL}(\operatorname{Ber}(h)\Vert\operatorname{Ber}(H))}_{\text{binary winner loss}}
+\underbrace{(1-I)\{r^\top\ell-\ell_y+D_{\rm KL}(r\Vert R)\}}_{\text{conditional competitor contribution}}.
$$

Define the second term as zero when the winner is correct. The first splits $\log(1-h+he^t)-It$ into a linear term and a remainder. The second follows from $D_{\rm KL}(r\Vert R)=-r^\top\ell$. The conditional contribution divides loss on incorrect rows by the total number of rows.

Each winner margin increases by $t-\ell_i$. Preserving every margin requires

$$
 t\ge t_{\min}=\max_{i\ne j}\ell_i\ge0.
$$

The second inequality follows from $\sum_i r_i e^{\ell_i}=1$. If $R\ne r$, then $t_{\min}>0$. Changing the competitor distribution must raise the winner probability even if it is overconfident. Holding $R$ fixed while resetting $t=0$ isolates a contribution but falls outside the feasible set in this case.

### Verification using historical outputs from L

| v25 minus v24 | First-order term | Curvature term | Total |
|---|---:|---:|---:|
| Binary winner loss | +0.000776953 | +0.000050852 | +0.000827805 |
| Conditional competitor loss contribution | −0.001109096 | +0.000052967 | −0.001056129 |
| Overall | −0.000332143 | +0.000103819 | −0.000228324 |

The first-order term explains 93.9% of winner cost. In $\mathbb E[(h-I)t]=\mathbb E[h-I]\mathbb E[t]+\operatorname{Cov}(h-I,t)$, the product of means was +0.000364813 and covariance was +0.000412140. Mean winner probability exceeded observed accuracy by +0.06454 overall and +0.12014 among the 12,901 changed outputs. Larger movements coincided with greater overconfidence. This decomposition does not identify a causal training effect.

Keeping the selected $R$ and using only $t_{\min}$ still costs +0.000829117 for the winner. The total difference becomes −0.000227012, worse by 0.000001313. This boundary minimizes feasible winner probability. The NLL optimum depends on the true distribution. Trimming excess increases alone offered little gain.

On L, v25 reached 1.188916 NLL, 0.000195 below reoptimized base with a 99% interval of [−0.000553, +0.000225]. The +0.051522 gap to general Ball split into +0.023192 for the winner and +0.028330 for competitors. Conditional gains were measured against v24 or a control with matched winner probability. They do not imply better competitor allocation than Ball.

Historical evidence appears in `results/L_v25.csv`, `results/L_v25_detail.csv`, `rdt_v25/results/L_tasks.csv` and `L_paired.csv`.

## 3. Design of v26

### 3.1 Joint targets for three competitors with identical information

From here, $p$ is the reference through v25, $q$ the baseline correction, $t_0$ the teacher distribution, $z$ the previous logits and $X$ the common C++ input. v26 exposes $X$ downstream to every comparator. The design includes $X, |X|, (|X|-1)_+$ and $q,t_0,\operatorname{softmax}(z)$, centered logs, $q-t_0$ and an intercept, giving $29+3d$ dimensions. The historical `basis` in `design26.py` specifies rounding and scaling.

$$
a=\operatorname{softmax}(\log t_0+\phi\Theta),\qquad
b=(1-\rho)a+\rho t_0.
$$

Fit a multinomial logistic residual on 300 rows. Each softmax covariance has largest eigenvalue at most $1/2$ because the diagonal plus the absolute off-diagonal row sum is $2p_i(1-p_i)\le1/2$. Use $\tfrac12\Phi^\top\Phi+300\gamma I$ as a common upper bound for 12 updates. The implementation is a fixed 12-step approximation.

Parameterize three competitor variables relative to winner $j$ as follows.

$$
s_j=0,\qquad 0\le s_i\le\log4,\qquad
x_i(s)=\frac{p_i e^{-s_i}}{Z(s)},\quad Z(s)=\sum_k p_k e^{-s_k}
$$

Each winner margin increases by exactly $s_i$. The original limit permits each ratio to change by at most a factor of two per step. The range of $\log(x/p)$ has width at most $\log4$. Since the variance of the four components is at most one quarter of the squared width, the centered log displacement has Euclidean norm at most $\log4=2\log2$. The final blend $P=(1-\beta)p+\beta x$ preserves the ratio ordering and maximum factor. This radius constrains the new probability layer, separate from the earlier 32-node atomic transport problem.

### 3.2 Optimizing worst-case expected NLL across two estimates

Under estimated conditional label distribution $c$, the expected NLL reduction is

$$
G_c(s)=c^\top\log(x/p)=-c^\top s-\log Z(s).
$$

v25 chose donors at each step. v26 jointly maximizes the worst gain over the two estimates using three variables.

$$
\max_s\min_{c\in {\rm conv}\{a,b\}}G_c(s)
=\min_{\tau\in[0,1]}F(\tau),\quad
F(\tau)=\max_s G_{(1-\tau)a+\tau b}(s).
$$

On compact convex domains, concavity in $s$ and linearity in $c$ justify minimax interchange. For fixed $c$, the derivative is $x_i-c_i$. It is nonpositive at a lower-bound optimum and nonnegative at an upper-bound optimum. Hence

$$
 x_j=\lambda p_j,\qquad
 x_i=\operatorname{clip}(c_i,\lambda p_i/4,\lambda p_i),\quad
 \sum_i x_i=1,\quad 1\le\lambda\le4.
$$

The winner term makes the left sum strictly increasing and piecewise linear. It is at most 1 at 1 and at least 1 at 4, so the root is unique. Update the active set first. If normalization leaves a residual, sort the finite breakpoints to locate the exact interval. The outer function $F$ is convex as a supremum of linear functions, with subgradient $g_\tau=(b-a)^\top\log(x_\tau/p)$.

Taking only the final point after 16 bisections sometimes produced negative expected gain under one estimate for tiny probabilities. A common log floor contributed. The final implementation logs the ratio directly. For an interior optimum it takes 22 bisections with bracket $[l,u]$ satisfying $g_l\le0\le g_u$ and uses

$$
 k=\frac{-g_l}{g_u-g_l},\qquad \tau=(1-k)l+ku,\qquad
 \bar x_i\propto p_i(x_{l,i}/p_i)^{1-k}(x_{u,i}/p_i)^k
$$

Either endpoint works if both slopes vanish. Linear interpolation in log coordinates preserves margins. Normalization does not affect the slope because the entries of $b-a$ sum to zero. Both expected gains become equal. Combining convexity of $F$ with concavity of $G$ gives

$$
0\le F(\tau)-\min_{c=a,b}G_c(\bar x)
\le (u-l)\frac{(-g_l)g_u}{g_u-g_l}
\le\frac{\log4}{2^{23}}\simeq1.653\times10^{-7}.
$$

The final bound follows because each $g$ has magnitude at most $\log4$. Use the corresponding endpoint when optimal. If the worst gain is at most $10^{-12}$, return the original $p$. This adds $10^{-12}$ to the theoretical bound. The derivation assumes real arithmetic. Separate tests cover floating-point error.

The v25 two-step move for the same $p,a,b$ belongs to this feasible set. The optimum of the surrogate before blending therefore weakly dominates that move. By log concavity each expected gain after blending is at least $\beta$ times its pre-blend value. For a true conditional distribution $c_0$ outside the segment and the nearest point $c$ on it, the guarantee reduces to

$$
G_{c_0}\ge\min(G_a,G_b)-\log4\,{\rm TV}(c_0,c)
$$

This bounds the difference in expectations of a bounded-range function. Small estimation errors can erase a small surrogate gain. The data do not establish that the two estimates bracket the truth.

### 3.3 Reaching every feasible target with minimum movement

Let $x$ be the target and $\lambda=x_j/p_j,\ r_i=x_i/p_i$ the multipliers. Choose $m$ as the first endpoint and move to $x$ in the second step.

$$
 m=p+\frac{2}{2+\lambda}(x-p).
$$

Since $r_i\in[\lambda/4,\lambda]$, the two winner-to-competitor ratios grow by the following factors.

$$
 \frac{3\lambda}{\lambda+2r_i},\qquad
 \frac{\lambda+2r_i}{3r_i}
$$

Both lie in [1, 2]. The winner probability never falls, so each competitor retains at least half its starting mass per step. For step $w\to v$, define outgoing $d_i=(w_i-v_i)_+$ and incoming $e_i=(v_i-w_i)_+$. It suffices to use

$$
 F_{ik}=\frac{d_i e_k}{\sum_l d_l}
$$

Use a zero matrix when the denominator vanishes. The intermediate point lies on the segment, so donors and recipients never switch roles. No received mass is sent again. Total outgoing mass equals $\tfrac12\|x-p\|_1$, the minimum capable of producing the change. Different edge lengths can give a separate cost objective for which this need not be optimal.

Denote first and second node states by $U,V$ and initialize with $U=t_0,\ V=t_0^2+((t_0-q)^2+(t_0-\operatorname{softmax}z)^2)/4$. Apply $v_i U'_i=(w_i-d_i)U_i+\sum_k F_{ki}U_k$ separately to both states, tracking remaining original mass $K$. Summing proves conservation of weighted moments. The final probabilities blend the executed and untouched branches with weight $\beta$. The primary implementation logs states on the moving branch.

Design A fixes the target $x$ first, so computing $x$ directly yields identical NLL. On M, an independently reoptimized twin with no transport matrix differed by less than $3.56\times10^{-15}$ in maximum per-row NLL. Target selection cannot be attributed to transport itself.

### 3.4 Using transported states in the actual decision

Design C uses imported mass $I_i=(m_i-K_i)_+$ at first-step recipients. It computes $D=\sum I_i(U_i-t_{0,i})^2,\ S=\sum I_i(V_i-U_i^2)_+$ and scales the second transfer by $(1-D/\max(10^{-30},D+S))^4$. First-step states directly change the next movement. A multiplier in [0,1] preserves monotonicity, margins and minimum movement on the segment. The endpoint changes, so the original minimax optimum no longer applies. Design B fixes the Ball estimator and blend first, then returns its output to the protected region. Both are supplementary.

## 4. Evaluation

### Data and decisions made in advance

The 20 earlier tasks in H, I, J, K and L supported development and regression checks. M used four new sources. Quantiles from 512 training-only rows defined four target bins. For each base seed 2601, 2602 and 2603 we assigned 512 memory rows, 384 calibration rows, 300 downstream fits and 300 selection rows. Downstream initializations were 201, 202 and 203. All nine combinations used the same 3,072 evaluation rows per task. There were 12,288 source rows, 4,130 groups and 110,592 repeated outputs.

| Task | Public data | Target and features | Evaluation groups |
|---|---|---|---:|
| age | [causaldata credit_cards](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/credit_cards.html) | Age band from bill amount and two delinquency indicators | 3,072 source rows |
| climate | [stevedata clemson_temps](https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/clemson_temps.html) | Daily maximum temperature band from daily minimum and date | 101 year-months |
| demand | [fpp3 bank_calls](https://vincentarelbundock.github.io/Rdatasets/doc/fpp3/bank_calls.html) | Call count band from time and calendar features | 19 UTC dates |
| incidence | [dslabs us_contagious_diseases](https://vincentarelbundock.github.io/Rdatasets/doc/dslabs/us_contagious_diseases.html) | Positive case count band from year, reporting weeks, population and disease | 938 US state-years |

The sources came from rdatasets 0.2.10. The historical `new/README.md` records transformations and selection. Random date blocks measure temporal interpolation. Dependence across adjacent dates and years within states and repeated individuals may remain. Future forecasting and person-level generalization require separate tests.

Reoptimization followed the internally frozen `protocol.md`, `method.sha256` and `run_m.sh` without external preregistration. The first run stopped before total NLL aggregation when `demand_2602` failed a historical margin check. Row computations for age and climate had run. Viewing evaluation inputs during margin checks precludes treating M as untouched throughout. Evaluation scores did not change coefficients or selection.

A v23 floor of $10^{-18}$ lifted a competitor near $9.41\times10^{-26}$. Computing $1-h$ in v24 also lost precision. The worst change in log margin from v22 through the original v25 was −16.17942. We capped only competitor-to-winner ratios exceeding the prior permitted maximum, then renormalized without labels. Counts of adjusted outputs were 378, 1,178 and 165 at v23, v24 and final v25, with possible overlap. Every comparator starts identically.

Historical directories `base/untouched`, `base/legacy` and `precheck` held original branches, initial hashes, fits and the interruption record. All arrays in 12 primary and 12 state-experiment weight files matched across runs. A separate M-specific C++ check using stored prior probabilities reduced the maximum log error against the final corrected anchor from 0.00017180 in original v25 C++ to below $1.43\times10^{-14}$. This did not measure full deployment time on M.

### Comparators and compute budget

New comparators shared the v25 outputs, inputs, residual models, fit and selection rows. Each independently searched $\gamma\in\{0.006,0.06,0.6,10^6\}$, $\rho\in\{0.10,0.80\}$ and $\beta\in\{0,0.125,0.25,0.5,0.75,1\}$, totaling 48 candidates. Selection minimized validation NLL plus 0.4 times the standard error of row differences against v25 with tie tolerance $10^{-12}$. The common intermediate estimate was $c=(a+b)/2$.

| Name | Permitted operations |
|---|---|
| General Ball | Project under $D_{\rm KL}(c\Vert x)$ to keep the winner, then limit centered log displacement to radius $2\log2$. Some margins may decrease. |
| base | Keep competitor ratios fixed and adjust winner probability toward $\max(p_j,c_j)$. |
| local | Clip each target log-ratio increment independently and normalize. |
| direct | Apply the same radius bound and a $D_{\rm KL}(c\Vert x)$ projection preserving every original margin. |
| v25rule | Apply the previous two-step donor selection rule to the new estimator. |
| simple | Project a single intermediate estimate onto the same feasible set of probability ratios. |
| plain | A single correction preserving the winner while allowing margins to decrease. |
| twin | Output the primary design’s optimal probabilities directly, with no transfer of node states. |

Earlier stages remained fixed to isolate the final layer. The no-redistribution control removes or directly replaces the new layer. Retraining without transport in every layer is a separate experiment. To match budgets we evaluated one graph containing every branch under each method’s selected parameters and read its output. Independent replay in `equal26.py` matched stored per-row NLL for 2,160 combinations of 216 models and 10 methods. Standalone implementations can differ in branch count and minimum latency.

Primary comparisons subtract Ball, base, local, direct and v25 NLL from v26. We resampled groups within each task, retained all nine repetitions and divided total loss by total rows in each sample. Intervals use the 0.5% and 99.5% quantiles of 5,000 resamples. Adoption required all five upper limits below zero and passing margins. Bonferroni bounds family error at 5% if each interval achieves nominal coverage. These approximate intervals condition on fixed tasks and fits. Call volume has only 19 groups. Additional controls, bounds and task exclusions are diagnostic.

## 5. Overall NLL and the contribution of redistribution

### Primary M decision

Lower natural-log loss is better. Differences subtract each comparator from v26. Wins and losses are descriptive. A model-level mean difference smaller than $10^{-13}$ in magnitude counts as a tie. These repetitions are dependent.

| Comparator | NLL | Difference | Group-based 99% interval | v26 wins/ties/losses |
|---|---:|---:|---|---:|
| v26 | 1.511469 | 0 | Reference | |
| General Ball | 1.382399 | +0.129071 | [+0.112717, +0.145483] | 2·0·34 |
| base | 1.511662 | −0.000192 | [−0.001045, +0.000819] | 13·14·9 |
| local | 1.511633 | −0.000163 | [−0.000640, +0.000343] | 17·12·7 |
| direct | 1.511290 | +0.000180 | [−0.000096, +0.000440] | 11·14·11 |
| v25 | 1.511692 | −0.000222 | [−0.001272, +0.001051] | 11·16·9 |

None of the five comparisons met the adoption rule. In 104,881 of 110,592 repeated outputs general Ball reduced at least one margin by more than $10^{-8}$. Winner-only plain reached 1.360509, so general Ball was not even the strongest comparator across all policies. Margin-preserving direct also had lower mean loss than v26.

### Winner and competitor terms

| Reference for v26 | Binary winner term | Competitor term | Total |
|---|---:|---:|---:|
| v25 | +0.009832 | −0.010054 | −0.000222 |
| Reoptimized base | +0.009862 | −0.010054 | −0.000192 |
| General Ball | +0.083534 | +0.045537 | +0.129071 |

Against v25 the 99% intervals were [−0.014631, −0.006009] for competitors and [+0.005971, +0.014070] for the winner. Winner cost offset 97.8% of the gain. Of 0.009832, the first-order term accounted for 0.009217. Holding the v26 competitor distribution fixed and using the smallest allowed winner increase still cost 0.009914, repeating the v25 mechanism. Projecting general Ball back to its historical margins gave repair NLL 1.511170. The observed loss of 0.128772 is specific to that projection.

### Task results and sensitivity

| Task | v25 | v26 | General Ball | base | Winner cost for v26 | Loss contribution of competitor gains |
|---|---:|---:|---:|---:|---:|---:|
| Age | 1.384118 | 1.383904 | 1.382381 | 1.384170 | +0.000010 | −0.000223 |
| Temperature | 1.002939 | 1.001149 | 0.878308 | 1.002680 | +0.004196 | −0.005987 |
| Call volume | 2.873348 | 2.875448 | 2.495377 | 2.873835 | +0.034384 | −0.032284 |
| Case counts | 0.786362 | 0.785377 | 0.773530 | 0.785962 | +0.000739 | −0.001724 |

All four competitor terms fell. On call volume, mean confidence exceeded accuracy by +0.39838 and winner cost outweighed competitor gains. Omitting this task gave −0.000794 [−0.001422, −0.000176] vs. base but +0.045404 [+0.033722, +0.057517] vs. general Ball. Omitting temperature reversed the sign vs. base to +0.000254. Post-hoc exclusions did not determine adoption.

| Task omitted | v26 minus Ball | Difference vs. base | Difference vs. v25 |
|---|---:|---:|---:|
| Age | +0.171587 | −0.000168 | −0.000225 |
| Temperature | +0.131147 | +0.000254 | +0.000300 |
| Call volume | +0.045404 | −0.000794 | −0.000997 |
| Case counts | +0.168145 | −0.000061 | +0.000032 |

### Additional tests of structural effects

With the v26 estimator and blend fixed, NLL was 0.000009 below v25rule. Independently reoptimized v25rule reached 1.511538, with a 99% difference interval of [−0.000197, +0.000052]. Single-estimate projection (simple) reached 1.511299. Optimizing worst-case surrogate gain did not improve the empirical ranking.

In B, taking the general Ball estimator and solving with both distributions gave 1.511393. Projecting its output directly gave 1.511136. Imported state in C gave 1.511455, 0.000015 below twin with a 99% interval [−0.000073, +0.000048]. Against the full second transfer at C coefficients the difference was +0.000002 [−0.000051, +0.000054]. Reoptimizing only the first step gave 1.511260. Neither the second transfer nor the propagated state showed an independent NLL gain.

### Rechecks on historical data

| Evaluation set | v25 | v26 | General Ball | base | local | direct |
|---|---:|---:|---:|---:|---:|---:|
| H | 1.455138 | 1.455237 | 1.378964 | 1.455300 | 1.454714 | 1.455444 |
| I | 1.221430 | 1.220012 | 1.198742 | 1.220948 | 1.220047 | 1.219706 |
| J | 1.253596 | 1.253230 | 1.242782 | 1.253726 | 1.253127 | 1.253281 |
| K | 0.799343 | 0.798293 | 0.770906 | 0.798637 | 0.798176 | 0.797716 |
| L | 1.188916 | 1.188676 | 1.131212 | 1.189295 | 1.188714 | 1.188663 |
| M | 1.511692 | 1.511469 | 1.382399 | 1.511662 | 1.511633 | 1.511290 |

Point estimates favored v26 against base in all six sets and favored general Ball in all six. The first five supported development, so these are not six independent experiments. Updating the starting point, shared features and downstream fit changed general Ball on L from 1.137393 to 1.131212. The old record remains intact.

## 6. Limits even with known labels

Two post-evaluation lower bounds separate the cost of historical margins from the limitations of the algorithm. Only the diagnostic used labels as oracle inputs. Prediction and policy selection never did.

### 6.1 A lower bound from margin protection alone

When $y\ne j$, write $m_y=\log(p_j/p_y)$. If a new distribution $P$ preserves the historical margin, $P_j\ge e^{m_y}P_y$ and $P_j+P_y\le1$. Therefore

$$
-\log P_y\ \ge\ L_\infty(y) =
\begin{cases}
0 & y=j,\\
\log(1+e^{m_y}) & y\ne j.
\end{cases}
$$

Approach this bound by sending other probabilities to zero while retaining the ratio of the winner to the true class. When the winner is correct, its probability can approach one. Strict positivity may prevent attainment. No transport algorithm, node state, extra information or inference budget can evade the inequality while preserving that margin.

Applying the two-step multiplier limits gives a stronger bound for $S=\{j,y\}$.

$$
L_4(y)=\log\frac{\sum_{i\in S}p_i+\frac14\sum_{i\notin S}p_i}{p_y}.
$$

True-class probability is maximized by zero suppression of $y$ and $j$ and suppression of $\log4$ for the rest. The two-step construction can attain it. This oracle chooses with advance knowledge of each label and gives no guarantee of learnability.

| Task in M | Margin-only lower bound | Two-step lower bound | Observed Ball | Combinations where margins alone preclude beating Ball |
|---|---:|---:|---:|---:|
| Age | 0.611281 | 0.875819 | 1.382381 | 0/9 |
| Temperature | 0.788205 | 0.850425 | 0.878308 | 0/9 |
| Call volume | 2.816285 | 2.831976 | 2.495377 | 9/9 |
| Case counts | 0.518341 | 0.597743 | 0.773530 | 0/9 |
| Overall | 1.183528 | 1.288991 | 1.382399 | No impossibility result for the task average |

On call volume, margins alone account for at least 0.320909 of the 0.380071 gap, about 84.4%. Including capacity leaves at least 0.336599. Resampling 19 days gave a diagnostic 99% interval of [+0.260346, +0.389059] for the first floor minus Ball. The within-sample inequality requires no statistical assumptions. The margin-only floor also exceeded Ball for all 9 combinations on life in H and 6 on calendar in K.

Allowing a relaxation of at most $\epsilon$, we solved for the point where $\mathbb E[(1-I)\log(1+\exp(m_y-\epsilon))]$ equals Ball NLL. Call volume needs at least 0.740669 log units, or a factor of 2.097 in the competitor-to-winner ratio. This optimistic necessary condition drops other constraints including winner preservation. v26 did not apply it.

### 6.2 Feasible sets and empirical performance

For each v26 output define $d=\operatorname{center}(\log(P/p))$. Then $\operatorname{softmax}(\log p+d)=P$ and $\|d\|_2\le2\log2$. General Ball contains these outputs given enough compute and expressive capacity to reproduce the policy. Under those conditions no uniform strict risk advantage over optimal Ball is possible. Finite samples, estimators and optimization procedures can still favor one generalization pattern.

The experimental general Ball did not globally optimize NLL over directions, yet won the four-task mean. A two-step floor below Ball on M does not establish that an observable policy can attain it. Future tests must separate effects on the next layer from direct twin calculations.

## 7. Numerical verification and C++ implementation

### Redistribution and margin checks

| Check | Results for 216 models across H through M |
|---|---:|
| Evaluation outputs and changes | 206,338 of 663,552 outputs changed by more than $10^{-9}$ |
| Minimum margin change across steps and historical margins | At least $-3.56\times10^{-12}$ |
| Maximum fraction sent per step | Below 0.499941 |
| Retransmission of received mass | 0 |
| Maximum difference between transferred mass and total variation distance | Below $3.43\times10^{-16}$ |
| Residuals for mass and weighted first and second moments | Below $1.12\times10^{-16}$ |
| Maximum difference in final probabilities between independent C++ and Python implementations | Below $6.67\times10^{-16}$ |
| Maximum difference between logged and C++ internal states | Below $4.45\times10^{-16}$ |
| Minimum worst-case surrogate gain | 0 |
| Maximum gap between recomputed dual upper bound and primal gain | Below $7.08\times10^{-13}$ |

State checks used the first 16 saved outputs per combination. Outflow, flow matrices, margins and probabilities were checked on every row. The constraints protect historical winner-to-competitor log ratios. They place no requirement on all pairwise competitor rankings or distances. A separate flow certificate for four-class log movement was checked independently of probability transfers.

On 25,600 synthetic inputs including sparse distributions, the initial worst surrogate gain was −0.838460. Log-ratio interpolation brought the minimum to 0. An independent breakpoint solver gave a maximum optimality residual around $3.362\times10^{-8}$. C++ and NumPy final probabilities agreed within $3.34\times10^{-16}$. Locations differed by more than $10^{-8}$ in 15 cases. Historical records were `front/original.py` and `front/joint_before.csv`.

### Three changes to shared computation

1. Divide the first forest’s 300 trees into up to 16 upper paths and narrow feasible paths by bit intersections using feature ranks. Keep exact threshold lookup. For 280 trees in the second forest, check up to 16 possible leaves directly. Accumulate six pairwise margins in blocks of 64 support vectors. Requests and outputs are uncached.
2. Replace dense construction of up to 992 edge columns in the earlier 32-node transport LP with sparse edges and bases of size 35 or 36. Check whether alternate optima change displacement. If a nonbasic column $a_l$ has zero reduced cost and $D_l-D_B B^{-1}a_l=0$, replacing a basis column leaves displacement unchanged. Uncertain LP or direction decisions fall back to the original computation. Some paths still call Python and SciPy SLSQP.
3. Connect v22 through v26 downstream operations in C++. The v25 shortcut raised mean NLL by 0.007660 on H, I and J and by 0.001662 on L. Solving the previous displacement problem retained the original result. Of 147,456 cases, 7,596 called the original implementation before acceleration and 5 fell back after it. Transport problems still required solutions.

All 144 values and branch choices on 147,456 common inputs matched v25 bitwise. Another 14,208 near-threshold cases matched. Preparation averaged 39.175 ms of CPU per model and was excluded from single-row timing. In a separate alternating-order check, 40 of 48 models reduced shared computation time. The historical front and prior guides record the environment and tests.

## 8. End-to-end single-row latency and NLL on the same requests

### Timing scope

AMD EPYC 9V74, Linux x86-64, g++ 14.2 and one CPU thread. With models resident, wall time ran from submitting one encoded row through shared computation, required prior transfers and corrections, and prediction return. It included Python boundaries and per-request arrays but excluded reads, encoding, compilation, training and initialization. Both paths include work outside C++. The v19 pair method in `serve.predict` shares the new common C++ computation. The v19 shared variant also shares the accelerated prior transport.

For H, I and J we used 872 earlier model-stratified requests with population branch weights. L used 32 uniform requests from each of 12 models. We timed six paths three times per request and reversed order for three more, giving 45,216 observations on 1,256 unique model-request pairs. We warmed up first and divided means for mean speedup. Within each model and stratum, 5,000 resamples kept repeated requests together and census strata fixed. Intervals condition on request sampling, without independent hardware repetitions.

| Segment | Shared C++ only | v19 | v19 shared | v26 before acceleration | v26 after acceleration |
|---|---:|---:|---:|---:|---:|
| H, I, J mean (µs) | 88.14 | 3,036.36 | 904.70 | 2,499.71 | 266.55 |
| L mean (µs) | 61.39 | 801.98 | 337.43 | 736.76 | 130.63 |
| H, I, J median (µs) | 53.62 | 127.71 | 125.41 | 103.09 | 80.16 |
| L median (µs) | 47.54 | 86.91 | 87.20 | 68.03 | 60.44 |
| H, I, J 99th percentile (µs) | 906.23 | 65,961.53 | 15,074.14 | 50,181.05 | 3,243.30 |
| L 99th percentile (µs) | 345.24 | 29,287.86 | 8,034.62 | 28,591.81 | 2,083.65 |

| Cohort and reference | Mean speedup | 99% interval | Range over 6 trials |
|---|---:|---|---|
| H, I, J vs. v19 | 11.39× | [10.51, 12.33] | 10.74× to 12.63× |
| L vs. v19 | 6.14× | [2.56, 9.28] | 5.11× to 9.49× |
| H, I, J vs. v19 shared | 3.39× | [3.00, 3.94] | 2.94× to 3.99× |
| L vs. v19 shared | 2.58× | [1.77, 3.43] | 1.76× to 4.25× |
| H, I, J vs. original v26 | 9.38× | [8.60, 10.22] | 7.91× to 10.60× |
| L vs. original v26 | 5.64× | [1.97, 8.67] | 4.14× to 7.99× |

Shared computation alone vs. v25 gave 1.14× [0.96, 1.36] on H, I and J and 1.25× [1.08, 1.47] on L. Rare slow prior solvers drove most overall gains. Median speed ratios were 1.59× and 1.44×. The 11.39× average overstates a typical request.

### Requirements for 100× speedup

Under an additive approximation with identical common cost $C$ and downstream costs $B_{19},B_{26}$,

$$
 S=\frac{C+B_{19}}{C+B_{26}},\qquad
 S\ge100\Longrightarrow C\le(B_{19}-100B_{26})/99.
$$

Even with v19 time fixed, the v26 budget would be 30.36 µs on H, I and J and 8.02 µs on L. Shared work alone measured 88.14 µs and 61.39 µs. Holding that cost fixed and dropping all downstream work gives estimated ceilings of 34.45× and 13.06×. Removing shared cost on both sides with current downstream differences gives about 16.53× and 10.70×. Call boundaries and cache interactions make these implementation diagnostics. Other algorithms may have different limits.

### NLL preservation

All evaluation rows for 48 models ran separately with downstream initialization 201 as in the latency test. Keep these results separate from the main table using other seeds. The accelerated common prior for v19 differed from the original timing path by less than $1.57\times10^{-12}$ in maximum logit error.

| Cohort | v19 shared | v25 with equal slack | Offline v26 without slack | Deployment v26 before acceleration | Deployment v26 after acceleration |
|---|---:|---:|---:|---:|---:|
| H, I, J (110,592 cases) | 1.333176 | 1.310557 | 1.309997 | 1.310011 | 1.310011 |
| L (36,864 cases) | 1.199237 | 1.187981 | 1.187606 | 1.187619 | 1.187619 |
| Total (147,456 cases) | 1.299691 | 1.279913 | 1.279399 | 1.279413 | 1.279413 |

Accelerated v26 minus v19 shared was −0.023164 [−0.026049, −0.020088] on H, I and J and −0.011617 [−0.017564, −0.004968] on L. This compares entire models and cannot isolate the new layer. Both v26 deployment paths used winner log-margin slack $2\times10^{-4}$. Mean difference $-2.63\times10^{-15}$ and maximum row difference $3.4131\times10^{-10}$ met tolerance. All four probabilities matched bitwise on 141,583 cases. No winner changes or margin violations occurred.

Deployment and offline v26 differ in slack and input arithmetic. Deployment NLL exceeded offline NLL by +0.00001450 [approximately +0.00001286, +0.00001613]. The evidence supports no additional loss within tolerance when accelerating the deployment reference. Exact offline equivalence and nonincreasing loss on every row remain unproven.

## 9. Reproducibility and next decisions

We assembled only retained files in a separate directory and rebuilt the required C++ dependencies. Four models from H, I, J and L verified shared computation and both v19 paths. We refit on saved M inputs and repeated selection, scoring, statistics and C++ checks. All 1,440 arrays in 87 files listed in `repeat26.csv` and corresponding CSV records matched. This tested replication on the same data.

Three findings guide the next design.

1. Check the call volume floor before assuming a win under unchanged margins. A four-task improvement must offset the structural loss here with gains elsewhere.
2. Use direct projection and twin as primary controls. Test whether the transport path leaves independently predictive information for the next layer. Design C did not meet this criterion.
3. Reduce both common and branch-specific costs. Retest 100× with identical C++ front ends on identical requests and report the comparison with a shared accelerated prior as well.

The historical guide recorded reproduction and file locations. The original `main` and `secondary` directories held statistics, `speed` held row comparisons, `front` held numerical counterexamples, `prior` held earlier corrections and `new` held sources and split checks.
