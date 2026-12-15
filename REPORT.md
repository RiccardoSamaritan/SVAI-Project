# Verifying fairness and monotonicity of a recidivism network: how much do verifiers lose against the exact answer?

**Safe and Verified AI 2026/27 · Project V2 · Alessio Martucci, Riccardo Samaritan**

- [Code](https://github.com/RiccardoSamaritan/SVAI-Project)
- [Data](https://github.com/propublica/compas-analysis/blob/master/compas-scores-two-years.csv) 

## 1. Introduction

COMPAS is a risk-assessment tool used in US courts, with a documented controversy on racial bias ([ProPublica, 2016](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm)). We train a small ReLU network that predicts two-year recidivism from the COMPAS data and verify two properties that compare *two inputs* of the network: individual fairness with respect to race, and monotonicity in the number of prior offences. Each property is encoded with two copies of the same network that share the input except for the attribute (self-composition).

The domain is small enough to enumerate (about 12 million integer profiles), so we know the exact answer on integer profiles. We use it as a guide for the verification methods, which also work where enumeration is impossible. The project has four goals:

- Measure whether the network is individually fair with respect to race.
- Check whether the score is monotone in the number of priors
- Measure how much IBP, CROWN, $\alpha$-CROWN, $\alpha$,$\beta$-CROWN and an exact MILP lose against the exact answer, and how much the shared-input encoding gains over bounding the two copies separately
- We assess what a verified individual fairness guarantees, and what it does not, when age and priors are correlated with race.

## 2. Data and models

### Data
 `compas-scores-two-years.csv` (ProPublica) with the standard filter (screening within ±30 days, `is_recid ≠ −1`, charge degree not "O", score available): 6,172 rows. 
 We keep the two largest race groups: 5,278 individuals (3,175 African-American, 2,103 Caucasian), so every fairness result holds between these two groups only. 
 Target feature: `two_year_recid`. Features (8): age, sex, race (binary), priors count, three juvenile counts (felonies, misdemeanours, other), charge degree (felony / misdemeanour).

### Models
An MLP with 8 input features, two hidden layers with 32 ReLU neurons each and a logit output (decision "high risk of recidivism" if $f > 0$). 

We split the data into train (80%) and test (20%).
Then we train two networks:

- $f_S$, the standard network: test accuracy 0.675;
- $f_B$, the same architecture with the race weight fixed at zero during training: test accuracy 0.680. This network is individually fair on race by construction.

$f_B$ is a separately trained network, so its weights differ from those of $f_S$ everywhere, not only on race; on the 5,278 people the two networks take the same decision 94% of the time.

## 3. Properties and encoding

We verify three properties, each comparing two inputs of the same network. The first two concern race. P1 asks that changing only the race of a person moves the score by at most a small amount $\tau$; P2 asks that it never changes the decision, so that two people who differ only in race always receive the same risk class. The third concerns the number of prior offences: P3 asks that one more prior never lowers the score, all else being equal.

Let $x$ be a profile, $r \in \{0, 1\}$ the race and $e_p$ the unit vector of priors count. Each property is verified on a composed network built from two copies of the same $(x,r)$ with shared input:

| | Composed network | Property                                                                    |
|---|---|-----------------------------------------------------------------------------|
| P1 (graded fairness) | $d(x) = f(x, 1) − f(x, 0)$ | $\|d(x)\| \leq \tau$ for every $x$ in the cell, $\tau \in \{0.05, ..., 1\}$ |
| P2 (decision fairness) | $h(x) = [f(x, 0), f(x, 1)]$ | no $x$ receives opposite decisions                                          |
| P3 (monotonicity) | $gM(x) = f(x + e_p) − f(x)$ | $gM(x) \geq −\eta$, $\eta = 10^{-4}$, priors $\leq 37$                       |

P3 tolerates a drop of $\eta = 10^{-4}$: when an extra prior leaves the score unchanged, verifiers compute a bound slightly below zero and could not prove $gM \geq 0$.

We use P1 as the main fairness property. To compare the methods we need a property on which the methods give different answers, and P2 is poorly suited to this because it has no parameter that controls how hard it is to verify. P1 constrains the difference $d$ directly, and its threshold $\tau$ sets that difficulty. Scanning $\tau$ is our analogue of the $\varepsilon$-scan recommended for robustness. We keep P2 to measure fairness on real people.

VNN-LIB has no strict inequalities, so we write the unsafe set of P2 with a small margin $\delta = 10^{-5}$:

$$(Y_0 \geq \delta \land Y_1 \leq 0) \lor (Y_0 \leq 0 \land Y_1 \geq \delta)$$

With $\delta = 0$, a point where both logits are exactly 0 would count as unsafe, although both races get the same decision ("low risk").

## 4. Domain, cells and ground truth

The domain is the observed range of each feature (age 18–80, priors 0–38, juvenile counts 0–10 / 0–13 / 0–7). Age and priors are split into 10 × 10 bands. Continuous relaxation is used only on integer features. Binary features (sex, race, charge degree) are fixed in each cell, because relaxing them creates profiles that do not exist, such as race = 0.5. For P3 this means one box per race. A proof on a box holds for all its integer profiles, while a continuous counterexample must be checked on integers.

We use two cell designs:

- **2-D cells**: only age and priors vary, and every other discrete feature is fixed. There are 492,800 cells of about 25 integer profiles each, and we verify 100, drawn with a fixed, stratified rule (rare juvenile counts, P3 violated, P2 violated, near the boundary, clean).
- **Large cells**: the juvenile counts are free too, so only sex and charge degree are fixed. There are 400 cells of about 30,000 integer profiles each, and we verify 40 (P3 violated, P1 non-trivial, other).

We added the large cells after a width scan on three cells (`results/scan.csv`) and a pilot (`results/pilot_juv.csv`). In the scan, with every discrete feature free (55–110 unstable ReLUs), no incomplete method certifies P3. On the 2-D cells (0–24 unstable ReLUs), CROWN, $\alpha$-CROWN, $\alpha$,$\beta$-CROWN and MILP all verify P3. With the juvenile counts free (34–91), we see verified, falsified and unknown results, and MILP and $\alpha$,$\beta$-CROWN no longer always agree.

### Ground truth
We evaluate both networks in float64 on every integer profile: 12.1 million profiles for P1/P2 and 23.6 million for P3 per network. The domain contains impossible profiles, such as an 18-year-old with 38 priors; we therefore separate *plausible* profiles (all three juvenile counts ≤ 2, the 99th percentile of the data) from *extrapolated* ones, and report results on the 5,278 real people.

## 5. Methods

- **IBP, CROWN, $\alpha$-CROWN** (auto_LiRPA; $\alpha$-CROWN with 20 iterations), each in two encodings: the composed network (shared input) and two passes, i.e. bounds of f on each copy's box combined afterwards, as if the two copies had independent inputs. Two passes are sound but ignore that both copies read the same x.
- **MILP** (SciPy/HiGHS). One function builds both copies with shared x; big-M constants are the CROWN pre-activation bounds of each copy (Lecture 8), and stable ReLUs are fixed. The MILP maximises the violation margin, so it returns the exact optimum next to the verdict. Variants on the continuous box and on integer inputs; the integer MILP matches the enumeration.
- **$\alpha$,$\beta$-CROWN** with the input-split configuration recommended for few perturbed inputs; one VNN-LIB file per cell and property. We report its internal verification time, without the start-up of the process (`results/abcrown_times.csv`).
- **split** (our implementation, `split.py`), input splitting with recomposition in the spirit of Urban et al.: on each piece, (1) a single profile is evaluated exactly; (2) if CROWN certifies the piece it is closed; (3) if at most 20 ReLUs are unstable an integer MILP closes it; (4) otherwise the widest integer feature is halved. The cell is verified iff every piece is. split verifies the integer profiles of a cell, while MILP and $\alpha$,$\beta$-CROWN verify its continuous relaxation, so its counterexamples are never spurious.

Every counterexample is re-evaluated in float64 with PyTorch and in float32 with onnxruntime, and labelled real, spurious or borderline. Time limits: on large cells 60 s per solver call for every complete method; on 2-D cells 120 s per MILP query, 60 s per $\alpha$,$\beta$-CROWN box, 300 s per split run (none of them was reached there). The 2-D run and the large-cell run were made on different machines, so their times are not compared with each other.

## 6. Results

Over all runs, no method ever answers *verified* on a cell that contains an integer violation.

### Individual fairness with respect to race

$f_S$ is not individually fair: changing only race changes the decision of $f_S$ for 12.3% of the people in the data, and for 10.8% of all integer profiles of the domain (1.31 million of 12.1 million). $f_B$ flips no decision.

| network | all | African-American | Caucasian |
|---|---|---|---|
| $f_S$ | 647 / 5,278 (12.3%) | 424 / 3,175 (13.4%) | 223 / 2,103 (10.6%) |
| $f_B$ | 0 / 5,278 (0.0%) | 0 / 3,175 (0.0%) | 0 / 2,103 (0.0%) |

For 71% of the people, $f_S$ gives a higher score when their race is set to African-American (Figure 1).

![Figure 1](results/figures/q1_score_change.png)
*Figure 1. Change of the $f_S$ logit when only race becomes African-American, over the 5,278 people of the data (train and test).*

### Monotonicity in the number of priors

The score is monotone on real people but not on the whole domain.

| network | profiles | violations | plausible | extrapolated | real people |
|---|---|---|---|---|---|
| $f_S$ | 23,595,264 | 391 | 372 | 19 | 0 / 5,277 |
| $f_B$ | 23,595,264 | 187,732 | 100 | 187,632 | 0 / 5,277 |

On the 5,277 people of the data with at most 37 priors, one more prior always raises the score, by at least 0.026 for $f_S$ and 0.020 for $f_B$ (Figure 2). The violations lie elsewhere in the domain. For $f_B$, 99.9% of them have a juvenile count above the data's 99th percentile (Figure 3), a region where there is almost no training data to constrain the network. The 391 violations of $f_S$ are all on African-American profiles, while with race set to Caucasian $f_S$ is monotone on the whole domain. No real person is affected, but on this network the defect occurs for one race only.

![Figure 2](results/figures/q2_real_people.png)
*Figure 2. Change of the logit with one more prior on the people of the data: no person falls in the violation zone.*

![Figure 3](results/figures/q2_violations_by_juv.png)
*Figure 3. P3 violations over the whole domain by the largest juvenile count of the profile. Grey: beyond the 99th percentile of the data.*

### Losses of the methods and gain from the shared input

The incomplete methods are useful here because the two copies share their input (Figure 4). On the 2-D cells, CROWN verifies P3 on 118 of 200 cells with the shared input and on none with two passes, and $\alpha$-CROWN on 148 against none. P1 with $\tau = 0.3$ shows the same pattern (CROWN 143 against 52). IBP gives the same result with both encodings, since intervals are a non-relational domain and forget that the two copies read the same x. The lower bound of gM for $f_S$ shows how large these losses are. On average it loses 0.92 with IBP, 0.47 with CROWN on two passes, 0.037 with CROWN on the shared input and 0.021 with $\alpha$-CROWN. The gap between the continuous and the integer optimum is only 0.0004, so almost all of the loss comes from the method and very little from relaxing the integers.

![Figure 4](results/figures/q3_encoding.png)
*Figure 4. Cells verified on P3 (2-D cells, $f_S$ and $f_B$, 200 in total). Dotted: cells where P3 is true.*

On the large cells, only the complete methods answer P3 (Figure 5). IBP, CROWN and $\alpha$-CROWN verify none of the 80 large cells, although on the 2-D cells they verified up to 74%. The large cells have many more unstable ReLUs (27–106 on h, counting both copies), and the single-neuron relaxation becomes too loose.

![Figure 5](results/figures/q3_incomplete_vs_complete.png)
*Figure 5. Share of cells answered correctly (verified or falsified) on P3, 2-D cells against large cells.*

Among the complete methods, split leaves the fewest cells open (Figure 6). On P3 it answers 79 of the 80 large cells and finds all 15 violations, while MILP answers 77 and $\alpha$,$\beta$-CROWN 67. The weak point of $\alpha$,$\beta$-CROWN is proving the property, with 12 timeouts on $f_B$. Its initial attack finds counterexamples quickly, with a median of 0.06 s. On P1 for $f_B$, where we know that d = 0 everywhere, the ranking depends on $\tau$. With $\tau = 0.1$ MILP proves the most cells (29 of 40, against 27 for split and 24 for $\alpha$,$\beta$-CROWN), but with $\tau = 0.3$ split proves all 40, $\alpha$,$\beta$-CROWN 38 and MILP 32. One possible explanation, which we have not tested, is that the MILP computes the exact range of d once for every $\tau$, while branch and bound must tighten the bound below $\tau$, which is harder when $\tau$ is small.

![Figure 6](results/figures/q3_complete_methods.png)
*Figure 6. Complete methods on P3, 40 large cells per network, 60 s per solver call. Dotted: cells where P3 is true.*

As for cost, the median time on P3 per cell and network is 3.6 s for MILP, 17.7 s for split and 23.4 s for $\alpha$,$\beta$-CROWN (internal time of its two race boxes). Our network has 128 ReLUs across the two copies and runs on a CPU, a setting in which the MILP is competitive. $\alpha$,$\beta$-CROWN is designed to scale to much larger networks on a GPU.

P2 on $f_B$ exposes a limit of bounding the two outputs separately. The property holds by construction, yet $\alpha$,$\beta$-CROWN verifies it on only 91 of the 100 2-D cells and times out on the other 9. In the cells we inspected, the timeouts are exactly those crossed by the decision boundary. There both outputs of h take negative and positive values, and bounding them one at a time cannot show that they are equal, however much the box is split. The MILP, which encodes both copies on the same x, verifies 99. With the non-strict unsafe set, $\alpha$,$\beta$-CROWN had also returned 6 "counterexamples" with both logits ≈ 10⁻⁸, which the strict decision ($\delta$) removes.

### What a verified individual fairness guarantees

$f_B$ is individually fair by construction, and we verify it. Yet its errors are as unequal between groups as those of $f_S$ (Figure 7). Its false positive rate is 37% for African-American defendants and 16% for Caucasian ones (38% and 14% for $f_S$), and its false negative rate is 28% and 54% respectively (27% and 60% for $f_S$). Age and priors carry information on race (Figure 8). Verifying individual fairness therefore rules out a direct dependence of the decision on race, but group disparities can still pass through correlated features.

![Figure 7](results/figures/q4_fpr_by_group.png)
*Figure 7. False positive rate on the test set (1,056 people) per race group.*

![Figure 8](results/figures/q4_race_proxies.png)
*Figure 8. Correlation of each feature with race over the 5,278 people of the data.*

## 7. Limitations

We compare the methods on stratified samples (100 and 40 cells per network) chosen to contain violations, so the number of violated cells in a sample says nothing about how frequent violations are in the domain. For that we rely on the enumeration. We also trained each network only once. The verification certifies these two networks, and since the monotonicity defects in the extrapolated regions depend on how each was trained, we do not claim that they hold for the architecture.

The domain contains impossible profiles. We separate plausible from extrapolated ones with a simple rule on the juvenile counts, which still lets through some implausible combinations, such as a very young person with many priors. Race is binary in our setting, so fairness is certified between African-American and Caucasian defendants only.

The methods also do not all answer the same question. split works on integer profiles, while MILP and $\alpha$,$\beta$-CROWN work on the continuous relaxation, and on 2 cells of $f_S$ (P2) the latter two found counterexamples that do not exist on integers. Finally, $\alpha$,$\beta$-CROWN times are internal, MILP and split run in our Python process, and the two cell designs ran on different machines.

## 8. Use of large language models

We've used LLMs (Claude) as an assistant throughout the project: to review the code and the methodology, to write parts of the code (the large-cell design, the analysis tables and the figures), and to draft this report. Every part of the work was checked, run and discussed by us, and we can explain each of its choices.
