# Addendum to the PINN protocol: exploratory follow-up (pinn-addendum-v1)

Written on 9 December 2026, **after** the pre-specified study (docs/PINN_PROTOCOL.md) was complete and its results were known, and **before** any run listed below. Everything here is exploratory. It does not change or replace the pre-specified analysis, and the paper reports it separately and labels it as exploratory.

## Why

An external read of the draft raised five points:

1. Success sits near the noise floor (median final error 1.18% against a 1% threshold), and successes relapse. A constant learning rate may be the cause.
2. Several pre-specified cells give each run fewer updates than the earliest observed success (about 5,000 updates), so they are decided by design. The informative cell is B = 20,000, k = 2.
3. The "increasing hazard" claim rested on 15 events and a small AIC gap, with no interval on the shape.
4. The intro frames PINN failure as a seed lottery, yet failing runs look slow rather than stuck.
5. Generality: one PDE, one budget pair, one schedule.

## Part A: re-analysis of existing data (no new runs; `pinn/policy_sim.py`, `pinn/followup.py`)

These were computed on 9 December 2026 before this addendum was finalised. They are reported as post-hoc.

- **Select-and-continue simulation.** From the 180 saved runs that trained to 20,000 updates (calibration plus validation B = 20,000, k = 1, i.e. 60 per split), replay the policy "train k seeds for t0 updates, keep the one with the lowest held-out PDE residual (or training loss), continue it to 20,000 − (k − 1)·t0 updates". Grid: k ∈ {2, 3, 4, 8} and t0 ∈ {1,000, …, 8,000}. An oracle (true error) bound and a random-pick bound are included. With a constant learning rate a run's first n updates do not depend on its cap, so every policy is an exact replay. Monte Carlo over draws, with bootstrap intervals over runs.
- **Early predictiveness.** AUC of each criterion at t0 for eventual success by 20,000 updates.
- **Pooled hazard.** All 1,350 constant-learning-rate β = 20 runs (calibration and validation), right-censored at each run's own cap. Outputs: Kaplan–Meier curve, actuarial life table (2,000-update bins), and censored Exponential/Gamma/Weibull fits by AIC, with a bootstrap 95% interval for the pooled Weibull shape (400 resamples of runs within split).
- **Error bands.** Median and 10–90% / 25–75% ranges of relative L2 error against updates.
- **Deployable error (threshold-free endpoint).** In every attempt, keep the run with the lowest final held-out PDE residual (selectable without the exact solution) and report its true relative L2 error. Also reported: the median per cell, the fraction ≤ 1% and ≤ 2%, and the median difference to k = 1 with a stratified bootstrap interval.

## Part B: new runs (`pinn/addendum.py`, settings `configs/pinn_addendum.json`)

Everything not listed is as in the original protocol: β = 20, 3 split seeds (20261204–06), 4×50 tanh MLP, Adam with lr 1e-3, float32, evaluation every 100 updates, success = relative L2 ≤ 0.01 on 3 consecutive checks, and every run trains to its full cap. Init seeds are disjoint from each other and from the original study (checked in code).

| Stage | What changes | Design | Runs | Run-updates | Seeds |
|---|---|---|---|---|---|
| `decay` | Cosine learning-rate decay from 1e-3 to 0 over **each run's own cap** (budget-aware) | B = 20,000; k ∈ {1, 2, 4}; 30 attempts per split | 630 | 5.4 M | 700000–700629 |
| `budget40k` | Larger budget, constant learning rate | B = 40,000; k ∈ {1, 2, 4} (runs of 40k, 20k, 10k); 30 attempts per split | 630 | 10.8 M | 800000–800629 |
| `burgers` | Second PDE: viscous Burgers u_t + u u_x = (0.01/π) u_xx on [−1, 1] × [0, 1], u(x, 0) = −sin πx, u(±1, t) = 0; finite-difference reference (checked against Cole–Hopf in the tests); **10,000** collocation points | 30 runs per split to 40,000 updates, constant learning rate | 90 | 3.6 M | 850000–850089 |

### Pilots (not study data, not reused)

- Burgers with the advection setting's 1,000 collocation points, 4 runs, CPU, seeds 990000–990003. After 18,000 updates the error was 23–42%, and the held-out residual was 100–1,000 times the training residual (memorisation of the collocation set). Raising the count to 10,000 points (the common Raissi et al. setting) is therefore part of the Burgers design.
- Burgers with 10,000 points, 2 runs, 8,000 updates, CPU, seeds 990000–990001. The held-out residual tracked the training residual (no memorisation). The error fell from 16–30% at 2,000 updates to 7.2–7.4% at 8,000 updates and was flattening.

### Analysis

**decay and budget40k.** The same structure as the pre-specified validation:
- Attempt success per split and k, with Clopper–Pearson intervals and pooled counts.
- Fisher exact tests of k = 2 and k = 4 against k = 1 within each split. That is 6 tests per stage and 12 in all, Holm-adjusted together. These are exploratory p-values.
- Pooled risk differences with a split-stratified bootstrap (5,000 resamples).
- Deployable error as in Part A.
- Threshold sensitivity at 0.005, 0.01, 0.02 and 0.05.
- Relapse counts and median final error by run length.

**burgers.**
- No attempt-level runs. Restart policies are evaluated from the completion curve, which is valid by the prefix property under a constant learning rate: predicted success 1 − (1 − F(B/k))^k for B ∈ {10k, 20k, 40k} and k ∈ {1, 2, 4}, with bootstrap intervals over runs.
- Thresholds 0.01, 0.02, 0.05 and 0.10 are all reported. The 0.10 threshold was added because the pilot ended near 7%. If no run reaches a threshold, that is reported as such.
- Also reported: final and best-ever error, the held-out/training residual ratio, and the earliest success time.
- No tests.

**Combined hazard.** The `budget40k` runs (constant learning rate) are added to the pooled hazard analysis of Part A, which extends the observed horizon to 40,000 updates.

### Predictions recorded before the runs

These come from the pooled constant-learning-rate data of Part A (1,350 runs, 123 successes).

| | Kaplan–Meier | Gamma fit | Weibull fit | Exponential fit |
|---|---|---|---|---|
| P(one run succeeds by 10k) | 0.143 | 0.106 | 0.099 | 0.126 |
| P(one run succeeds by 20k) | 0.460 | 0.517 | 0.504 | 0.239 |
| B = 40k, k = 2 (two runs of 20k) | 0.71 | 0.77 | 0.75 | 0.42 |
| B = 40k, k = 4 (four runs of 10k) | 0.46 | 0.36 | 0.34 | 0.42 |
| B = 40k, k = 1 (one run of 40k) | 0.79 if the hazard stays at its 10–20k plateau (≈ 0.09 per 2k updates) | 0.95 | 0.99 | 0.42 |

The expectation is that one 40k run beats two 20k runs, and both beat four 10k runs. If one run is not better than two, the conclusion is limited to budgets near the dead time.

For `decay` there is no numerical prediction. The hypotheses are:
- (i) decay lowers the final error and raises single-run success at every cap;
- (ii) the dead time remains, so one run of 20k still beats k = 2 and k = 4.

If decay makes 5k or 10k runs succeed often enough that k = 2 or 4 wins, that will be reported as a reversal.

## Code changes after the original study

- `pinn/ensemble.py`: optional `lr_schedule` / `lr_horizon` keys. When they are absent (all original batches), training is unchanged. This was checked by re-running a 3-member advection and a 3-member Burgers batch (400 updates, CPU) before and after the change; the trace files were byte-identical.
- New: `pinn/addendum.py` (stages, seeds, batching, two-GPU worker split), `pinn/followup.py` (Part A analysis and addendum tables), `pinn/policy_sim.py` (select-and-continue), `scripts/build_kaggle_kernel.py` (self-contained Kaggle runner with embedded code hashes).
- The original stages, their data and their frozen predictions are untouched. Addendum data goes to `$PINN_DATA/addendum`.

## Compute

Kaggle notebook, GPU T4 × 2, one worker process per GPU. Torch/CUDA versions and the GPU name are recorded in `addendum/protocol/<stage>.json`. The kernel embeds the code with SHA-256 hashes (`addendum/build_info.json`).

## Results (added 9 Dec 2026, after the runs)

Everything above this section was written before the runs and has not been changed. The run used Kaggle kernel `radical1/pinn-restarts-addendum` version 1 on 2 × Tesla T4 with torch 2.11.0+cu130. It took 10,921 s, and all 1,350 planned runs completed. The data are in `$PINN_DATA/addendum`, and the analysis is in `output/pinn/followup/followup_report.txt` (`python -m pinn.followup`).

**Doubled budget (B = 40k), compared with the predictions above:**

| | Predicted (Kaplan–Meier / plateau) | Observed |
|---|---|---|
| k = 1 | 0.79 (plateau); 0.95–0.99 (parametric fits) | 0.82 (74/90) |
| k = 2 | 0.71 | 0.68 (61/90) |
| k = 4 | 0.46 | 0.38 (34/90) |

- The expected ordering held, and the parametric fits overshot for k = 1 because the hazard levels off.
- k = 2 vs k = 1 was not significant in any single split. The pooled risk difference was −0.14 (95% CI −0.27 to −0.02).
- k = 4 vs k = 1 was significant after Holm in 2 of 3 splits.

**Decay:**
- Hypothesis (ii) held: one run of 20k beat k = 2 (69/90 vs 15/90) and k = 4 (0/90), and all 6 tests were significant after Holm.
- Hypothesis (i) failed for short runs. Decay raised success for 20k runs (0.77 vs 0.46) but not for 10k runs (0.09 vs 0.14). It made 5k runs much worse (median final error 53% vs 2.7%).

**Burgers:**
- With 10,000 points the median held-out/training residual ratio was 1.0.
- The earliest 1% success came at 12,900 updates; 50 of 90 runs reached 1% by 40k.
- The ordering k = 1 ≥ k = 2 ≥ k = 4 held at every budget and threshold.

**Combined hazard (1,980 runs, 314 successes):**
- Weibull shape 2.28 (95% CI 2.14–2.42).
- From 20k to 40k the hazard stays at 6–19% per 2k updates, with no sustained decrease.
