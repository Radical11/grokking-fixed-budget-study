# PINN sweep 2: transition zoom and robustness (exploratory, specified 12 Dec 2026)

Written after the first sweep's results were seen (docs/PINN_SWEEP.md) and **before any run listed
here**. Everything is exploratory. Settings: `configs/pinn_sweep2.json`; code: `pinn/sweep.py` with
`PINN_SWEEP_CONFIG=configs/pinn_sweep2.json`; data: `$PINN_DATA/sweep2`.

## What the first sweep showed (the reason for this design)

Single-run success by the cap, 1% threshold (first-sweep runs; Adam unless noted):

| Family | All succeed | Partial | None |
|---|---|---|---|
| Advection | β ≤ 17.5 (90/90 by 60k); β = 20: 88/90 | β = 25: 39/90 by 60k; β = 30: 38/90 and β = 35: 8/90 by 100k | β = 40, 50 (0/90 by 100k) |
| Reaction | ρ ≤ 3 (60/60 by 60k) | ρ = 4: 27/60, first at 40,300; ρ = 5: 3/60; ρ = 6: 1/60 | ρ = 8 |
| Helmholtz | a₂ ≤ 2 (45/45 by 40k) | a₂ = 3: 3/45, first at 34,800 | a₂ = 4 |
| Wave | | c = 0.5: 35/45 by 40k | c ≥ 1 |
| L-BFGS | advection β ≤ 25 (180/180); reaction ρ = 3 (55/60) | advection β = 30, 40: 31/120 | reaction ρ = 5, 7 |

One group was flagged by the first sweep's contradiction check: **reaction ρ = 6 at the 10%
threshold**. Its 32 successes (of 60) came between 12,400 and 54,100 updates, most of them between 12k
and 35k, and then the completion curve flattened (0.40 at 27k, 0.52 at 54k). Two runs of 27k
therefore beat one run of 54k by 0.12 (bootstrap CI above 0). The censored Weibull fit (shape 1.38)
averages over this late fall, so a non-parametric hazard check is added below. The point sets also
differed: 16/20, 7/20 and 9/20 successes. This was found after the fact, so Part 1 replicates it with
new seeds and a longer cap, and a new stage repeats ρ = 6 on 10 new point sets.

In the other partial cells the successes came late, close to the cap. The first sweep therefore cannot tell
whether the runs that had not succeeded were **slow** (they would succeed with more updates: a rising
hazard, so one long run wins) or **stuck** (they never will: a falling hazard, where restarts can win).
That is the paper's central question, and it is open exactly where it matters.

## Questions

1. **Zoom (Part 1).** In the transition ranges, with caps long enough to see the tail, does the hazard
   keep rising or plateau (slow runs), or does it fall (stuck runs)? How fast does the time scale grow
   with difficulty?
2. **Robustness (Part 2).** At advection β = 20 (the paper's setting), does the rising hazard survive
   one-at-a-time changes to the training choices that the paper's threats section lists as untested:
   network size, learning rate, a step-based learning-rate decay, the number of collocation points,
   resampling, more point sets, and float64?
3. **Does the rule work in both directions?** A learning rate that decays quickly freezes long runs,
   which should make the hazard fall. If it does, the rule predicts that restarts win there. Seeing
   that happen would show the rule predicts the winner, rather than one long run always winning.
4. **L-BFGS.** Does the switch point matter, and does float64 remove the L-BFGS failures, as Xu et al.
   (2025, arXiv 2505.10949) report for PINN failure modes?

## Design

Shared settings as in the first sweep: tanh MLP 4×50, float32, Adam lr 1e-3, constant learning rate,
3 point sets (split seeds 20261204–06), checks every 100 updates, success = relative L2 ≤ 1% at 3
consecutive checks (2%, 5%, 10% also analysed). Every run trains to its cap. Seeds 2,000,000 and up,
disjoint from all earlier runs (checked by `python -m pinn.sweep plan`).

**Part 1: zoom (Adam, GPU)**

| Stage | PDE | Values | Caps | Runs per value |
|---|---|---|---|---|
| adv_zoom | advection | β = 22.5, 25, 27.5, 30, 32.5, 35 | 120k, 150k, 200k, 200k, 250k, 250k | 90 |
| rea_zoom | reaction | ρ = 3.5, 4, 4.5, 5, 6 | 120k, 150k, 200k, 200k, 200k | 90 |
| rea_splits | reaction | ρ = 6 on 10 new point sets (split seeds 20261301–10), 9 runs each | 100k | 90 |
| hel_zoom | Helmholtz | a₂ = 2.5, 3 | 100k | 45 |

β = 40 and the wave family are left out: no run succeeded there, so longer caps would cost the most
GPU time for the least information. Wave c ≥ 1 is a known failure of plain Adam (it usually needs
causal training), and is listed as a limitation.

**Part 2: robustness at advection β = 20 (Adam, GPU, cap 60k, 90 runs per value unless noted)**

The baseline is the first sweep's adv_adam β = 20 group: same settings and cap, 90 runs, 88/90
successes, first success 4,100, median success time of the successful runs 20,900.

| Stage | Change from the baseline | Values |
|---|---|---|
| rob_width | width (depth 4) | 25, 100, 200 |
| rob_depth | depth (width 50) | 2, 6, 8 |
| rob_lr | constant learning rate | 3e-4, 3e-3 |
| rob_decay | exponential decay: lr = 1e-3 × 0.9^((n−1)/N), which depends on the update n only | N = 1,000, 2,000, 5,000 |
| rob_points | number of collocation points | 250, 4,000 |
| rob_resample | new collocation points every M updates (the first M use the fixed set) | M = 1, 1,000 |
| rob_splits | 10 new point sets (split seeds 20261301–10), 9 runs each | baseline settings |
| rob_fp64 | float64 throughout | baseline settings |

At the end of 60k updates the decayed rates are 1.8e-6 (N = 1,000), 4.2e-5 (N = 2,000) and 2.8e-4
(N = 5,000).

**Part 3: L-BFGS (CPU, cap 20,000 evaluations, settings of configs/pinn_lbfgs.json)**

| Stage | What | Values | Runs per value | Baseline |
|---|---|---|---|---|
| lb_switch | Adam steps before L-BFGS, advection β = 20 | 100, 300, 1,000, 3,000 | 45 | L-BFGS pilot (1,000 steps) |
| lb_zoom | advection | β = 35, 50 | 45 | first sweep, β = 30, 40 |
| lb_zoom_rea | reaction | ρ = 4 | 45 | first sweep, ρ = 3 and 5 |
| lb_fp64 | float64, advection | β = 30, 40 | 60 | first sweep (float32): 31/120 |
| lb_fp64_rea | float64, reaction | ρ = 5 | 60 | first sweep (float32): 0/60 |

**Compute.** Five Kaggle sessions with the 10.5 h guard and split-first ordering of the first sweep:
gpu-a (adv_zoom and hel_zoom, about 8 h), gpu-b (rea_zoom and rea_splits, about 6 h), gpu-c (Part 2,
about 7.5 h),
cpu-a (lb_switch, lb_zoom, lb_zoom_rea) and cpu-b (lb_fp64, lb_fp64_rea). Estimates use the first
sweep's measured speed of 83 batch-updates per second per T4 (36 for Helmholtz) and assume float64
costs 4 times float32 on a T4.

Kaggle allows two GPU sessions at a time, so gpu-c starts when gpu-a or gpu-b finishes. Pushed on
12 Dec 2026: gpu-a, gpu-b, cpu-a and cpu-b at 06:14 UTC, gpu-c at 12:46 UTC when gpu-b finished. All
five sessions completed; all 3,195 runs finished (none paused).

**Code changes.** All default to the earlier behaviour, so earlier batches are unchanged (the 177
first-sweep batch configs rebuilt by the new code have the same signatures as the saved ones):
- `pinn/ensemble.py`: `lr_schedule = "exponential"` (step-based, so it keeps the prefix property),
  `dtype = "float64"`, and `resample_every`.
- `pinn/lbfgs.py`: float64.
- `pinn/sweep.py`: per-stage `fixed` settings, per-stage point sets, a configurable data folder and
  seed range.

## Analysis plan

1. **Per group** (stage × value × threshold), as in the first sweep: Kaplan–Meier completion curve,
   first success, median time, censored Weibull shape with a split-stratified bootstrap 95% CI, and the
   restart advantage max_B [F_k(B) − F_1(B)] for k = 2, 4 with bootstrap CIs.
2. **Zoom.** For each family, pool the first and second sweeps by difficulty value (Kaplan–Meier with
   each run censored at its own cap). Plot the log median time and the first success against
   difficulty, and fit a line to the log median, to measure how fast the time scale grows.
3. **Robustness.** For each Part 2 group against the baseline: the difference in success by 60k and the
   ratio of median times, with split-stratified bootstrap CIs, plus the restart advantage. For
   rob_points and rob_resample, also the held-out to training residual ratio (memorisation).
4. **Non-parametric hazard check.** The Weibull shape assumes a monotone hazard, so it can hide a
   hazard that rises and then falls (as at ρ = 6). For every group with at least 10 events, estimate the
   hazard in bins of 1/6 of the cap (actuarial life table) and the **late-hazard ratio**: the hazard
   in the last third of the cap over the hazard in the middle third, with a split-stratified bootstrap
   CI. A ratio CI wholly below 1 means the hazard falls late (stuck runs).
5. **Rule check across all groups with at least 10 events (both sweeps).** A table of hazard shape
   (falling late: late-hazard ratio CI below 1; rising: Weibull shape CI above 1 and ratio CI not below
   1; unclear otherwise) against restart advantage CI above 0 or not. Under the rule, a hazard that
   never falls never comes with a restart advantage.
6. **Point sets.** A log-rank test of equal completion curves across the 10 point sets of rob_splits
   and of rea_splits (1% and, for reaction, 10%), and the between-set spread of success by half the cap.
7. **L-BFGS.** Success by cap, number of stalled runs, and evaluations used. Float64 against float32
   (first sweep) with Fisher exact tests, which are exploratory. An L-BFGS run that stalls has stopped
   for good, so it is counted as a failure up to its cap. The first sweep's analysis instead censored it
   at the stall, as if it might still succeed, which hides traps. Both are reported; the first is the
   main one for L-BFGS (`pinn/sweep_analysis.py`, `stall_treatment` = `final` or `censored`).

## Predictions (written before the runs)

1. **Advection zoom.** Runs are slow, not stuck:
   - success by the cap is at least 0.9 at β = 22.5, 0.8 at β = 25, 0.6 at β = 27.5 and 30, 0.3 at
     β = 32.5 and 0.2 at β = 35;
   - the log median time rises about linearly with β (from the first sweep, the median roughly doubles
     every 5 in β);
   - the Weibull shape is above 1 wherever there are at least 10 events, and there is no restart
     advantage.
2. **Reaction zoom.** As for advection: successes keep arriving after 60k. Success by the cap is at
   least 0.9 at ρ = 3.5, 0.8 at ρ = 4 and 0.3 at ρ = 5 (all at 1%).
   **Replication of the ρ = 6 finding:** the zoom's ρ = 6 runs, censored at 60k to match the first
   sweep, again show at 10% a late-hazard ratio CI below 1 and a k = 2 restart advantage CI above 0.
   If they do not, the first-sweep flag is treated as a false positive. With the full 200k cap we make
   no prediction: the stuck runs may stay stuck (the advantage persists) or start succeeding later
   (the hazard rises again).
   In rea_splits the 10 point sets differ (log-rank p < 0.05 at 10%), because the first sweep's three
   sets did.
3. **Helmholtz zoom.** Success by 100k is at least 0.9 at a₂ = 2.5 and 0.5 at a₂ = 3.
4. **Robustness.** The Weibull shape stays above 1 and there is no restart advantage in every Part 2
   group except possibly rob_decay N = 1,000. Specifically:
   - width 25 and depth 2 are slower than the baseline; the others change the timing by less than a
     factor of 2;
   - lr 3e-4 is slower (median time at least 1.5 times the baseline); lr 3e-3 reaches 2% sooner but
     holds 1% less often (a higher noise floor);
   - decay N = 5,000 succeeds at least as often as the baseline;
   - **decay N = 1,000 freezes runs after about 20k updates: success by 60k falls below the
     baseline, the completion curve flattens, and the Weibull shape may fall below 1. If it does, k = 2
     restarts beat one long run at large budgets. This is the outcome the rule predicts for a falling
     hazard.**
   - 250 points: memorisation (held-out residual much larger than training residual) and fewer
     successes; 4,000 points: within a factor of 2 of the baseline;
   - resampling every update removes memorisation but raises the error floor at 1%; every 1,000
     updates is close to the baseline;
   - the 10 point sets do not differ significantly (log-rank p > 0.05; with 9 runs each this test has
     little power, so a null result is weak evidence);
   - float64 with Adam is within a factor of 2 of the baseline.
5. **L-BFGS.**
   - Switching after 100 or 300 Adam steps gives more stalled, wrong solutions than after 1,000;
     after 3,000 the time to success is about 2,000 evaluations later, with similar success.
   - β = 35 is partial and β = 50 fails; ρ = 4 lies between ρ = 3 (55/60) and ρ = 5 (0/60).
   - Float64 succeeds more often than float32 at β = 30 and 40, and stalls later. For ρ = 5 we make no
     prediction.

**What would contradict what.**
- *The rule* (a convex cumulative hazard means splitting cannot help): a group with a restart
  advantage CI above 0 while its Weibull shape CI lies wholly above 1. A falling hazard without a
  restart advantage does not contradict it (a falling hazard allows a restart advantage but does not
  force one).
- *The paper's empirical claim* (PINN failure is slow convergence, not bad seeds): any Part 1 group
  with a Weibull shape CI wholly below 1, or with a restart advantage CI above 0. Either would be
  reported as a regime where restarts help.
- *The rule's predictive value* is supported if the groups with a falling hazard, and only those,
  show a restart advantage (prediction 4, decay N = 1,000).

## Results (analysed 13 Dec 2026)

All 3,195 runs finished. Code: `pinn/sweep_analysis.py` (plan item 1, per group) and
`pinn/sweep2_analysis.py` (items 2-7, 1,000 split-stratified bootstrap replicates, seed 20261213).
Outputs: `output/pinn/sweep2/` (`sweep_report.txt`, `sweep2_report.txt`, CSV tables, `sweep2_zoom.png`,
`sweep2_robustness.png`). Everything below is exploratory. Success is at 1% unless stated otherwise.

**Correction (13 Dec 2026): L-BFGS successes between checks.** The Kaplan–Meier estimate counted a
success only when it fell exactly on the 100-step grid. Adam checks always do; L-BFGS checks can land a few
evaluations past it (e.g. at 1,401), and 129 of the 2,558 L-BFGS successes (5%, in 50 groups) were treated as
censored at their success time. `pinn.followup.km` now counts a success at the first grid point at or after it
(a run that succeeds at s succeeds within every budget ≥ s), and every analysis uses that one function. All
sweep outputs were regenerated; Adam results are unchanged.

**Correction (13 Dec 2026): the "a₂ = 2.5" Helmholtz runs solved a₂ = 2.** `pinn/pde.py` built the
Helmholtz problem with `int(a2)`, so the 45 hel_zoom runs labelled a₂ = 2.5 trained and were scored on
a₂ = 2. (A non-integer a₂ would not have worked anyway: sin(a₂πy) is not zero at y = ±1, so the
zero-boundary exact solution does not exist.) The analysis now pools them with the first sweep's a₂ = 2
runs (`EFFECTIVE` in `pinn/sweep2_analysis.py`), and `Helmholtz` now rejects a non-integer a₂. The
numbers below are from the corrected run.

### Predictions against results

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | Advection success by the cap ≥ 0.9, 0.8, 0.6, 0.6, 0.3, 0.2 at β = 22.5 … 35 | 1.00, 1.00, 1.00, 0.97, 0.96, 0.70 | held |
| 1 | Log median rises about linearly with β, doubling about every 5 | linear (R² 0.97, β = 5-35); doubles every 4.4 in β (slope 0.159 [0.142, 0.176] per unit β) | held (slightly faster growth) |
| 1 | Weibull shape above 1 and no restart advantage | at 1%: shape 2.3-2.8, no gain anywhere; at 2%, β = 35 has a k = 2 gain of +0.06 [0.02, 0.10] (see the rule check) | held at 1%; one exception at 2% |
| 2 | Reaction success ≥ 0.9, 0.8, 0.3 at ρ = 3.5, 4, 5; successes keep arriving after 60k | 1.00, 0.98, 0.96; by 60k only 0.84, 0.45, 0.04 | held |
| 2 | ρ = 6 replication (zoom cut at 60k, 10%): late-hazard ratio CI below 1 and k = 2 gain CI above 0 | ratio 0.34 [0.11, 0.71]; gain +0.11 [0.04, 0.18] at 54k (first sweep: 0.25 [0.00, 0.56], +0.12 [0.03, 0.20]) | **replicated** |
| 2 | (no prediction at 200k) | the stuck runs stay stuck: 57/90 by 200k, Weibull shape 0.73 [0.66, 0.83], k = 2 gain +0.22 [0.18, 0.25], k = 4 +0.31 [0.25, 0.37] | restarts win |
| 2 | rea_splits: the 10 point sets differ at 10% (log-rank p < 0.05) | p = 0.12 at 10%; p = 0.001 at 1% | failed at 10% |
| 3 | Helmholtz success by 100k ≥ 0.9 at a₂ = 2.5, ≥ 0.5 at a₂ = 3 | a₂ = 2.5 was never run (see the note below): 45/45 at a₂ = 2; 0.87 at a₂ = 3 | untested at 2.5; held at 3 |
| 4 | Every Part 2 group: shape above 1, no restart advantage (except perhaps decay N = 1,000) | at 1%: all hold (lowest shape 1.44 [1.28, 1.65], width 25). At 2-10%, **250 points** has a restart advantage (k = 2 +0.06 to +0.08) | held at 1%; failed for 250 points |
| 4 | Width 25 and depth 2 slower; the rest within 2× | depth 2: median ratio 1.77 [1.32, 2.34], success −0.16 [−0.24, −0.08]; width 25: ratio 0.89 [0.63, 1.20] but success −0.07 [−0.13, 0.00]; all others 1.0-1.5× | depth 2 held; width 25 not slower |
| 4 | lr 3e-4 slower (median ≥ 1.5×) | 1.4× slower at 5% and 10%, but **faster** at 1% (ratio 0.68 [0.49, 0.87]) | failed at 1% |
| 4 | lr 3e-3 reaches 2% sooner but holds 1% less often | sooner at 5-10% (ratio 0.8) but slower at 2% (1.37 [1.23, 1.73]); success at 1% 90/90, median 1.37× later | partly |
| 4 | Decay N = 5,000 succeeds at least as often | 90/90 | held |
| 4 | **Decay N = 1,000 freezes runs; restarts then win** | 90/90 succeed, median **0.69×** the baseline (faster), shape 1.89 [1.67, 2.36], no gain | **failed** |
| 4 | 250 points: memorisation and fewer successes; 4,000 points within 2× | held-out/training residual 6.1 (baseline 1.04); success 0.82 vs 0.98; 4,000 points ratio 1.05 | held |
| 4 | Resampling every update removes memorisation but raises the 1% error floor; every 1,000 close to baseline | ratio 0.97; 90/90 succeed (no higher floor); 1,000: ratio 1.00 | first part held, second failed |
| 4 | 10 point sets do not differ (rob_splits) | log-rank p = 0.13 | held (weak test) |
| 4 | float64 Adam within 2× | ratio 1.16 [0.86, 1.60] | held |
| 5 | L-BFGS switch after 100 or 300 Adam steps gives more stalled wrong solutions | 45/45 succeed at every switch point; earlier switches are faster (median 1,000 evaluations at 100 steps) | **failed** |
| 5 | Switch after 3,000: success about 2,000 evaluations later, similar success | 3,700 vs 1,900; 45/45 | held |
| 5 | β = 35 partial, β = 50 fails, ρ = 4 between ρ = 3 and 5 | 12/45, 0/45, 4/45 | held |
| 5 | float64 succeeds more often at β = 30 and 40, and stalls later | 49/60 vs 31/60 (Fisher p = 0.0009, Holm 0.003); 6/60 vs 0/60 (p = 0.027, Holm 0.055); float64 runs never stall (all run to the 20k cap) | held |

### What it means for the rule (plan item 5)

Of 260 groups with at least 10 events (Adam, and L-BFGS with stalls final), classified by the
pre-specified criteria:

| Hazard | Restart advantage | None |
|---|---|---|
| falling late (late-hazard ratio CI below 1) | 11 | 6 |
| rising (Weibull shape CI above 1, not falling late) | 1 | 225 |
| unclear | 16 | 1 |

- A restart advantage appears almost only where the hazard is not rising: 27 of the 28 groups with an
  advantage have a falling or unclear hazard, and 225 of the 226 rising groups have none.
- **One contradiction by the pre-specified criteria:** advection β = 35 at 2% (zoom). Shape 1.35
  [1.19, 1.70], late-hazard ratio 1.35 [0.00, 4.00], k = 2 gain +0.06 [0.02, 0.10] at 105k. *Post hoc
  inspection* of its life table: 81 of 90 runs succeed by 83k (hazard 0.61 and 0.74 per sixth of the
  cap), then the hazard drops to 0.25-0.33 for the 9 slow runs. The hazard rises and then falls, but the
  fall comes between the first and middle thirds, which the pre-specified late/middle ratio cannot see.
  The mathematics is not contradicted (a hazard that never falls cannot give a restart advantage); the
  classifier is too coarse.
- The same limitation explains most "unclear" groups. Of the 16 unclear groups with an advantage, 12
  (11 L-BFGS groups and 250 points at 10%) have an undefined ratio: all successes come in the first
  third, with no events in the middle or last third. The other four (reaction ρ = 6 at 10% in the zoom
  and in rea_splits, 250 points at 2%, float64 L-BFGS at β = 40 and 10%) have ratios with wide CIs. Example: float32 L-BFGS at β = 30 (1%): 31/60 succeed with a median of 4,200
  evaluations; the other 29 stop without success.
- **Float64 removes the L-BFGS stall but not the trap.** At β = 30 in float64, 49/60 succeed (median
  4,600 evaluations), none after the first third, and the 11 failures run the full 20,000 evaluations
  without success (late-hazard ratio 0.00). Two restarts beat one run: +0.14 [0.08, 0.20].
- **Memorisation creates a restart regime under Adam.** With 250 collocation points the held-out
  residual is 6× the training residual, and at 2-10% the hazard is flat or falling with a restart
  advantage of +0.06 to +0.08.
- **The rule's predictive test did not happen.** The fast decay (N = 1,000) did not freeze the runs;
  it made them faster (the lower noise floor helps reach 1%), so no falling-hazard regime was created.

**Post-hoc change to consider (not pre-specified).** Compare the late hazard with the *peak* hazard of
the six-bin life table instead of the middle third, or classify from the whole life table. Any such
criterion was chosen after seeing these data, so it must be labelled post hoc in Paper 1, and it should
be pre-specified for Paper 2.

### Other results

- **Zoom (item 2).** Median time doubles every 4.4 units of β (advection), every 0.83 units of ρ
  (reaction, ρ = 1-5) and every 0.49 units of a₂ (Helmholtz, a₂ = 1-3, 3 points, CI includes 0). The first success
  grows more slowly than the median.
- **Point sets (item 6).** rob_splits: p = 0.13, success by 30k ranges 0.44-1.00 across sets.
  rea_splits at 1%: p = 0.001, successes per set 0-6 of 9. At 10%: p = 0.12.
- **L-BFGS (item 7).** In float32 every run stops early (the line search stalls), including the ones that
  succeed; the useful count is "stalled without success" (β = 30: 29/60; β = 35: 33/45; β = 50: 45/45;
  ρ = 4: 41/45). float64 at ρ = 5 is 0/60, as in float32.
