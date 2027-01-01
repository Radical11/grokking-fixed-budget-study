# Adam → L-BFGS follow-up (second addendum)

Written on 10 Dec 2026, **before the grid was run**. Like the first addendum
([PINN_ADDENDUM.md](PINN_ADDENDUM.md)), this is an exploratory follow-up specified after the main
study's results were known. The text below the "Results" heading will be added after the runs;
nothing above it will be changed.

## Why

Common PINN practice adds an L-BFGS stage after Adam, and Rathore et al. (ICML 2024) report that
Adam followed by L-BFGS beats Adam alone on convection by a wide margin. Every run in the main study
and the first addendum used Adam only. The question: **does one long run still beat k shorter runs
at the same total cost when every run is Adam followed by L-BFGS?**

L-BFGS could change the answer in either direction. It might solve most seeds quickly, so that short
runs are enough and splitting costs nothing. Or it might converge fast to whatever basin Adam left a
run in, so that a seed that starts badly stays bad. That would give a falling success rate per unit
of compute, the one case in which the restart criterion says restarts help.

## Design

Everything not listed here is as in the main study: advection with β = 20, a tanh MLP of 4 × 50, the
same point sets and three splits, and success defined as relative L2 error ≤ 1% at 3 consecutive
checks.

- **Each run:** Adam (learning rate 1e-3, as in the main study) for 1,000 updates, then PyTorch's
  `torch.optim.LBFGS` until the run's budget is used up.
  - Settings follow Rathore et al.: learning rate 1, memory 100, strong Wolfe line search.
  - The switch after 1,000 Adam iterations is their earliest switch point, and the only one that fits
    inside our shortest runs.
  - float32, as in the main study.
- **Budget unit:** one evaluation of the training loss and its gradient.
  - One Adam update counts as one evaluation. So does every L-BFGS closure call, line-search trials
    included.
  - The last L-BFGS iteration of a run may overshoot the cap by at most 25 evaluations (one line
    search). The exact count is recorded. This slightly favours restarts, which is the
    conservative direction for our claim.
- **Tolerances are set to 0,** so L-BFGS never stops on its own.
  - If an iteration produces no descent direction, its memory is cleared once.
  - A second such iteration in a row ends the run as "stalled". The rest of its budget is counted as
    used.
- **Checks:** held-out error after the first L-BFGS iteration that reaches each multiple of 100
  evaluations, and at the end.
  - A run capped at n evaluations is exactly the start of the same run with a larger cap. This
    prefix property is tested in `tests/test_lbfgs.py`.
- **Pilot (calibration):** 30 runs (10 per split, seeds 900000–900029) to 20,000 evaluations, run on
  a local CPU on 10 Dec. They are used only to choose the budget and to write the predictions below,
  and are not part of any test.
- **Grid:** budget B split into k ∈ {1, 2, 4} runs, 30 attempts × 3 splits, seeds from 910000.
  - It runs on Kaggle CPUs, because PyTorch's L-BFGS trains one network at a time.
  - Code and config hashes are recorded in `lbfgs/protocol/lbfgs.json` when the grid starts.

### Budget rule

This rule was written while the pilot was running and before any of its output had been looked at.

- **Default:** B = 20,000, the main study's validation budget, so the result is directly comparable
  with 44/90 vs 20/90 vs 0/90.
- **If the pilot is at ceiling:** if more than 90% of pilot runs succeed by 5,000 evaluations (the
  length of a k = 4 run at B = 20,000), the comparison at 20,000 cannot tell the policies apart.
  B is then the largest of 12,000 and 8,000 for which the pilot's success by B/4 is at most 90%,
  and 8,000 if neither is.

### Tests

These are the same as for the first addendum:
- per split, a two-sided Fisher exact test of k = 2 vs k = 1 and of k = 4 vs k = 1 (6 tests, Holm);
- pooled risk differences with bootstrap 95% CIs;
- deployable error: the run kept by lowest final held-out residual.

## Pilot and predictions

Written on 10 Dec 2026, after the pilot and before the grid was pushed to Kaggle.

### Pilot results

The pilot used 30 runs on a local CPU, `lbfgs/pilot_report.json`.

- **All 30 runs succeeded**, at 1,700 to 2,900 evaluations: 700 to 1,900 L-BFGS evaluations after
  the 1,000 Adam updates.
- **No run relapsed or went non-finite.**
- **Every run then converged to the limit of float32.** Training loss was about 1e-6 and final
  error 0.12–0.39% (median 0.22%).
  - After that, L-BFGS found no descent direction and the run ended as "stalled", at 1,900 to
    3,800 evaluations.
  - The stall is convergence, not failure.
- **The success-time distribution is very narrow:**

  | evaluations | 1,600 | 1,700 | 1,800 | 1,900 | 2,000 | 2,200 | 2,500 | 3,000 |
  |---|---|---|---|---|---|---|---|---|
  | share succeeded | 0 | 0.10 | 0.30 | 0.53 | 0.73 | 0.83 | 0.97 | 1.00 |

  - The hazard is zero until about 1,700 and then rises steeply, so there are no bad seeds.
  - By the restart criterion, one run should never do worse than a split.
  - Splitting should cost nothing once each run is longer than about 3,000 evaluations, and
    should hurt sharply when runs are shorter than about 2,000.

### Budget

- **The budget rule gives B = 8,000.** All 30 pilot runs had succeeded by 5,000; at 12,000 the
  share by B/4 = 3,000 is 1.00, and at 8,000 the share by B/4 = 2,000 is 0.73.
- **A second budget, B = 7,200, was added after looking at the pilot.** It is labelled as such:
  it puts k = 4 runs (1,800 evaluations) in the middle of the pilot's success window. So it tests
  a quantitative prediction rather than a ceiling.
- The two budgets run as separate Kaggle kernels, with Holm adjustment over all 12 L-BFGS tests.
- `pinn/lbfgs.py` was edited after the pilot only to add the second stage. The training code is
  unchanged.

### Predictions

The predictions come from the pilot's success curve F using the prefix property:
P(attempt success) = 1 − (1 − F(B/k))^k. Intervals are 95% bootstrap intervals over pilot runs.
Deployable error is simulated by drawing k pilot runs and keeping the one with the lowest held-out
residual at B/k.

| B | k | run length | P(success) | median deployable error |
|---|---|---|---|---|
| 8,000 | 1 | 8,000 | 1.00 [1.00, 1.00] | 0.22% |
| 8,000 | 2 | 4,000 | 1.00 [1.00, 1.00] | 0.18% |
| 8,000 | 4 | 2,000 | 0.995 [0.965, 1.00] | 0.23% |
| 7,200 | 1 | 7,200 | 1.00 [1.00, 1.00] | 0.22% |
| 7,200 | 2 | 3,600 | 1.00 [1.00, 1.00] | 0.20% |
| 7,200 | 4 | 1,800 | 0.76 [0.44, 0.92] | 0.26% |

In words:

1. **At B = 8,000, splitting is harmless:** all three policies succeed in about 100% of attempts,
   and no Fisher test is significant.
   - Once runs converge, two runs give the same or slightly lower deployable error than one,
     because the better of two is kept.
   - So the pre-specified claim "one run is never worse" is about success probability. It is not
     a claim that one run gives lower error once every run has converged.
2. **At B = 7,200, k = 4 drops to about 0.76,** with the interval above, while k = 1 and k = 2
   stay at 1.00.
   - Pooled, k = 4 vs k = 1 should be clearly negative.
   - Per split (30 attempts each), the Fisher test of k = 4 is likely, but not certain, to be
     significant.
3. **The ordering k = 1 ≥ k = 2 ≥ k = 4 in success probability holds at both budgets,** allowing
   ties at 1.00.
4. **Overall:** L-BFGS does not overturn the main result. It shrinks the run length a seed needs
   from tens of thousands of updates to about 3,000 evaluations. Restarts become harmless above
   that and fail below it.

These predictions are contradicted if:
- k = 4 at B = 8,000 succeeds in fewer than 0.90 of attempts;
- k = 4 at B = 7,200 falls outside 0.44–0.92;
- k = 2 or k = 4 has a higher success rate than k = 1 at either budget beyond what chance allows.

## Results (added 10 Dec 2026, after the runs)

Both grids ran on Kaggle, on 4 CPU cores each, in parallel: about 2.0 h for B = 8,000 and 1.6 h
for B = 7,200. All 1,260 runs completed. The code and config hashes recorded on Kaggle match the
repository. The analysis is in `output/pinn/followup/followup_report.txt`, `lbfgs_success.csv`,
`lbfgs_tests.csv` and `deployable_error_lbfgs.csv`.

| B | k | successes | predicted | median deployable error (predicted) |
|---|---|---|---|---|
| 8,000 | 1 | 90/90 | 1.00 | 0.22% (0.22%) |
| 8,000 | 2 | 90/90 | 1.00 | 0.19% (0.18%) |
| 8,000 | 4 | 89/90 (0.99) | 0.995 [0.965, 1.00] | 0.27% (0.23%) |
| 7,200 | 1 | 90/90 | 1.00 | 0.22% (0.22%) |
| 7,200 | 2 | 90/90 | 1.00 | 0.21% (0.20%) |
| 7,200 | 4 | 72/90 (0.80) | 0.76 [0.44, 0.92] | 0.36% (0.26%) |

**Against the predictions:**

1. **B = 8,000, splitting harmless:** held. 90/90, 90/90 and 89/90, and no test was significant
   (all p_Holm = 1).
   - The better of two converged runs gave a slightly lower deployable error than one run: 0.19%
     against 0.22%, difference CI −0.05 to 0.00 points.
   - Four runs of 2,000 gave 0.27%, a difference of +0.06 points (CI +0.03 to +0.09).
2. **B = 7,200, k = 4 about 0.76:** held. Observed 72/90 = 0.80, inside 0.44–0.92.
   - Pooled risk difference −0.20 (CI −0.28 to −0.12).
   - Per split: 24/30, 21/30 and 27/30. Only split 2 was significant after Holm (p_Holm = 0.023;
     split 1 0.26, split 3 1.0), matching "likely, not certain".
   - Deployable error was worse than predicted: 0.36% against 0.26%, a difference of +0.14 points
     (CI +0.10 to +0.21).
3. **Ordering k = 1 ≥ k = 2 ≥ k = 4:** held at both budgets.
4. **None of the stated contradictions occurred.**

**Run level:**
- Of the 540 runs of at least 3,600 evaluations, 539 succeeded, between 1,600 and 3,400
  evaluations (median 1,900). Runs of 2,000 succeeded 276/360 (0.77; pilot 0.73). Runs of 1,800
  succeeded 127/360 (0.35; pilot 0.30).
- No run relapsed or went non-finite.
- 530 of the 540 runs of 3,600 or more evaluations stopped early after converging: 2 memory
  resets, then a stall. The largest overshoot of a cap was 4 evaluations.
