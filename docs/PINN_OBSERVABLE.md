# Observable success: can the restart rule be used without the exact solution?

Written 14 Dec 2026, before any result of this analysis was computed. All runs already exist, and their
true-error results are known, so this is a post hoc analysis of existing data, planned before it is run.

## Why

Every result so far defines success by the relative L² error against the exact solution, which a
practitioner solving a new problem does not have. The recipe in the paper (estimate the completion curve
from a pilot, choose the number of restarts) therefore cannot be followed as written. This analysis asks
whether the same recipe, driven by a quantity the practitioner can compute, still picks a policy that is
good for true success.

## Definitions

- **Observable loss** at a check: held-out PDE residual + initial-condition loss + boundary loss, the three
  logged trace columns `test_residual + initial_loss + boundary_loss`. The held-out residual is evaluated on
  points the network never trained on, so a network that memorises its collocation points does not look
  converged; the initial and boundary terms rule out the trivial solution, which satisfies the PDE.
- **Observable success at τ**: observable loss ≤ τ at 3 consecutive checks, the same rule as for the error.
  τ ∈ {1e-3, 1e-4, 1e-5}. The grid is fixed from the definition (mean squared errors of a solution of
  order 1), not from the data; a practitioner would pick one tolerance without knowing which error it
  corresponds to, so every τ is paired with every error threshold.
- **True success at e**: unchanged (relative L² ≤ e at 3 consecutive checks), e ∈ {1%, 2%, 5%, 10%}.
- Runs, groups, caps and the L-BFGS stall convention (stalls count as failures up to the cap) are those of
  the rule check in the second-sweep analysis. Runs without the loss columns (none expected) are dropped
  and counted.

## Questions, hypotheses and analyses

**A1. How well does observable success track true success?** (descriptive) For every group and pair (τ, e):
the share of runs observably successful by the cap that are truly successful by the cap (precision), and the
share of truly successful runs that are observably successful (recall).

**A2. Does the rule hold for observable success?** Classify each (group, τ) with at least 10 observable
successes by the same criteria as before (falling late: late-hazard ratio CI below 1; rising: Weibull shape
CI above 1 and not falling; otherwise unclear) and test for an observable restart advantage (bootstrap lower
bound of max_B [F_k − F_1] above 0 for k = 2 or 4).
- H2: as for true success, restart advantages appear almost only where the hazard is not rising: at most 5%
  of rising (group, τ) cases have an advantage.

**A3. Does a pilot on observable success choose well for true success?** (primary) For every group of 45 or
more runs and every (τ, e): draw 300 pilots of 30 runs (10 per point set; groups with more sets as in the
pilot check), choose k ∈ {1, 2, 4} maximising the observable F_k at the group's cap (ties to k = 1), and
score that choice by true success at e over all runs of the group, at the same budget. Report, as in the
existing pilot check: the share of draws that pick the k that is best for true success, the mean regret,
the number of cases with 90th-percentile regret above 0.05, the worst regret, and the loss of always
choosing k = 1. Also report the choice made from all runs' observable curve (no pilot noise), and compare
with the pilot that uses true success (the existing check).
- H3 (primary): over all (group, τ, e) cases the observable pilot picks the truly best k in at least 85% of
  draws with a mean regret of at most 0.02; and in the cases where restarting is truly best, its mean regret
  is below the mean loss of always running once.

**A4. Out of sample.** Repeat A3 with the pilot drawn from one group and the choice scored on an independent
group with the same settings (the 11 pairs of the out-of-sample pilot check), at the shorter cap.

## What we do with the answer

- If H3 holds, the paper states the recipe with the observable criterion and reports A1–A4.
- If it fails, the paper says plainly that the recipe needs a reference solution or a validated proxy, and
  reports where the observable criterion misleads (from A1 and A3).
- Either way the results are labelled post hoc in the paper.

## Results (14 Dec 2026; `python -m pinn.observable`, output in `output/pinn/sweep2/observable*`)

- **A1.** Pooled over all runs, a small observable loss usually meant a small error with Adam (precision at
  1%: 0.86–0.95 across τ), less often with L-BFGS (0.69–0.75). The relation depends on the PDE: for advection
  precision was about 1; for reaction at ρ = 5–6 only 0.61; for L-BFGS on reaction ρ = 5 it was 0 (loss small,
  error above 1% in every run). Helmholtz and wave rarely reached the tolerances (recall 0.20).
- **A2. H2 held.** 181 (group, τ) cases; 2 of 147 rising cases had a restart advantage (1.4%); 27 of the 29
  cases with an advantage were not rising.
- **A3. H3 failed (narrowly).** 831 cases: picks truly best 0.88 (bar 0.85), mean regret 0.0203 (bar 0.02),
  where restarting is truly best 0.058 against 0.121 for always k = 1. Always running once had a mean regret
  of 0.0196, so the observable pilot was no better on average.
- **A4. H3 failed out of sample.** 261 cases: picks truly best 0.73, mean regret 0.066 against 0.011 for always
  k = 1; where restarting is truly best 0.148 against 0.075.
- **Where it fails.** By family (in sample, pilot regret vs always k = 1): advection Adam 0.003 vs 0.002,
  advection L-BFGS 0.011 vs 0.060, reaction Adam 0.083 vs 0.020 (out of sample 0.144 vs 0.024), reaction
  L-BFGS 0.037 vs 0.091, Helmholtz/wave 0 vs 0. The loss under-reports the error for reaction, consistent
  with its instability (perturbations grow at up to rate ρ where u < 1/2).
- **Decision taken (as planned for a failure):** the paper says that the recipe needs a success criterion that
  tracks the error on the problem at hand, and reports where a loss tolerance misleads.

## Addendum: relative tolerance (planned 14 Dec 2026, after the results above, before this was run)

A referee could say a fixed absolute tolerance is a strawman, since loss scales differ by orders of magnitude
across problems (the Helmholtz forcing, the advection speed). The planned alternative a practitioner would
use: a run succeeds observably when its observable loss has fallen by a factor 1/r from its value at
initialisation, L(t) <= r L(0), at 3 consecutive checks, with r in {1e-3, 1e-4, 1e-5}. Everything else (groups,
pilots, budgets, scoring on true success, out-of-sample pairs, pass criteria of H3) is unchanged; the rule
check A2 is not repeated. Output files carry the suffix `_rel`.

### Addendum results (14 Dec 2026; `python -m pinn.observable --mode relative`, output `observable*_rel*`)

H3 failed again, by more: in sample the relative-tolerance pilot picked the truly best k in 0.84 of draws with
mean regret 0.029 (always k = 1: 0.020); out of sample 0.67 and 0.075 (always k = 1: 0.011). Reaction with Adam
still misled (0.087 in sample, 0.152 out of sample), and advection with Adam got worse (0.018 against 0.003
with the absolute tolerance). The failure is not about the scale of the tolerance but about the link between
loss and error, so the paper's conclusion is unchanged.
