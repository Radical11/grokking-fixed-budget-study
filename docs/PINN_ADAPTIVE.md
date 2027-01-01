# Self-adaptive loss weights on two equations (specified 31 Dec 2026)

**Status: draft protocol. No run listed here has been started.** The team should check the predictions,
change any it disagrees with, and commit this file with the code before starting the runs. After that
commit only the "Results" section may be added to; any other change is dated and explained.

Settings: `configs/pinn_adaptive.json`. Training: `pinn/ensemble.py`, `pinn/sweep.py`. Analysis:
`pinn/adaptive_analysis.py`. Tests: `tests/test_adaptive.py`. Data: `$PINN_DATA/adaptive`.

## Why

A review of the course proposal asked whether the restart rule survives a stronger, current training
setup. Under Adam, width, depth, learning rate, point count and precision were varied before only on
advection β = 20. L-BFGS, also in float64, was tried on other settings. Every earlier run weighted the loss
terms equally.

## Questions

1. With self-adaptive weights, does one long run still beat two restarts on advection β = 30?
2. With self-adaptive weights, do two restarts still beat one long run on reaction ρ = 6?
3. Does the hazard class change, and does the best policy change with it?
4. Does a 30-run pilot still pick a good policy, and can a pilot of the old setup be reused?

The formula for F_k holds for any setup, so it is not being tested. What can fail is the answer it gave
before (questions 1 to 3) and the practical recipe (question 4).

The two settings were chosen because equal weighting favoured different policies on them. Second sweep, 90
runs each, 200,000 updates, each point set's own curve averaged over the three sets:

| Setting | Error threshold | F(100k) | One run of 200k | Two runs of 100k | Difference |
|---|---|---|---|---|---|
| **Advection β = 30** | **1%** | 0.36 | 0.97 | 0.58 | **−0.39** |
| Advection β = 30 | 2, 5 and 10% | 1.00 | 1.00 | 1.00 | 0.00 |
| Reaction ρ = 6 | 1% | 0.23 | 0.48 | 0.40 | −0.08 (undecided) |
| Reaction ρ = 6 | 2% | 0.44 | 0.58 | 0.68 | +0.10 (undecided) |
| Reaction ρ = 6 | 5% | 0.54 | 0.63 | 0.78 | +0.15 |
| **Reaction ρ = 6** | **10%** | 0.59 | 0.63 | 0.83 | **+0.19** |

The contrast is tested in the two bold rows. They use different thresholds, chosen because each policy's
advantage was largest there, and **no single threshold shows opposite winners**. Every conclusion therefore
holds "at this threshold and budget", and the results at all four thresholds are reported beside it.

## Method being tested

Self-adaptive weights of McClenny and Braga-Neto (J. Comput. Phys. 474, 2023, 111722; arXiv:2009.04544).
Every collocation, initial and boundary point of each run has its own weight λ. The network minimises, and
the weights maximise, mean(λ_r² r²) + mean(λ_0² e_0²) + mean(λ_b² e_b²), from the same gradient evaluation.

| Choice | Value | Source |
|---|---|---|
| Mask λ², averaged over points | as shown | authors' released code (Allen-Cahn, Burgers, Helmholtz scripts) |
| Boundary weights | trained like the others | the paper's general loss. Its advection example and the scripts fix them at 1; see below |
| Weight learning rate, primary | 0.1 | the paper's advection example, whose network rate is 1e-3, as here |
| Weight learning rate, secondary | 0.005 | the paper's general advice on settings |
| Starting value of λ | 1 | the paper's wave example. The first update then equals equal weighting |
| Optimiser of λ | Adam, betas (0.9, 0.999), eps 1e-7 | Adam as in the paper. Betas as for our network (the authors' scripts differ: β₁ 0.9 or 0.99). Eps is the TensorFlow default, which the scripts leave unchanged |

Both rates come from the paper, both are run in full, and neither was tuned on our problems. This is one
modern method, not a tuned state of the art.

**Why the boundary weights are trained.** The first draft fixed them at 1. A review of the code and a short
development check (below) showed that this handicaps the method here. In the paper's example the boundary
hardly matters. In ours the initial line determines only about 10% of the domain at β = 30, and the periodic
condition determines the rest. The other weights only grow, so a boundary term fixed at 1 lost its share of
the gradient. This was changed before any study run.

**Prefix property.** λ depends only on a run's own past updates, not on its cap. A run of 100,000 is
therefore still an exact prefix of a run of 200,000 (tested), and long runs evaluate every restart policy.
A restarted run also restarts its weights at 1.

**Success** is judged on the same unweighted relative L2 error as before, so all arms share one criterion.

## Design

| Arm | Advection β = 30 | Reaction ρ = 6 | Seeds from |
|---|---|---|---|
| Control: equal weights | 90 runs | 90 runs | 3,000,000 and 3,010,000 |
| Self-adaptive, rate 0.1 (primary) | 90 | 90 | 3,020,000 and 3,030,000 |
| Self-adaptive, rate 0.005 (secondary) | 90 | 90 | the same ranges |

- 540 runs of 200,000 updates, 30 per arm on each of the study's three point sets (20261204 to 20261206).
- All seeds are new. Everything else is as in the second sweep: 4×50 tanh network, Adam at 1e-3, float32,
  1,000 collocation points, checks every 100 updates.
- The control is repeated so that all arms run on the same software, and it retests on new seeds the
  reaction result, which was not predicted at 200,000 updates.
- **Compute:** 18 batches. At the second sweep's speed (about 2,430 s per batch on a T4) this is about 12
  GPU-hours, or 6 hours on a Kaggle T4 ×2 session, before any slowdown from the weights. The kernel refuses
  to start with fewer than two GPUs, and starts no new work after 10.5 hours.
- **If batches are left unfinished,** a new session cannot continue them. Rebuild the kernel with `--stages`
  set to the unfinished stages; they are retrained from the start with the same seeds, and the collector
  keeps every batch that is already complete.

## Analysis plan

F is the completion curve and F_k(B) = 1 − (1 − F(B/k))^k. F_k is computed for each point set and then
averaged over the three sets, because runs are independent only given their point set. A pooled curve would
overstate restarts whenever the sets differ. The pooled value is reported beside it. Inference is about these
three point sets, not about new ones.

**Confirmatory (4 contrasts).** D = F_2(200,000) − F_1(200,000), for the control and the primary arm, at 1%
error for advection and 10% for reaction. The test is a likelihood-ratio test on each point set's counts of
runs that succeed by 100,000, by 200,000, or not at all, at level 0.0125 (Bonferroni over 4). The 98.75%
interval inverts the same test. Outcome, first match counts:

| Result | Outcome |
|---|---|
| F(100k) and F(200k) both ≥ 0.95 | tie at the ceiling |
| both ≤ 0.05 | tie at the floor |
| interval wholly above 0 | restarts win |
| interval wholly below 0 | one run wins |
| otherwise | undecided |

An arm is analysed only when all 90 of its runs are finished. A run that becomes non-finite before it
meets the success criterion counts as a failure. A later non-finite value or a later rise in error does not
undo a success; both are counted and reported.

*Why not a bootstrap.* The first draft used one. When nearly every run succeeds by 200,000 it wrongly said
"one run wins" in up to about 40% of simulated cases with no difference. In 11 simulated settings with no
difference (1,500 cases each), the likelihood-ratio test was wrong in 0.1 to 2.3%, against a nominal 1.25%.

*Power* (700 simulated cases each, equal point sets) depends on the success levels as well as on D:

| True D | Power, with (F(100k), F(200k)) in brackets |
|---|---|
| As in the two bold rows above | about 1.0 for both |
| +0.15 | 0.92 (0.60, 0.69); 0.77 (0.35, 0.43) |
| −0.15 | 0.87 (0.50, 0.90); 0.72 (0.40, 0.79) |
| +0.10 | 0.65 (0.70, 0.81); 0.43 (0.60, 0.74); 0.28 (0.35, 0.48) |
| −0.10 | 0.45 (0.50, 0.85); 0.34 (0.40, 0.74); 0.29 (0.30, 0.61) |
| ±0.05 | about 0.1 |

A difference of 0.10 or less will probably come out as undecided, and "undecided" is not evidence that the
policies are equal.

**Exploratory (95% intervals, no adjustment).**
1. For every arm at 1, 2, 5 and 10%: hazard class (rising, falling late, unclear) and restart advantage by
   the second sweep's criteria, with six-bin life tables, and D with its 95% likelihood-ratio interval.
   Known weaknesses of the old criteria: (a) when every success comes in the first third, the late-hazard
   ratio is undefined and the class rests on the Weibull shape; (b) a hazard that falls between the first and
   middle thirds can still be called rising; (c) "restart advantage" takes the best budget, so it is often
   flagged by chance when the hazard rises only slowly. Only D is therefore used against the diagnosis.
2. Self-adaptive minus control: success by 100,000 and 200,000, ratio of median times, change in D for
   k = 2 and k = 4 (2,000 bootstrap replicates).
3. Pilots of 30 runs, 300 per case, choosing k from 1, 2 and 4 at 200,000, always scored on runs outside the
   pilot: on the arm's other 60 runs, on the other two point sets, and, for a pilot of the control, on the
   self-adaptive arm. Each loss is compared with that of always using one run.
4. The second sweep's runs as a further comparison; final errors, non-finite runs, sizes of the weights.

## What each result would mean (fixed in advance)

The verdicts are read separately for each equation, first match counts:

| Control | Primary arm | Conclusion for this equation, threshold and budget |
|---|---|---|
| any | tie at the floor | The setup fails here; nothing is learned about restarts |
| any | tie at the ceiling | With the weights, one run and two restarts both nearly always succeed; more, shorter runs may not |
| one policy wins | the same policy wins | The better of the two policies is the same with and without the weights |
| one policy wins | the other policy wins | The better of the two policies changes with the weights, so a pilot must be repeated after changing the setup |
| anything else | | No conclusion about the effect of the weights |

- The table compares **one run of 200,000 with two of 100,000 only**. Four runs of 50,000 are not tested; their
  success is printed beside each conclusion.
- **"Fewer runs that never succeed"** is claimed only if the 95% interval for self-adaptive minus control in
  F(200k) lies above 0. "One run wins" alone does not show it: slower successes give the same verdict.
- **"Stronger"** is claimed for an equation only if, at the bold threshold, that interval lies above 0 or the
  95% interval for the ratio of median times lies below 1, and neither measure is significantly worse. The
  ratio is not used when more than 2.5% of bootstrap replicates have no median in either arm. If the rule is
  not met, the paper must call this a different setup, not a stronger one.
- **Against the diagnosis:** a self-adaptive group classed as rising in which D is above 0 (95% interval).
- **If the control does not reproduce** the second sweep's direction, that is reported first.

## Predictions

Written before any self-adaptive training was seen, and not changed since. The method (boundary weights) and
the test were changed afterwards, as described above and below. The development checks have been seen, so the
team should confirm or change these predictions before committing them.

1. Control: one run wins on advection and restarts win on reaction.
2. Advection, primary arm: rising hazard, and one run wins or both policies tie at the ceiling.
3. Reaction, primary arm: success by 200,000 is higher than the control's, because weighting the initial
   points works against the trivial solution. We do not predict which policy wins.
4. The hazard class and the restart advantage agree in every self-adaptive group: no rising hazard comes
   with a restart advantage. (Judged by D at 200,000, as stated above.)
5. The 0.005 arm lies between the control and the primary arm in median time. Confidence is low.

## Limits known in advance

- Two settings, one network and one optimiser. This does not establish the rule for modern PINNs generally.
- The weights start at 1 rather than at random values, and we skip the paper's final L-BFGS stage.
- The network's learning rate is 1e-3, as in the paper's advection example, but that example uses four layers
  of 400 units and ours has 50. The paper's general advice leans towards smaller network rates.
- The settings were picked for their earlier behaviour, so they are not a random sample of problems.
- The paper trains for about 10,000 Adam updates in its advection example. With Adam the weights can keep
  growing over 200,000, which may help or harm; their size is logged every 1,000 updates.

## How to run

```powershell
$env:PINN_DATA = "G:/My Drive/pinn_study_data"
$env:PINN_SWEEP_CONFIG = "configs/pinn_adaptive.json"; .venv\Scripts\python.exe -m pinn.sweep plan
.venv\Scripts\python.exe scripts\build_kaggle_kernel.py --user <kaggle-user> --module adaptive
.venv\Scripts\kaggle.exe kernels push -p output\pinn\kaggle_kernel_adaptive
.venv\Scripts\python.exe scripts\collect_sweep.py --user <kaggle-user> --sweep adaptive
```

## Development checks before this protocol was fixed

All on 31 Dec 2026, on a CPU, after the predictions were written: 3 runs per case, seeds 900100 to 900102, on
a point set the study does not use (20269999). These runs are not study data.

**Check 1: boundary weights fixed at 1 (first draft), 4,000 updates.** On advection the self-adaptive runs had
larger errors (0.84 to 0.95) than equal weighting (0.78 to 0.85), and at rate 0.1 the boundary term had less
than 0.01% of the other terms' gradient. This check and the code review led to the trained boundary weights.

**Check 2: boundary weights trained (this protocol).** Relative error of the three runs:

| Case | 4,000 updates | 20,000 updates |
|---|---|---|
| Advection, equal weights | 0.85, 0.83, 0.78 | 0.019, 0.071, 0.021 |
| Advection, rate 0.1 | 0.072, 0.077, 0.036 | 0.022, 0.024, 0.018 |
| Advection, rate 0.005 | 0.70, 0.11, 0.08 | not run |
| Reaction, equal weights (from check 1) | 1.00, 1.00, 1.00 | not run |
| Reaction, rate 0.1 | 0.12, 0.98, 0.97 | not run |
| Reaction, rate 0.005 | 0.95, 0.98, 0.98 | not run |

- On advection at rate 0.1 the error falls much earlier than with equal weights, but by 20,000 updates the two
  are close and no run had an error of 1% at that point. Whether the weights help at 1% is open.
- The weights keep growing (means of 730 to 1,020 at 20,000 updates for advection, rate 0.1). No run became
  non-finite. Behaviour beyond 20,000 updates has not been seen.
- The weights changed the training speed by less than 10% on this CPU; the cost on a GPU was not measured.

No rate, threshold, seed, budget or prediction was changed because of these checks.

## Results

(empty until the runs are finished)
