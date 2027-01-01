# PINN difficulty sweep (exploratory, specified 11 Dec 2026)

Written before any sweep result was seen. The kernels were pushed to Kaggle on 11 Dec 2026, and this
file was written while they were queued or starting. Everything here is **exploratory**: it was
designed after the restart study, its two addenda and the L-BFGS follow-up were known.

## Why

The paper's rule is that one long run beats any split of the same budget whenever the cumulative
hazard of success is convex (the hazard never falls). So far that rule has been tested on one
advection setting (β = 20, Adam and Adam→L-BFGS) and one Burgers setting.

The sweep asks whether the pattern holds across difficulty and across PDE families, and where it
breaks:

1. How does the time a seed needs (the dead time and the median time to success) grow with
   difficulty?
2. Does the hazard keep rising everywhere, or is there a regime with "bad seeds", where success comes
   early or never (a falling hazard)? In such a regime restarts would win.
3. Does L-BFGS shrink the time scale at every difficulty, or only at moderate ones?

## Design

- **Runs:** long runs only, one per seed, with a constant learning rate. Because the first n updates
  of a run do not depend on its cap, every restart policy (k runs of B/k) is evaluated afterwards from
  the completion curve: F_k(B) = 1 − (1 − F(B/k))^k.
- **Shared settings:** network, sampling and evaluation as in `configs/pinn_study.json`: tanh MLP
  4×50, float32, Adam lr 1e-3, 3 point splits, checks every 100 updates.
- **Success:** relative L2 error ≤ 1% at 3 consecutive checks, as in the paper. Error trajectories
  are saved, so 2%, 5% and 10% are also analysed (wave and Helmholtz may never reach 1% with plain
  Adam).

| Stage | PDE | Difficulty values | Cap | Runs per value | Optimiser | Points |
|---|---|---|---|---|---|---|
| adv_adam | advection u_t + βu_x = 0 | β = 5, 7.5, 10, 12.5, 15, 17.5, 20, 25 | 60,000 | 90 | Adam | 1,000 |
| | | β = 30, 35, 40, 50 | 100,000 | 90 | Adam | 1,000 |
| rea_adam | reaction u_t = ρu(1−u) (Krishnapriyan et al. 2021) | ρ = 1, 2, 3, 4, 5, 6, 8 | 60,000 | 60 | Adam | 1,000 |
| wav_adam | wave u_tt = c²u_xx (Wang, Yu & Perdikaris 2022 at c = 2) | c = 0.5, 1, 1.5, 2 | 40,000 | 45 | Adam | 2,000 |
| hel_adam | Helmholtz Δu + u = q, u = sin(πx)sin(a₂πy) (Wang, Teng & Perdikaris 2021 at a₂ = 4) | a₂ = 1, 2, 3, 4 | 40,000 | 45 | Adam | 2,000 |
| adv_lbfgs_lo | advection | β = 10, 15, 25 | 20,000 evaluations | 60 | 1,000 Adam steps, then L-BFGS | 1,000 |
| adv_lbfgs_hi | advection | β = 30, 40 | 20,000 evaluations | 60 | as above | 1,000 |
| rea_lbfgs | reaction | ρ = 3, 5, 7 | 20,000 evaluations | 60 | as above | 1,000 |

- **Problem code:** in `pinn/pde.py`. Every problem has an exact solution, and the tests check that
  it gives zero residual and zero boundary loss (`tests/test_sweep.py`).
- **Wave:** the initial-velocity condition u_t(x, 0) = 0 is part of the boundary loss.
- **Helmholtz:** the problem is steady, so the second input is y; the "initial" line is y = −1.
- **L-BFGS settings:** as in `configs/pinn_lbfgs.json` (Rathore et al. 2024 settings, budgets in
  loss-and-gradient evaluations).
- **Seeds:** from 1,000,000 up, disjoint from every earlier stage (checked by
  `python -m pinn.sweep plan`).
- **Compute:**
  - two Kaggle GPU sessions (2 × T4 each): adv_adam with rea_adam, and wav_adam with hel_adam;
  - three Kaggle CPU sessions, one per L-BFGS stage.
  - A wall-clock guard stops starting new work after 10.5 h. Work is ordered so that the first split
    of every value finishes before any second split starts, so an early stop still covers every
    value. A run cut by the guard is censored at its last completed update.

## Analysis plan

For every stage, difficulty value and threshold:

1. **Completion curve and timing:** the Kaplan–Meier completion curve F(t), the first success time
   (dead time), and the median time to success.
2. **Hazard shape:** a Weibull fit with right censoring, giving the shape and a bootstrap 95% CI over
   runs. A shape above 1 means a rising hazard.
3. **Restart curves:** predicted policy success F_1, F_2 and F_4 at every budget on the evaluation
   grid. The restart advantage is max over B of F_2(B) − F_1(B) and of F_4(B) − F_1(B), with
   bootstrap CIs.
4. **Regime map:** these quantities against the difficulty parameter, one panel per family.

## Predictions (written before the results)

1. **Advection with Adam:**
   - The dead time grows steeply with β, roughly exponentially. For orientation, the 20-run explore
     data gave first successes at about 1,400 (β = 10), 7,000 (β = 15), 6,300 (β = 20) and
     18,900 (β = 25) updates.
   - Few or no runs succeed at β ≥ 40 within 100,000 updates.
   - Wherever at least 10 runs succeed, the Weibull shape is above 1, and one long run is at least as
     good as any split at every budget (F_1 ≥ F_2 ≥ F_4, allowing for sampling noise).
2. **Reaction with Adam:**
   - Easy for ρ ≤ 3. At ρ ≥ 5, runs sit at the trivial solution: after 2,000 updates the error was
     about 99% in a short local check.
   - If some seeds escape late, the hazard rises as for advection.
   - If escape is decided early, or not at all, by the seed, the hazard falls and restarts could win.
     This is the case most likely to break the rule, and we do not predict which happens.
3. **Wave and Helmholtz with Adam:**
   - Few runs reach 1% for wave (c ≥ 1) or for Helmholtz (a₂ ≥ 3). The short local check gave
     46–65% error for wave and 23–58% for Helmholtz a₂ = 4 after 2,000 updates.
   - At looser thresholds we expect the same rising hazard.
4. **L-BFGS:**
   - Time to success is several times shorter than with Adam at the same β, as at β = 20.
   - At the largest β and ρ, L-BFGS may converge confidently to a wrong solution. If so, those runs
     never succeed, which is a "trap". The paper's threats section says traps could favour restarts.

**What would contradict the paper's rule:** a stage and value with a Weibull shape CI wholly below
1, or with F_2(B) − F_1(B) > 0 at some budget with a bootstrap CI that excludes 0.

## Results (12 Dec 2026)

All 2,340 runs finished (`output/pinn/sweep/sweep_report.txt`, `sweep_summary.csv`, `sweep_regime_map.png`).
Single-run success by the cap at 1%:

| Family | Success by the cap |
|---|---|
| Advection, Adam | 90/90 for β ≤ 17.5; 88/90 at β = 20; 39/90 at β = 25 (60k); 38/90 at β = 30 and 8/90 at β = 35 (100k); 0/90 at β = 40 and 50 |
| Reaction, Adam | 60/60 for ρ ≤ 3; 27/60 at ρ = 4; 3/60 at ρ = 5; 1/60 at ρ = 6; 0/60 at ρ = 8 |
| Wave, Adam | 35/45 at c = 0.5; 0/45 for c ≥ 1 |
| Helmholtz, Adam | 45/45 for a₂ ≤ 2; 3/45 at a₂ = 3; 0/45 at a₂ = 4 |
| Advection, L-BFGS | 60/60 at β = 10, 15, 25; 31/60 at β = 30; 0/60 at β = 40 |
| Reaction, L-BFGS | 55/60 at ρ = 3; 0/60 at ρ = 5 and 7 |

Against the predictions:

1. **Advection with Adam: held.** First success grew steeply with β: 1,300 updates at β = 10, 5,800 at
   15, 4,100 at 20, 17,900 at 25 and 36,600 at 35. No run succeeded at β ≥ 40 by 100,000. Every group
   with at least 10 events had a Weibull shape CI above 1 and no restart advantage, at every threshold.
2. **Reaction with Adam: mostly held, with one exception.** Easy for ρ ≤ 3, hard from ρ = 5. The
   successes at ρ = 4 and 5 came late (first at 40,300 and 53,900), so those runs were slow, not stuck.
   The exception is **ρ = 6 at 10%**: successes between 12,400 and 54,100 updates, then a flat
   completion curve (0.40 at 27k, 0.52 at 54k), so two runs of 27k beat one run of 54k by 0.12 (CI
   0.04 to 0.20). The Weibull shape (1.38) hides this late fall. The point sets differed (16/20, 7/20,
   9/20). This was found after the fact; sweep 2 replicates it (docs/PINN_SWEEP2.md).
3. **Wave and Helmholtz with Adam: held.** Wave c ≥ 1 never reached 1% (or 5%); Helmholtz a₂ = 3 had 3/45.
   At looser thresholds the hazard rose, as predicted.
4. **L-BFGS: held, and the trap appeared.** Where L-BFGS succeeded, it did so within a few thousand
   evaluations (first success 2,000 at β = 25, against 17,900 Adam updates). At β = 30 and 40 and at
   ρ ≥ 5 most runs stalled at a wrong solution.
   - The pre-specified analysis censored a stalled run at its stall, as if it could still succeed. A
     stalled run has stopped for good, so it should count as a failure up to the cap. With that
     correction (added after seeing the results, reported next to the original), the trap groups have
     a **falling hazard and a large restart advantage**: advection β = 30 at 1%, Weibull shape 0.81
     (0.74–0.88), k = 2 advantage +0.25 (0.23–0.25), k = 4 +0.35 (0.26–0.43); reaction ρ = 3 at 1%,
     k = 2 +0.11 (0.03–0.18); reaction ρ = 5 at 5%, k = 2 +0.16 (0.09–0.22).
   - This matches the paper's rule in the other direction: where the hazard falls, restarts win.

**What this changes.** With Adam, the evidence is that failures are slow, apart from one post-hoc
reaction group. With L-BFGS, runs that fail are trapped, and splitting the budget helps. The choice
between continuing and restarting depends on the optimiser, and the hazard shape predicts it. Sweep 2
tests both with new seeds.
