# Prospective protocol: PINN fixed-budget restart study (pinn-v1.0)

Written on 4 December 2026, before any study run. Target: poster at the 1st National Conference on CFD, NIT Goa (23–24 December 2026). This is a committed, pre-specified protocol, not an external registration. Code: `pinn/`; settings: `configs/pinn_study.json`.

## Question

With the same total number of optimizer updates, is one long physics-informed neural network (PINN) run more likely to reach an accurate solution than 2 or 4 independent shorter runs? The grokking study in this repository found that one long run won for modular addition. PINN failures are often seed-dependent "stuck" runs, so the answer may differ.

Secondary questions:
- GPU timing: how much wall-clock does it cost to train k independent runs as one vectorised ensemble, compared with one run?
- Delayed generalisation ("grokking"): do PINNs reach low training loss long before low solution error, and does weight decay change that?

## Problem and model (fixed)

- PDE: 1D advection u_t + βu_x = 0, x ∈ [0, 2π], t ∈ [0, 1], u(x, 0) = sin x, periodic in x. Exact solution sin(x − βt).
- Loss: mean squared PDE residual + initial-condition error + periodic-boundary mismatch, equal weights.
- Points per split seed: 1,000 uniform collocation points, 256 initial points, 256 boundary times, 2,000 held-out residual points. Fixed per split, shared by all runs of that split, independent of init seeds.
- Network: tanh MLP, 4 hidden layers × 50 units, inputs scaled to [−1, 1], Xavier-normal weights from each run's own seed, zero biases.
- Optimizer: Adam (AdamW with weight decay 0), learning rate 1e-3, betas (0.9, 0.999), full batch, float32, TF32 off, deterministic algorithms requested.
- Evaluation every 100 updates on a 129 × 51 space–time grid against the exact solution.
- Every run trains to its full assigned cap, even after success.

## Outcomes

- Primary event (success): relative L2 error ≤ 0.01 on 3 consecutive evaluations. Recorded at the third check. Step 0 never counts. A failed or non-finite check resets the streak.
- Fit event (for the grokking panel only): total training loss ≤ 1e-3 on 3 consecutive evaluations.
- Delay = success time − fit time, when both occur.
- Attempt success: at least one of the attempt's k runs has a success event within its own cap.
- Relapse (descriptive): error rises above 0.01 after a success event.

## Phases (in this order)

1. **Explore** (choose β): β ∈ {10, 15, 20, 25, 30}, 20 runs each on split 1 (seed 20261204), cap 20,000 updates, seeds from 300000.
2. **Choose** (rule fixed now, implemented in `pinn.study.choose`): take the largest β whose explore success fraction by 20,000 updates is ≥ 0.4. If none qualifies, take the smallest β and report it. Budgets are B ∈ {10,000, 20,000} (half the cap and the cap). The choice is saved to `data/pinn/chosen.json` and not changed afterwards.
3. **Calibrate**: 30 runs per split × 3 splits (20261204, 20261205, 20261206) at the chosen β, cap 20,000, seeds from 400000.
4. **Freeze**: before any validation run, freeze the calibration trace hashes and predicted attempt success 1 − (1 − F(B/k))^k per split, budget and k, where F is the calibration completion curve with unfinished runs kept in the denominator.
5. **Validate**: for each split, B ∈ {10,000, 20,000} and k ∈ {1, 2, 4}, 30 independent attempts of k fresh runs at B/k updates each (540 attempts, 1,260 runs, seeds from 500000).
6. **Grok sweep**: at the chosen β on split 1, collocation count ∈ {100, 1,000} × weight decay ∈ {0, 1e-4, 1e-2, 1e-1}, 10 runs each, cap 40,000, seeds from 600000.
7. **Benchmark**: throughput of one vectorised ensemble of E ∈ {1, 2, 4, …, 256} runs, 200 timed updates after 10 warm-up updates, on the same GPU as the study.

The runs of a batch differ only in init seed. Batching is an implementation detail: a run's result does not depend on which batch it is in (tested in `tests/test_pinn.py`). Each stage records config and code hashes when it starts; resuming under changed code needs `--allow-change` and is logged.

## Analysis specified before validation

Same structure as the grokking paper-v2 analysis (`analysis/paper_v2.R`), implemented in Python (`pinn/analysis.py`) because R is not installed on the study machine:

- Exact Clopper–Pearson 95% intervals for every observed proportion.
- **Primary tests:** k = 2 vs k = 1 and k = 4 vs k = 1 within each split × budget: 12 two-sided Fisher exact tests, Holm-adjusted together. All-identical tables are reported with p = 1.
- Prediction check: frozen prediction minus observed success, with bootstrap intervals (5,000 resamples, seed 20261204) resampling calibration runs and validation attempts independently.
- Risk differences (restart − one run) with bootstrap intervals; pointwise, not simultaneous.
- Threshold sensitivity (secondary, descriptive, no tests): attempt success re-derived from saved traces at relative L2 thresholds 0.005, 0.01, 0.02 and 0.05. Added after a CPU pilot (6 seeds per β, seeds 900000+, not part of the study) showed many β = 20–25 runs ending at 1–2% error.
- Timing families (exponential, gamma, Weibull) fitted to split-1 calibration success times with grid censoring at the cap, only if at least 8 events.
- Grokking panel: descriptive only — fit times, success times, delays and final errors per sweep cell, plus the median held-out/training residual ratio over time (a threshold-free memorisation signal). No significance tests. The delay depends on the fit threshold (a pilot showed loss ≤ 1e-3 can precede 1% error by thousands of updates at β = 15), so a delay alone is not called grokking: grokking-like means a large delay **and** a held-out/training residual ratio well above 1 that later falls.
- GPU arm: descriptive — run-updates per second and speed-up over one-at-a-time training, and the wall-clock of each validation cell.

No significance-based stopping, no retuning of β, budgets, thresholds or splits after seeing validation results, and no equivalence claims from non-significant tests.

## Pilot before this protocol (not study data)

CPU, 6 runs per β, seeds 900000–900029, split 20261204, cap 20,000, same settings otherwise. Used only to check that the β grid straddles the success/failure transition; these runs are not reused.

| β | Successes | Success times | Final rel. L2 of non-successes |
|---|---|---|---|
| 10 | 6/6 | 1,700–7,100 | — |
| 15 | 6/6 | 8,700–15,400 | — |
| 20 | 3/6 | 7,700–11,100 | 0.012–0.030 |
| 25 | 0/6 | — | 0.011–0.019 |
| 30 | 0/6 | — | 0.014–0.62 |

## Known limitations (stated in advance)

- One PDE family, one network size, one optimizer, three point sets: results are not a general law for PINNs.
- β and budgets are chosen from explore data (rule fixed in advance; data-informed).
- Success threshold 1e-2 is a convention; other thresholds may change the answer.
- Adam only (no L-BFGS stage), so absolute accuracy is lower than in tuned PINN papers.
- Exploration and later stages may run on different hardware; floating-point results are not bit-identical across devices.
