# What was planned when (PINN study)

This page says which results are confirmatory and what evidence there is for the order of events. Times are
UTC. "Public" means pushed to this repository.

| Block | Plan | Plan written | Runs started | Plan public before the runs? | Status |
|---|---|---|---|---|---|
| A. Main study, advection β = 20 | [PINN_PROTOCOL.md](PINN_PROTOCOL.md) | 4 Dec 2026 | 4 Dec, 17:46 | **Yes**, commit `eccd3a5c` | **Confirmatory** |
| B. Addendum: decay, budget 40,000, Burgers | [PINN_ADDENDUM.md](PINN_ADDENDUM.md) | 9 Dec (Indian time) | 8 Dec, 23:31 | No | Exploratory |
| B. Adam then L-BFGS | [PINN_LBFGS.md](PINN_LBFGS.md) | 10 Dec (Indian time) | pilot 9 Dec, 18:52; grid 9 Dec, 19:04 | No | Exploratory |
| C. Difficulty sweep | [PINN_SWEEP.md](PINN_SWEEP.md) | 11 Dec | 11 Dec, 12:29 | No | Exploratory |
| D. Second sweep | [PINN_SWEEP2.md](PINN_SWEEP2.md) | 12 Dec, after C | 12 Dec, 06:14 | No | Exploratory |
| E. Observable error, pilot and point-set checks | [PINN_OBSERVABLE.md](PINN_OBSERVABLE.md) and module headers | 13 to 15 Dec | no new runs | No | Exploratory, existing data |
| F. Self-adaptive loss weights | [PINN_ADAPTIVE.md](PINN_ADAPTIVE.md) | 31 Dec, fixed 1 Jan 2027 | not started when this was pushed | **Yes**, this commit | 4 confirmatory contrasts; the rest exploratory |

**What the evidence supports**

- **Block A.** The protocol, settings and code were committed at 17:34:13 on 4 Dec 2026 and pushed to GitHub
  seconds later, 12 minutes before the first run. The predictions were
  frozen at 18:15:20 on 4 Dec, before validation started at 18:15:23. This is a committed protocol, not a
  registration with an outside registry.
- **Blocks B to D.** The plans say they were written before their runs, but they were not committed then. The
  run records hold each stage's start time and SHA-256 hashes of its code and settings. These records are
  our own. They show what was run, not that the written predictions came first.
- **Corrections and later additions** are marked with dates inside each document.

Times come from the `protocol/*.json` and `build_info*.json` files stored with the run data.
