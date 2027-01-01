"""Offline simulation of select-and-continue policies from saved PINN traces.

Exploratory analysis added after validation (9 Dec 2026). No new training: every
policy is replayed from the saved error traces of independent 20,000-update runs
(calibration + validation k=1 at B=20,000; 60 runs per split). Because the learning
rate is constant, the first n updates of a run do not depend on its cap, so a
shorter run is an exact prefix of a saved longer run.

Policy select(k, t0, criterion) under budget B:
  train k fresh seeds for t0 updates each, keep the one that looks best by the
  criterion at t0, and continue only that run to L = B - (k - 1) * t0 updates.
The attempt succeeds if the survivor succeeds within L updates, or any discarded
run had already succeeded within t0 (never happens here; t0 is inside the dead time).

Criteria (all available at t0 without the exact solution, except `oracle`):
  heldout -- geometric mean of the held-out PDE residual over the last 5 checks up to t0
  train   -- geometric mean of the training loss over the last 5 checks up to t0
  oracle  -- the true relative L2 error at t0 (upper bound, not usable in practice)
  random  -- pick uniformly at random (equals one run of length L)

    python -m pinn.policy_sim                 # reads $PINN_DATA (default data/pinn)
"""
from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .study import data_dir, read_csv, write_csv

THRESHOLD = 0.01
CONSECUTIVE = 3
BUDGET = 20000
WINDOW = 5
CRITERIA = ('heldout', 'train', 'oracle', 'random')


def success_step(steps, err, threshold=THRESHOLD, consecutive=CONSECUTIVE):
    """First step at which err <= threshold for `consecutive` checks in a row (step 0 never counts)."""
    streak = 0
    for s, e in zip(steps, err):
        if s == 0:
            continue
        if math.isfinite(e) and e <= threshold:
            streak += 1
            if streak >= consecutive:
                return s
        else:
            streak = 0
    return None


def load_runs(root: Path):
    """Return {split_seed: [run dict]} for every saved run that trained to BUDGET updates."""
    pools = defaultdict(list)
    batches = sorted((root / 'runs' / 'calibration').glob('*_u20000_*')) + \
        sorted((root / 'runs' / 'validation').glob('*_u20000_*'))
    for batch in batches:
        split = int(batch.name.split('_s')[1].split('_')[0])
        rows = defaultdict(list)
        for r in read_csv(batch / 'trace.csv'):
            rows[r['run_id']].append(r)
        for run_id, rs in rows.items():
            rs.sort(key=lambda r: int(r['step']))
            steps = np.array([int(r['step']) for r in rs])
            if steps[-1] < BUDGET:
                continue
            run = {
                'run_id': run_id,
                'steps': steps,
                'err': np.array([float(r['rel_l2']) for r in rs]),
                'heldout': np.array([float(r['test_residual']) for r in rs]),
                'train': np.array([float(r['train_loss']) for r in rs]),
            }
            run['success'] = success_step(run['steps'], run['err'])
            pools[split].append(run)
    return dict(pools)


def score(run, t0, criterion):
    idx = np.searchsorted(run['steps'], t0, side='right')
    lo = max(1, idx - WINDOW)
    if criterion == 'oracle':
        return float(run['err'][idx - 1])
    vals = run[criterion][lo:idx]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    return float(np.exp(np.mean(np.log(vals)))) if len(vals) else math.inf


def succeeded_by(run, length):
    return run['success'] is not None and run['success'] <= length


def policy_probability(pool, k, t0, criterion, rng, draws):
    """Monte Carlo probability that select(k, t0, criterion) succeeds, drawing k distinct runs."""
    L = BUDGET - (k - 1) * t0
    n = len(pool)
    scores = np.array([score(r, t0, criterion) for r in pool]) if criterion != 'random' else None
    surv_ok = np.array([succeeded_by(r, L) for r in pool])
    early_ok = np.array([succeeded_by(r, t0) for r in pool])
    hits = 0
    for _ in range(draws):
        pick = rng.choice(n, size=k, replace=False)
        best = pick[np.argmin(scores[pick])]
        hits += bool(surv_ok[best] or early_ok[pick].any())
    return hits / draws


def exact_random(pool, k, t0):
    """Random survivor: success iff that run succeeds by L (plus negligible early successes)."""
    L = BUDGET - (k - 1) * t0
    return float(np.mean([succeeded_by(r, L) for r in pool]))


def bootstrap(pool, fn, rng, reps):
    vals = []
    n = len(pool)
    for _ in range(reps):
        sample = [pool[i] for i in rng.integers(0, n, n)]
        vals.append(fn(sample))
    return np.percentile(vals, [2.5, 97.5])


def auc(scores, labels):
    """Probability that a later-successful run scores lower (better) than a failing one."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float('nan')
    wins = sum((p < q) + 0.5 * (p == q) for p, q in itertools.product(pos, neg))
    return wins / (len(pos) * len(neg))


def simulate(out=None, draws=4000, reps=300, seed=20261209):
    root = data_dir()
    out = Path(out) if out else root / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    pools = load_runs(root)
    rng = np.random.default_rng(seed)
    grid = [(k, t0) for k in (2, 3, 4, 8) for t0 in (1000, 2000, 3000, 4000, 5000, 6000, 8000)
            if BUDGET - (k - 1) * t0 >= t0]
    rows, pred_rows = [], []
    pooled_all = [r for p in pools.values() for r in p]
    for label, pool in list(sorted(pools.items())) + [('pooled', pooled_all)]:
        base = float(np.mean([succeeded_by(r, BUDGET) for r in pool]))
        lo, hi = bootstrap(pool, lambda s: np.mean([succeeded_by(r, BUDGET) for r in s]), rng, reps)
        rows.append({'split': label, 'policy': 'one long run', 'k': 1, 't0': '', 'survivor_length': BUDGET,
                     'criterion': '', 'n_pool': len(pool), 'probability': base, 'ci_low': lo, 'ci_high': hi})
        for k, t0 in grid:
            L = BUDGET - (k - 1) * t0
            for crit in CRITERIA:
                lo = hi = float('nan')
                if crit == 'random':
                    p = exact_random(pool, k, t0)
                    if label == 'pooled':
                        lo, hi = bootstrap(pool, lambda s: exact_random(s, k, t0), rng, reps)
                else:
                    p = policy_probability(pool, k, t0, crit, rng, draws)
                    if label == 'pooled':
                        lo, hi = bootstrap(pool, lambda s: policy_probability(s, k, t0, crit, rng, 200), rng,
                                           reps // 3)
                rows.append({'split': label, 'policy': 'select-and-continue', 'k': k, 't0': t0,
                             'survivor_length': L, 'criterion': crit, 'n_pool': len(pool),
                             'probability': p, 'ci_low': lo, 'ci_high': hi})
        # How well does each criterion at t0 predict eventual success by 20,000?
        labels = [succeeded_by(r, BUDGET) for r in pool]
        for t0 in (1000, 2000, 3000, 5000, 8000):
            for crit in ('heldout', 'train', 'oracle'):
                pred_rows.append({'split': label, 't0': t0, 'criterion': crit,
                                  'auc_success_by_20000': auc([score(r, t0, crit) for r in pool], labels)})
    write_csv(out / 'policy_sim.csv', rows, list(rows[0]))
    write_csv(out / 'policy_sim_predictiveness.csv', pred_rows, list(pred_rows[0]))
    return rows, pred_rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=None)
    p.add_argument('--draws', type=int, default=4000)
    p.add_argument('--reps', type=int, default=300)
    a = p.parse_args()
    rows, pred = simulate(a.out, a.draws, a.reps)
    for r in rows:
        if r['split'] == 'pooled':
            print(f"{r['policy']:20s} k={r['k']} t0={r['t0']!s:>5} L={r['survivor_length']:>6} "
                  f"{r['criterion']:8s} p={r['probability']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")
    for r in pred:
        if r['split'] == 'pooled':
            print(f"AUC t0={r['t0']:>5} {r['criterion']:8s} {r['auc_success_by_20000']:.3f}")


if __name__ == '__main__':
    main()
