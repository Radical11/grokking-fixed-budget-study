"""Post-hoc check (added 13 Dec 2026, after both sweeps were seen): does a 30-run pilot pick the right policy?

For every group of both sweeps (Adam; L-BFGS with stalls counted as failures up to the cap) with at least
45 runs, draw pilots of 30 runs (stratified by point set), estimate the completion curve from the pilot,
and choose the policy k in {1, 2, 4} with the highest predicted success F_k(B) = 1 - (1 - F(B/k))^k at the
group's own budget B (its cap; ties go to k = 1). The choice is scored on all runs of the group: regret =
best success over k minus the success of the chosen k. Paper 2 plans to choose its policy from 30-run
pilots, so this measures how often that works on the 1D data.

    python -m pinn.pilot_check --out output/pinn/sweep2
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .study import write_csv
from .sweep2_analysis import all_groups, times
from .sweep_analysis import policy_curves

KS = (1, 2, 4)


def policy_at_cap(t, c):
    budgets, F = policy_curves(t, c)
    return np.array([F[k][-1] for k in KS]), int(budgets[-1])


def pilot(t, c, split, size, rng):
    sets = np.unique(split)
    per = max(1, size // len(sets))
    idx = np.concatenate([rng.choice(np.flatnonzero(split == s), min(per, (split == s).sum()), replace=False)
                          for s in sets])
    return t[idx], c[idx]


def analyze(out, size=30, reps=300, seed=20261214, thresholds=(0.01, 0.1)):
    rng = np.random.default_rng(seed)
    rows = []
    for sweep, stage, s, value, thr, treatment in all_groups():
        if thr not in thresholds or (s['optimizer'] == 'lbfgs' and treatment != 'final'):
            continue
        t, c, split = times(sweep, stage, value, thr, treatment == 'final')
        if len(t) < 45 or not np.isfinite(t).any():
            continue
        full, B = policy_at_cap(t, c)
        best = int(np.argmax(full))
        chosen = []
        for _ in range(reps):
            tp, cp = pilot(t, c, split, size, rng)
            est = policy_at_cap(tp, cp)[0] if np.isfinite(tp).any() else np.zeros(len(KS))
            chosen.append(int(np.argmax(est)))  # argmax takes the first maximum, so ties go to k = 1
        chosen = np.array(chosen)
        regret = full.max() - full[chosen]
        rows.append(dict(sweep=sweep, stage=stage, optimizer=s['optimizer'], value=value, threshold=thr, n=len(t),
                         budget=B, F1=full[0], F2=full[1], F4=full[2], best_k=KS[best],
                         spread=full.max() - full.min(), agree=float(np.mean(chosen == best)),
                         regret_mean=float(regret.mean()), regret_p90=float(np.quantile(regret, 0.9)),
                         regret_max=float(regret.max()), regret_always_k1=float(full.max() - full[0])))
    write_csv(out / 'pilot_check.csv', rows, list(rows[0]))
    lines = [f'POST-HOC PILOT CHECK: {size}-run pilots, {reps} per group, budget = cap, ties to k = 1']
    for label, sel in (('all groups', rows), ('groups where the policy matters (best minus worst >= 0.05)',
                                              [r for r in rows if r['spread'] >= 0.05]),
                       ('groups where restarting is best', [r for r in rows if r['best_k'] != 1])):
        if not sel:
            continue
        lines.append(f'  {label}: {len(sel)} groups; pilot picks the best k in {np.mean([r["agree"] for r in sel]):.2f} '
                     f'of draws; mean regret {np.mean([r["regret_mean"] for r in sel]):.3f}; groups with 90th-percentile '
                     f'regret above 0.05: {sum(r["regret_p90"] > 0.05 for r in sel)}; worst single regret '
                     f'{max(r["regret_max"] for r in sel):.2f}; always choosing k = 1 loses on average '
                     f'{np.mean([r["regret_always_k1"] for r in sel]):.3f} (max {max(r["regret_always_k1"] for r in sel):.2f})')
    for r in sorted(rows, key=lambda r: -r['regret_mean'])[:12]:
        lines.append(f'    {r["sweep"]} {r["stage"]} {r["value"]:g} {100 * r["threshold"]:g}%: F1/F2/F4 {r["F1"]:.2f}/'
                     f'{r["F2"]:.2f}/{r["F4"]:.2f} at {r["budget"]:,}; pilot agrees {r["agree"]:.2f}, mean regret '
                     f'{r["regret_mean"]:.3f}, always-k1 regret {r["regret_always_k1"]:.2f}')
    (out / 'pilot_check.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/sweep2'))
    p.add_argument('--reps', type=int, default=300)
    a = p.parse_args()
    analyze(a.out, reps=a.reps)


if __name__ == '__main__':
    main()
