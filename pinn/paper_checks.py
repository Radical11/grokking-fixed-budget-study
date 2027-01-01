"""Checks added for the journal manuscript (13 Dec 2026, after all runs were analysed, so post hoc).

1. Per-point-set restart gains. The sweep analysis pools the point sets of a group into one completion curve,
   but a practitioner restarts on one point set. Because 1 - (1 - x)^k is concave, pooling overstates restart
   success when the sets differ. Here F_k(B) = 1 - (1 - F_s(B/k))^k is computed within each set s and averaged
   over sets (weighted by runs), and the restart advantage max_B [F_k(B) - F_1(B)] is recomputed, with a
   split-stratified bootstrap interval, for every group of the rule check.
2. Out-of-sample pilot. The pilot check (pinn.pilot_check) scored each 30-run pilot on a set of runs that
   contained it. Here the pilot comes from one group and the choice is scored on another group with the same
   settings and fresh seeds: first sweep against second sweep, and, for advection beta = 20 and reaction
   rho = 6, the three standard point sets against ten new ones. Both groups are cut at the shorter cap.

    python -m pinn.paper_checks --out output/pinn/sweep2
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .study import read_csv, write_csv
from .sweep2_analysis import ci, times
from .sweep_analysis import policy_curves, resample

KS = (1, 2, 4)


# ---------------------------------------------------------------- 1. per-point-set gains

def per_set_curves(t, c, split):
    """Budgets and F_k(B) averaged over point sets, each set's F_k from its own completion curve."""
    sets = np.unique(split)
    # A success is observed whatever happens to the run later, so its censoring time does not limit what is
    # known. Without this, a set in which every run succeeded (e.g. in a bootstrap resample) would end at its
    # stalled L-BFGS runs' last step and truncate the budgets of all sets.
    c = np.where(np.isfinite(t), np.max(c), c)
    curves = [policy_curves(t[split == s], c[split == s]) for s in sets]
    n = min(len(b) for b, _ in curves)
    budgets = curves[0][0][:n]  # every set's budgets run step, 2 step, ..., so they share a prefix
    weights = np.array([(split == s).sum() for s in sets], dtype=float)
    weights /= weights.sum()
    F = {k: sum(w * Fs[k][:n] for w, (_, Fs) in zip(weights, curves)) for k in KS}
    return budgets, F


def max_gain(budgets, F, k):
    d = F[k] - F[1]
    return (float(d.max()), int(budgets[d.argmax()])) if len(d) else (math.nan, 0)


def per_set_gains(t, c, split, rng, reps):
    budgets, F = per_set_curves(t, c, split)
    sb = np.sort(split)  # resample() concatenates the sets in sorted order
    boot = {2: [], 4: []}
    for _ in range(reps):
        bb, Fb = per_set_curves(*resample(t, c, split, rng), sb)
        for k in boot:
            boot[k].append(max_gain(bb, Fb, k)[0])
    out = {}
    for k in boot:
        g, at = max_gain(budgets, F, k)
        lo, hi = ci(np.array(boot[k]))
        out.update({f'set_gain_k{k}': g, f'set_gain_k{k}_budget': at, f'set_gain_k{k}_ci_low': lo,
                    f'set_gain_k{k}_ci_high': hi})
    return out


def per_set_section(out, rng, reps, lines):
    rows = []
    for r in read_csv(out / 'sweep2_rule_check.csv'):
        if r['optimizer'] != 'adam' and r['stall_treatment'] != 'final':
            continue
        value, thr = float(r['value']), float(r['threshold'])
        t, c, split = times(r['sweep'], r['stage'], value, thr, r['stall_treatment'] == 'final')
        row = dict(sweep=r['sweep'], stage=r['stage'], optimizer=r['optimizer'], value=value, threshold=thr,
                   hazard=r['hazard'], pooled_advantage=r['advantage'] == 'True', n=len(t), sets=len(np.unique(split)),
                   pooled_gain_k2=float(r['gain_k2']), pooled_gain_k4=float(r['gain_k4']))
        row.update(per_set_gains(t, c, split, rng, reps))
        row['set_advantage'] = row['set_gain_k2_ci_low'] > 0 or row['set_gain_k4_ci_low'] > 0
        rows.append(row)
    write_csv(out / 'paper_per_set_gains.csv', rows, list(rows[0]))
    lines += ['1. PER-POINT-SET RESTART GAINS (F_k within each set, averaged over sets) for the '
              f'{len(rows)} rule-check groups', '                 advantage (pooled -> per set)']
    for h in ('falling late', 'rising', 'unclear'):
        sel = [r for r in rows if r['hazard'] == h]
        lines.append(f'  {h:14s} pooled {sum(r["pooled_advantage"] for r in sel):3d}   per set '
                     f'{sum(r["set_advantage"] for r in sel):3d}   (of {len(sel)})')
    lost = [r for r in rows if r['pooled_advantage'] and not r['set_advantage']]
    gained = [r for r in rows if r['set_advantage'] and not r['pooled_advantage']]
    lines.append(f'  advantage lost per set: {len(lost)}; gained: {len(gained)}')
    for r in sorted(rows, key=lambda r: -max(r['pooled_gain_k2'], r['pooled_gain_k4'])):
        if r['pooled_advantage'] or r['set_advantage']:
            lines.append(f'    {r["sweep"]} {r["stage"]} {r["value"]:g} {100 * r["threshold"]:g}% ({r["hazard"]}, {r["sets"]} sets): '
                         f'k=2 pooled {r["pooled_gain_k2"]:+.2f} -> per set {r["set_gain_k2"]:+.2f} '
                         f'[{r["set_gain_k2_ci_low"]:+.2f}, {r["set_gain_k2_ci_high"]:+.2f}]; k=4 pooled '
                         f'{r["pooled_gain_k4"]:+.2f} -> {r["set_gain_k4"]:+.2f} [{r["set_gain_k4_ci_low"]:+.2f}, '
                         f'{r["set_gain_k4_ci_high"]:+.2f}]{"" if r["set_advantage"] else "  LOST"}')
    return rows


# ---------------------------------------------------------------- 2. out-of-sample pilot

PAIRS = [  # (label, group A, group B); each group is (sweep, stage, value)
    ('advection beta=20, new point sets', ('sweep', 'adv_adam', 20), ('sweep2', 'rob_splits', 20)),
    ('advection beta=25', ('sweep', 'adv_adam', 25), ('sweep2', 'adv_zoom', 25)),
    ('advection beta=30', ('sweep', 'adv_adam', 30), ('sweep2', 'adv_zoom', 30)),
    ('advection beta=35', ('sweep', 'adv_adam', 35), ('sweep2', 'adv_zoom', 35)),
    ('reaction rho=4', ('sweep', 'rea_adam', 4), ('sweep2', 'rea_zoom', 4)),
    ('reaction rho=5', ('sweep', 'rea_adam', 5), ('sweep2', 'rea_zoom', 5)),
    ('reaction rho=6', ('sweep', 'rea_adam', 6), ('sweep2', 'rea_zoom', 6)),
    ('reaction rho=6, new point sets', ('sweep2', 'rea_zoom', 6), ('sweep2', 'rea_splits', 6)),
    ('reaction rho=6, new point sets (first sweep)', ('sweep', 'rea_adam', 6), ('sweep2', 'rea_splits', 6)),
    ('Helmholtz a2=2', ('sweep', 'hel_adam', 2), ('sweep2', 'hel_zoom', 2)),
    ('Helmholtz a2=3', ('sweep', 'hel_adam', 3), ('sweep2', 'hel_zoom', 3)),
]


def cap_of(t, c):
    return int(np.max(c))


def draw_pilot(t, c, split, size, rng):
    sets = np.unique(split)
    per = max(1, size // len(sets))
    idx = np.concatenate([rng.choice(np.flatnonzero(split == s), min(per, int((split == s).sum())), replace=False)
                          for s in sets])
    return t[idx], c[idx]


def choose(t, c, B):
    if not np.isfinite(t).any():
        return 0
    budgets, F = policy_curves(t, c)
    i = np.searchsorted(budgets, B)
    if i >= len(budgets) or budgets[i] != B:
        return 0
    return int(np.argmax([F[k][i] for k in KS]))  # first maximum, so ties go to k = 1


def at_budget(t, c, B):
    budgets, F = policy_curves(t, c)
    i = int(np.searchsorted(budgets, B))
    return np.array([F[k][i] for k in KS])


def oos_section(out, rng, reps, lines, size=30, thresholds=(0.01, 0.02, 0.05, 0.1)):
    rows = []
    for label, a, b in PAIRS:
        for src, dst in ((a, b), (b, a)):
            for thr in thresholds:
                ts, cs, ss = times(*src, thr)
                td, cd, _ = times(*dst, thr)
                if not len(ts) or not len(td):
                    continue
                B = min(cap_of(ts, cs), cap_of(td, cd))
                B -= B % 400
                ts, cs, ss = times(*src, thr, censor_at=B)
                td, cd, _ = times(*dst, thr, censor_at=B)
                truth = at_budget(td, cd, B)
                best = truth.max()
                picks = np.array([choose(*draw_pilot(ts, cs, ss, size, rng), B) for _ in range(reps)])
                regret = best - truth[picks]
                rows.append(dict(pair=label, source=' '.join(map(str, src)), target=' '.join(map(str, dst)),
                                 threshold=thr, budget=B, n_source=len(ts), n_target=len(td),
                                 target_F1=truth[0], target_F2=truth[1], target_F4=truth[2],
                                 target_best_k=KS[int(np.argmax(truth))], spread=best - truth.min(),
                                 picks_k1=float(np.mean(picks == 0)), picks_k2=float(np.mean(picks == 1)),
                                 picks_k4=float(np.mean(picks == 2)), agree=float(np.mean(truth[picks] == best)),
                                 regret_mean=float(regret.mean()), regret_p90=float(np.quantile(regret, 0.9)),
                                 regret_max=float(regret.max()), regret_always_k1=float(best - truth[0])))
    write_csv(out / 'paper_pilot_oos.csv', rows, list(rows[0]))
    lines += ['', f'2. OUT-OF-SAMPLE PILOT: {size}-run pilots ({reps} per case) from one group, scored on another group '
              'with fresh seeds (and, where stated, new point sets), both cut at the shorter cap']
    for name, sel in (('all cases', rows), ('cases where the policy matters (spread >= 0.05)',
                                            [r for r in rows if r['spread'] >= 0.05]),
                      ('cases where restarting is best on the target', [r for r in rows if r['target_best_k'] != 1])):
        if sel:
            lines.append(f'  {name}: {len(sel)}; pilot picks the target-best k in {np.mean([r["agree"] for r in sel]):.2f} '
                         f'of draws; mean regret {np.mean([r["regret_mean"] for r in sel]):.3f}; cases with P90 regret '
                         f'> 0.05: {sum(r["regret_p90"] > 0.05 for r in sel)}; worst {max(r["regret_max"] for r in sel):.2f}; '
                         f'always k=1 loses {np.mean([r["regret_always_k1"] for r in sel]):.3f} on average')
    for r in rows:
        if r['spread'] >= 0.05:
            lines.append(f'    {r["pair"]} {r["source"]} -> {r["target"]} {100 * r["threshold"]:g}% at {r["budget"]:,}: '
                         f'target F1/F2/F4 {r["target_F1"]:.2f}/{r["target_F2"]:.2f}/{r["target_F4"]:.2f}; picks '
                         f'{r["picks_k1"]:.2f}/{r["picks_k2"]:.2f}/{r["picks_k4"]:.2f}; mean regret {r["regret_mean"]:.3f} '
                         f'(always k=1: {r["regret_always_k1"]:.2f})')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/sweep2'))
    p.add_argument('--reps', type=int, default=400)
    p.add_argument('--seed', type=int, default=20261215)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    lines = [f'PAPER CHECKS (post hoc, 13 Dec 2026), seed {a.seed}', '']
    per_set_section(a.out, rng, a.reps, lines)
    oos_section(a.out, rng, 300, lines)
    (a.out / 'paper_checks.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
