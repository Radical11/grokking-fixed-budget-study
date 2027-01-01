"""Observable success (docs/PINN_OBSERVABLE.md, planned 14 Dec 2026 before it was run; post hoc on existing runs).

Success so far means relative L2 error <= e against the exact solution, which a practitioner does not have.
Here a run succeeds observably at tolerance tau when its observable loss (held-out PDE residual + initial
loss + boundary loss, all logged at every check) is <= tau at 3 consecutive checks.

A1  agreement of observable and true success (precision and recall by the cap) for every (tau, e)
A2  the rule check (hazard class and restart advantage) with observable success
A3  30-run pilots choosing k from the observable completion curve, scored on true success (primary)
A4  the same with the pilot and the scored runs independent (pairs of groups with the same settings)

    python -m pinn.observable --out output/pinn/sweep2
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .paper_checks import PAIRS, draw_pilot
from .policy_sim import success_step
from .study import write_csv
from .sweep2_analysis import MIN_EVENTS, all_groups, group, lhr_row
from .sweep_analysis import policy_curves, summarise

TAUS = (1e-3, 1e-4, 1e-5)
RATIOS = (1e-3, 1e-4, 1e-5)  # relative mode: loss <= r * loss at initialisation (docs addendum)
MODE = 'absolute'
ERRORS = (0.01, 0.02, 0.05, 0.1)
KS = (1, 2, 4)
STEP4 = 400  # budgets on which F_1, F_2 and F_4 are all defined


def observable_loss(tr):
    return tr['heldout'] + tr['initial'] + tr['boundary']


def observable_value(tr):
    """The quantity compared with the tolerance: the observable loss (absolute mode) or its ratio to the
    value at initialisation (relative mode)."""
    loss = observable_loss(tr)
    if MODE == 'relative':
        start = loss[tr['steps'] == 0]
        return loss / start[0] if len(start) and np.isfinite(start[0]) and start[0] > 0 else np.full(len(loss), np.nan)
    return loss


def has_losses(tr):
    return all(k in tr and np.isfinite(tr[k]).any() for k in ('heldout', 'initial', 'boundary'))


_GROUPS = {}


def runs(sweep, stage, value, final):
    """Rows and per-run arrays of a group, keeping runs whose trace logs the losses. Returns a dict with
    t_obs[tau], t_err[e] (success step or inf), cap (budget each run is known for) and split."""
    key = (MODE, sweep, stage, float(value), final)
    if key not in _GROUPS:
        rows, traces = group(sweep, stage, value)
        kept = [r for r in rows if has_losses(traces[r['run_id']])]
        out = dict(n_dropped=len(rows) - len(kept), rows=kept,
                   split=np.array([int(r['split_seed']) for r in kept]), t_obs={}, t_err={})
        caps = []
        for r in kept:
            tr = traces[r['run_id']]
            # a run is known up to its last check; an L-BFGS run that stalled has stopped for good, so with
            # final=True it is known not to succeed (by either criterion) up to its cap
            caps.append(float(r['max_updates']) if final else float(tr['steps'][-1]))
        out['cap'] = np.array(caps)
        for tau in TAUS:
            out['t_obs'][tau] = np.array([_t(traces[r['run_id']]['steps'], observable_value(traces[r['run_id']]), tau)
                                          for r in kept])
        for e in ERRORS:
            out['t_err'][e] = np.array([_t(traces[r['run_id']]['steps'], traces[r['run_id']]['err'], e) for r in kept])
        _GROUPS[key] = out
    return _GROUPS[key]


def _t(steps, values, thr):
    s = success_step(steps, values, thr)
    return math.inf if s is None else float(s)


def censor(t, cap, B):
    """Success times and censoring times cut at budget B (a prefix of every run)."""
    c = np.minimum(np.where(np.isfinite(t), np.maximum(cap, t), cap), B)
    return np.where(t > B, math.inf, t), c


def F_at(t, c, B):
    budgets, F = policy_curves(t, c)
    i = int(np.searchsorted(budgets, B))
    if i >= len(budgets) or budgets[i] != B:
        raise ValueError(f'budget {B} not evaluable (last {budgets[-1] if len(budgets) else None})')
    return np.array([F[k][i] for k in KS])


def common_budget(cap):
    B = int(np.min(cap))
    return B - B % STEP4


def choose(t, c, B):
    """k index maximising the estimated F_k(B); ties (and no successes) go to k = 1."""
    if not np.isfinite(t).any():
        return 0
    return int(np.argmax(F_at(t, c, B)))


def groups(min_runs=1):
    seen = set()
    for sweep, stage, s, value, thr, treatment in all_groups():
        if s['optimizer'] == 'lbfgs' and treatment != 'final':
            continue
        key = (sweep, stage, value)
        if key in seen:
            continue
        seen.add(key)
        g = runs(sweep, stage, value, treatment == 'final')
        if len(g['rows']) >= min_runs:
            yield sweep, stage, s, value, treatment == 'final', g


# ---------------------------------------------------------------- A1

def agreement(lines):
    rows = []
    for sweep, stage, s, value, final, g in groups():
        for tau in TAUS:
            obs = np.isfinite(g['t_obs'][tau])
            for e in ERRORS:
                true = np.isfinite(g['t_err'][e])
                rows.append(dict(sweep=sweep, stage=stage, optimizer=s['optimizer'], value=value, tau=tau, error=e,
                                 n=len(obs), obs=int(obs.sum()), true=int(true.sum()), both=int((obs & true).sum())))
    lines += ['A1. AGREEMENT (runs pooled over all groups; precision = truly successful among observably successful '
              'by the cap, recall = observably successful among truly successful)']
    for opt in ('adam', 'lbfgs'):
        for tau in TAUS:
            parts = []
            for e in ERRORS:
                sel = [r for r in rows if r['optimizer'] == opt and r['tau'] == tau and r['error'] == e]
                o, t, b = (sum(r[k] for r in sel) for k in ('obs', 'true', 'both'))
                parts.append(f'e={100 * e:g}%: precision {b / o if o else math.nan:.2f}, recall {b / t if t else math.nan:.2f}')
            n_obs = sum(r['obs'] for r in rows if r['optimizer'] == opt and r['tau'] == tau and r['error'] == ERRORS[0])
            lines.append(f'  {opt:5s} tau={tau:g} ({n_obs} observable successes): ' + '; '.join(parts))
    return rows


# ---------------------------------------------------------------- A2

def rule(rng, reps, lhr_reps, lines):
    rows = []
    for sweep, stage, s, value, final, g in groups():
        traces = {}
        _, all_traces = group(sweep, stage, value)
        for r in g['rows']:
            tr = all_traces[r['run_id']]
            traces[r['run_id']] = dict(steps=tr['steps'], err=observable_value(tr))
        cap = float(max(int(r['max_updates']) for r in g['rows']))
        for tau in TAUS:
            summ, (t, c) = summarise(g['rows'], traces, tau, rng, reps, final)
            if summ['events'] < MIN_EVENTS:
                continue
            h = lhr_row(t, c, g['split'], cap, rng, lhr_reps)
            shape_lo = summ['shape_ci_low'] if summ['shape_ci_low'] != '' else math.nan
            falling = h['lhr_ci_high'] < 1
            rising = not falling and shape_lo > 1
            adv = summ.get('gain_k2_ci_low', -1) > 0 or summ.get('gain_k4_ci_low', -1) > 0
            rows.append(dict(sweep=sweep, stage=stage, optimizer=s['optimizer'], value=value, tau=tau,
                             n=summ['n'], events=summ['events'], weibull_shape=summ['weibull_shape'],
                             shape_ci_low=shape_lo, lhr=h['lhr'], lhr_ci_high=h['lhr_ci_high'],
                             gain_k2=summ.get('gain_k2', math.nan), gain_k2_ci_low=summ.get('gain_k2_ci_low', math.nan),
                             gain_k4=summ.get('gain_k4', math.nan), gain_k4_ci_low=summ.get('gain_k4_ci_low', math.nan),
                             hazard='falling late' if falling else 'rising' if rising else 'unclear', advantage=adv))
    lines += ['', f'A2. RULE CHECK ON OBSERVABLE SUCCESS: {len(rows)} (group, tau) cases with >= {MIN_EVENTS} '
              'observable successes', '                 restart advantage   none']
    for hz in ('falling late', 'rising', 'unclear'):
        sel = [r for r in rows if r['hazard'] == hz]
        lines.append(f'  {hz:14s} {sum(r["advantage"] for r in sel):10d} {sum(not r["advantage"] for r in sel):14d}')
    rising = [r for r in rows if r['hazard'] == 'rising']
    bad = [r for r in rising if r['advantage']]
    lines.append(f'  H2 (at most 5% of rising cases have an advantage): {len(bad)}/{len(rising)} = '
                 f'{len(bad) / len(rising) if rising else math.nan:.3f} -> {"held" if rising and len(bad) <= 0.05 * len(rising) else "failed"}')
    for r in rows:
        if r['advantage'] or r['hazard'] == 'falling late':
            lines.append(f'    {r["hazard"]:12s} adv={"yes" if r["advantage"] else "no "} {r["sweep"]} {r["stage"]} '
                         f'{r["value"]:g} tau={r["tau"]:g}: shape {r["weibull_shape"]:.2f} (low {r["shape_ci_low"]:.2f}), '
                         f'late ratio {r["lhr"]:.2f} (high {r["lhr_ci_high"]:.2f}), k=2 {r["gain_k2"]:+.2f} '
                         f'(low {r["gain_k2_ci_low"]:+.2f}), k=4 {r["gain_k4"]:+.2f} (low {r["gain_k4_ci_low"]:+.2f})')
    return rows


# ---------------------------------------------------------------- A3 and A4

def score(sel, label, lines):
    if not sel:
        return
    m = lambda k: float(np.mean([r[k] for r in sel]))  # noqa: E731
    lines.append(f'  {label}: {len(sel)} cases; observable pilot picks the truly best k in {m("agree"):.2f} of draws; '
                 f'mean regret {m("regret_mean"):.3f}; cases with P90 regret > 0.05: '
                 f'{sum(r["regret_p90"] > 0.05 for r in sel)}; worst {max(r["regret_max"] for r in sel):.2f}; '
                 f'full-data observable choice is truly best in {m("full_agree"):.2f} of cases (mean regret '
                 f'{m("full_regret"):.3f}); always k=1 loses {m("regret_always_k1"):.3f}')


def matrix(rows, lines):
    """Mean regret of the observable pilot against always running once, for every (tau, e) pair."""
    lines.append('  by (tau, e): pilot mean regret / always-k1 loss [share of draws picking the truly best k]')
    for tau in TAUS:
        cells = []
        for e in ERRORS:
            sel = [r for r in rows if r['tau'] == tau and r['error'] == e]
            if sel:
                cells.append(f'e={100 * e:g}%: {np.mean([r["regret_mean"] for r in sel]):.3f} / '
                             f'{np.mean([r["regret_always_k1"] for r in sel]):.3f} [{np.mean([r["agree"] for r in sel]):.2f}]')
        lines.append(f'    tau={tau:g}: ' + '; '.join(cells))


def summary_blocks(rows, lines):
    matrix(rows, lines)
    score(rows, 'all cases', lines)
    score([r for r in rows if r['spread'] >= 0.05], 'policy matters (spread >= 0.05)', lines)
    score([r for r in rows if r['true_best_k'] != 1], 'restarting truly best', lines)
    for tau in TAUS:
        score([r for r in rows if r['tau'] == tau], f'tau={tau:g}', lines)


def decide(rows, lines, name):
    sel = rows
    rb = [r for r in rows if r['true_best_k'] != 1]
    agree = float(np.mean([r['agree'] for r in sel]))
    regret = float(np.mean([r['regret_mean'] for r in sel]))
    rb_ok = (np.mean([r['regret_mean'] for r in rb]) < np.mean([r['regret_always_k1'] for r in rb])) if rb else True
    held = agree >= 0.85 and regret <= 0.02 and rb_ok
    lines.append(f'  {name}: picks truly best {agree:.2f} (>= 0.85), mean regret {regret:.3f} (<= 0.02), '
                 f'restart-best regret below always-k1 loss: {rb_ok} -> {"held" if held else "failed"}')


def case_row(base, truth, picks, full_pick):
    best = truth.max()
    regret = best - truth[picks]
    return dict(base, true_F1=truth[0], true_F2=truth[1], true_F4=truth[2], true_best_k=KS[int(np.argmax(truth))],
                spread=best - truth.min(), picks_k1=float(np.mean(picks == 0)), picks_k2=float(np.mean(picks == 1)),
                picks_k4=float(np.mean(picks == 2)), agree=float(np.mean(truth[picks] == best)),
                regret_mean=float(regret.mean()), regret_p90=float(np.quantile(regret, 0.9)),
                regret_max=float(regret.max()), full_pick_k=KS[full_pick], full_agree=float(truth[full_pick] == best),
                full_regret=float(best - truth[full_pick]), regret_always_k1=float(best - truth[0]))


def pilots(rng, size, reps, lines):
    rows = []
    for sweep, stage, s, value, final, g in groups(min_runs=45):
        B = common_budget(g['cap'])
        if B < STEP4:
            continue
        for tau in TAUS:
            to, co = censor(g['t_obs'][tau], g['cap'], B)
            full_pick = choose(to, co, B)
            picks = np.array([choose(*draw_pilot(to, co, g['split'], size, rng), B) for _ in range(reps)])
            for e in ERRORS:
                te, ce = censor(g['t_err'][e], g['cap'], B)
                if not np.isfinite(te).any():
                    continue
                rows.append(case_row(dict(sweep=sweep, stage=stage, optimizer=s['optimizer'], value=value, tau=tau,
                                          error=e, n=len(to), budget=B), F_at(te, ce, B), picks, full_pick))
    lines += ['', f'A3. PILOTS ON OBSERVABLE SUCCESS, SCORED ON TRUE SUCCESS ({size}-run pilots, {reps} per case; a case '
              'is a group of >= 45 runs, a tolerance tau and an error threshold e with at least one true success)']
    summary_blocks(rows, lines)
    decide(rows, lines, 'H3')
    return rows


def out_of_sample(rng, size, reps, lines):
    rows = []
    for label, a, b in PAIRS:
        ga, gb = runs(*a, False), runs(*b, False)
        B = min(common_budget(ga['cap']), common_budget(gb['cap']))
        for src, dst, gs, gd in ((a, b, ga, gb), (b, a, gb, ga)):
            for tau in TAUS:
                to, co = censor(gs['t_obs'][tau], gs['cap'], B)
                picks = np.array([choose(*draw_pilot(to, co, gs['split'], size, rng), B) for _ in range(reps)])
                full_pick = choose(to, co, B)
                for e in ERRORS:
                    te, ce = censor(gd['t_err'][e], gd['cap'], B)
                    if not np.isfinite(te).any():
                        continue
                    rows.append(case_row(dict(pair=label, source=' '.join(map(str, src)), target=' '.join(map(str, dst)),
                                              tau=tau, error=e, budget=B), F_at(te, ce, B), picks, full_pick))
    lines += ['', f'A4. OUT OF SAMPLE: observable pilot from one group, scored on true success of an independent group '
              f'({len(PAIRS)} pairs, both directions)']
    summary_blocks(rows, lines)
    decide(rows, lines, 'H3 out of sample')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/sweep2'))
    p.add_argument('--reps', type=int, default=200, help='bootstrap replicates for the Weibull and gain intervals')
    p.add_argument('--lhr-reps', type=int, default=400)
    p.add_argument('--pilots', type=int, default=300)
    p.add_argument('--seed', type=int, default=20261216)
    p.add_argument('--skip-rule', action='store_true')
    p.add_argument('--mode', choices=('absolute', 'relative'), default='absolute',
                   help='relative: success when the loss has fallen to r times its value at initialisation')
    a = p.parse_args()
    global MODE, TAUS
    MODE = a.mode
    suffix = ''
    if MODE == 'relative':
        TAUS, suffix, a.skip_rule = RATIOS, '_rel', True
    rng = np.random.default_rng(a.seed)
    crit = 'loss <= tau' if MODE == 'absolute' else 'loss <= tau * loss at initialisation (tau = r)'
    lines = [f'OBSERVABLE SUCCESS (docs/PINN_OBSERVABLE.md; post hoc, planned before running), mode {MODE}, seed {a.seed}',
             f'observable loss = held-out PDE residual + initial loss + boundary loss; success = {crit} at 3 consecutive checks', '']
    dropped = sum(g['n_dropped'] for *_, g in groups())
    lines.append(f'runs without logged losses, dropped: {dropped}')
    a1 = agreement(lines)
    write_csv(a.out / f'observable_agreement{suffix}.csv', a1, list(a1[0]))
    p3 = pilots(rng, 30, a.pilots, lines)
    write_csv(a.out / f'observable_pilots{suffix}.csv', p3, list(p3[0]))
    p4 = out_of_sample(rng, 30, a.pilots, lines)
    write_csv(a.out / f'observable_pilots_oos{suffix}.csv', p4, list(p4[0]))
    if not a.skip_rule:
        r2 = rule(rng, a.reps, a.lhr_reps, lines)
        write_csv(a.out / 'observable_rule.csv', r2, list(r2[0]))
    (a.out / f'observable{suffix}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
