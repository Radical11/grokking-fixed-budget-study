"""Follow-up analysis (exploratory; docs/PINN_ADDENDUM.md).

Works on the original study data ($PINN_DATA) and, when present, the addendum data
($PINN_DATA/addendum). Writes tables, figures and followup_report.txt to --out.

  1. Time-to-success hazard from every constant-learning-rate beta=20 run (calibration,
     validation and, if present, budget40k), right-censored at each run's own cap
     (valid because with a constant learning rate a run's first n updates do not depend
     on its cap). Kaplan-Meier curve, life-table hazard, censored Weibull/Gamma/Exponential
     fits and a bootstrap interval for the Weibull shape.
  2. Error-versus-updates bands (median and 10-90% / 25-75% ranges).
  3. Deployable error: in every attempt keep the run with the lowest final held-out PDE
     residual (no exact solution needed) and report its true relative L2 error.
  4. Addendum stages (decay, budget40k): success tables, Fisher tests with Holm adjustment,
     risk differences, threshold sensitivity. Burgers: completion curves and restart
     predictions at several thresholds.
  5. Figure for the select-and-continue simulation (pinn.policy_sim).
  6. Adam -> L-BFGS stage ($PINN_DATA/lbfgs, docs/PINN_LBFGS.md), when present: success table,
     Fisher tests with Holm adjustment over all L-BFGS tests, deployable error, L-BFGS diagnostics.

    python -m pinn.followup --out output/pinn/followup
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from .analysis import PALETTE, exact_ci, figure, holm, truthy, write
from .policy_sim import success_step
from .study import data_dir, read_csv

STEP = 100
SHIFT = 200  # earliest possible confirmation: third consecutive check
THRESHOLDS = (0.005, 0.01, 0.02, 0.05)
BURGERS_THRESHOLDS = (0.01, 0.02, 0.05, 0.10)  # pilot ended at ~7% after 8k updates
SPLITS = (20261204, 20261205, 20261206)


# ---------------------------------------------------------------- loading

def load_traces(paths):
    """{run_id: dict(steps, err, heldout, residual, train, initial, boundary)} from trace.csv files."""
    out = {}
    for path in paths:
        rows = defaultdict(list)
        with Path(path).open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                rows[r['run_id']].append(r)
        for run_id, rs in rows.items():
            rs.sort(key=lambda r: int(r['step']))

            def col(name):
                return np.array([float(r[name]) if r.get(name) not in ('', None) else np.nan for r in rs])
            out[run_id] = dict(steps=np.array([int(r['step']) for r in rs]), err=col('rel_l2'),
                               heldout=col('test_residual'), residual=col('residual_loss'), train=col('train_loss'),
                               initial=col('initial_loss'), boundary=col('boundary_loss'))
    return out


def original_runs():
    path = data_dir() / 'run_summary.csv'
    return read_csv(path) if path.exists() else []


def addendum_runs():
    path = data_dir() / 'addendum' / 'run_summary.csv'
    return [r for r in read_csv(path) if r['status'] == 'completed'] if path.exists() else []


def lbfgs_runs():
    """Completed Adam -> L-BFGS grid runs; a non-finite final value counts as an infinite error."""
    path = data_dir() / 'lbfgs' / 'run_summary.csv'
    if not path.exists():
        return []
    rows = [r for r in read_csv(path) if r['status'] == 'completed' and r['stage'] in ('lbfgs', 'lbfgs7200')]
    for r in rows:
        for k in ('final_rel_l2', 'final_test_residual'):
            if r[k] == '':
                r[k] = 'inf'
    return rows


def lbfgs_section(lb, out, rng):
    if not lb:
        return []
    lines, tests = [], []
    for name in ('lbfgs', 'lbfgs7200'):
        l_, t_ = stage_tables(lb, name, out, rng)
        lines += l_
        tests += t_
    for t, p in zip(tests, holm([t['p_value'] for t in tests])):
        t['p_holm'] = float(p)
    if tests:
        write(out, 'lbfgs_tests', tests)
        lines.append('L-BFGS Fisher tests (Holm over all L-BFGS tests): ' + '; '.join(
            f"{t['stage']} s{SPLITS.index(t['split_seed']) + 1} k={t['k']}: {t['restart']} vs {t['long']} "
            f"p={t['p_holm']:.3g}" for t in tests))
    lines += deployable_section(lb, 'lbfgs', 'Adam then L-BFGS', out, rng)
    over = [int(r['completed_updates']) - int(r['max_updates']) for r in lb]
    for cap in sorted({int(r['max_updates']) for r in lb}, reverse=True):
        g = [r for r in lb if int(r['max_updates']) == cap]
        st = [int(r['success_time']) for r in g if r['success_time'] not in ('', None)]
        lines.append(f'  L-BFGS runs of {cap:,}: stalled {sum(truthy(r["stalled"]) for r in g)}, non-finite '
                     f'{sum(r["nonfinite_step"] not in ("", None) for r in g)}, memory resets '
                     f'{sum(int(r["lbfgs_resets"]) for r in g)}, median iterations '
                     f'{np.median([int(r["lbfgs_iterations"]) for r in g]):.0f}, median success time '
                     f'{np.median(st) if st else float("nan"):.0f}')
    lines.append(f"  evaluations past the cap: at most {max(over)}; runs that stopped early after converging (stalled): "
                 f"{sum(truthy(r['stalled']) for r in lb)} of {len(lb)}")
    return lines


def trace_paths(base, cohort, pattern='*'):
    return sorted((base / 'runs' / cohort).glob(f'{pattern}/trace.csv'))


# ---------------------------------------------------------------- 1. hazard

def km(times_, caps):
    """Kaplan-Meier P(success within t) on the evaluation grid. times_ = success time or inf.

    A success at time s counts at the first grid point at or after s: a run that succeeds at s succeeds within
    every budget >= s. (Adam checks fall on the grid; L-BFGS checks can fall a few evaluations past it, e.g. at
    1,401, and an earlier version silently dropped those successes.) A successful run is at risk until its
    success; a run without success is at risk until its censoring time."""
    times_, caps = np.asarray(times_, dtype=float), np.asarray(caps, dtype=float)
    grid = np.arange(0, int(max(caps)) + STEP, STEP)
    ev = np.isfinite(times_)
    t_up = np.where(ev, np.ceil(np.where(ev, times_, 0) / STEP) * STEP, np.inf)
    x = np.sort(np.where(ev, t_up, caps))
    at_risk = len(x) - np.searchsorted(x, grid, side='left')
    on = ev & (t_up <= grid[-1])
    d = np.bincount((t_up[on] // STEP).astype(int), minlength=len(grid))[:len(grid)]
    factor = np.where(at_risk > 0, 1 - d / np.maximum(at_risk, 1), 1.0)
    return grid, 1 - np.cumprod(factor)


def life_table(times_, caps, width=2000):
    rows = []
    for lo in range(0, int(max(caps)), width):
        hi = lo + width
        at_risk = int(np.sum((times_ > lo) & (caps > lo)))
        events = int(np.sum((times_ > lo) & (times_ <= hi)))
        # runs censored inside the bin count as half exposed (actuarial adjustment)
        censored = int(np.sum(~np.isfinite(times_) & (caps > lo) & (caps < hi)))
        exposed = at_risk - censored / 2
        if exposed <= 0:
            continue
        h = events / exposed
        lo_ci, hi_ci = exact_ci(events, max(int(round(exposed)), events))
        rows.append(dict(bin_start=lo, bin_end=hi, at_risk=at_risk, events=events, censored_in_bin=censored,
                         hazard_per_bin=h, ci_low=lo_ci, ci_high=hi_ci))
    return rows


def _cdf(x, par, dist):
    z = np.maximum(0.0, np.asarray(x, dtype=float) - SHIFT)
    if dist == 'Exponential':
        return stats.expon.cdf(z, scale=math.exp(par[0]))
    if dist == 'Gamma':
        return stats.gamma.cdf(z, a=math.exp(par[0]), scale=math.exp(par[1]))
    return stats.weibull_min.cdf(z, c=math.exp(par[0]), scale=math.exp(par[1]))


def fit(times_, caps, dist, start=None):
    ev = np.isfinite(times_)
    t, c = times_[ev], caps[~ev]

    def nll(par):
        mass = _cdf(t, par, dist) - _cdf(t - STEP, par, dist)
        surv = 1 - _cdf(c, par, dist)
        return -np.log(np.maximum(mass, 1e-300)).sum() - np.log(np.maximum(surv, 1e-300)).sum()

    med = float(np.median(t)) if len(t) else 10000.0
    if dist == 'Exponential':
        res = optimize.minimize_scalar(lambda a: nll([a]), bounds=(math.log(100), math.log(1e7)), method='bounded')
        return [res.x], float(res.fun)
    best = None
    starts = [start] if start is not None else [[math.log(s0), math.log(max(med, 1000))] for s0 in (0.7, 1.5, 3.0)]
    for x0 in starts:
        res = optimize.minimize(nll, x0, method='Nelder-Mead',
                                options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    return list(best.x), float(best.fun)


def hazard_section(runs, add, out, rng, reps=400):
    """Pool every constant-LR advection beta=20 run, censored at its own cap."""
    rows = [r for r in runs if r['cohort'] in ('calibration', 'validation') and r['status'] == 'completed']
    rows += [r for r in add if r['stage'] == 'budget40k']
    if not rows:
        return None
    split = np.array([int(r['split_seed']) for r in rows])
    t = np.array([float(r['success_time']) if truthy(r['success_event']) else np.inf for r in rows])
    cap = np.array([float(r['max_updates']) for r in rows])
    if np.isfinite(t).sum() < 8:
        return [f'Hazard: only {int(np.isfinite(t).sum())} successes in {len(rows)} runs; no fit']
    report = [f'Hazard: {len(rows)} constant-LR runs ({int(np.isfinite(t).sum())} successes), caps '
              f'{sorted(set(cap.astype(int)))}']
    fits, table = {}, []
    for label, mask in [('pooled', np.ones(len(t), bool))] + [(f'split {i + 1}', split == s) for i, s in enumerate(SPLITS)]:
        for dist in ('Exponential', 'Gamma', 'Weibull'):
            par, value = fit(t[mask], cap[mask], dist)
            fits[(label, dist)] = par
            table.append(dict(sample=label, distribution=dist, runs=int(mask.sum()),
                              events=int(np.isfinite(t[mask]).sum()), shape=math.exp(par[0]) if dist != 'Exponential' else 1.0,
                              scale=math.exp(par[-1]), negative_log_likelihood=value,
                              AIC=2 * len(par) + 2 * value))
    # bootstrap the pooled Weibull shape (resample runs within split)
    shapes = []
    idx_by_split = [np.flatnonzero(split == s) for s in SPLITS]
    for _ in range(reps):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_split if len(ix)])
        par, _ = fit(t[idx], cap[idx], 'Weibull', start=fits[('pooled', 'Weibull')])
        shapes.append(math.exp(par[0]))
    lo, hi = np.quantile(shapes, [0.025, 0.975])
    for row in table:
        if row['sample'] == 'pooled' and row['distribution'] == 'Weibull':
            row['shape_ci_low'], row['shape_ci_high'] = float(lo), float(hi)
    write(out, 'hazard_fits', table)
    pooled = {r['distribution']: r for r in table if r['sample'] == 'pooled'}
    report.append(f"  pooled Weibull shape {pooled['Weibull']['shape']:.2f} (95% bootstrap CI {lo:.2f}-{hi:.2f}); "
                  f"AIC Exp {pooled['Exponential']['AIC']:.1f}, Gamma {pooled['Gamma']['AIC']:.1f}, "
                  f"Weibull {pooled['Weibull']['AIC']:.1f}")
    for i in range(3):
        w = next(r for r in table if r['sample'] == f'split {i + 1}' and r['distribution'] == 'Weibull')
        report.append(f"  split {i + 1}: Weibull shape {w['shape']:.2f}, events {w['events']}/{w['runs']}")
    lt = life_table(t, cap)
    write(out, 'hazard_life_table', lt)
    report.append('  life table (successes per run still unsuccessful, per 2k updates): ' +
                  ', '.join(f"{r['bin_start'] // 1000}-{r['bin_end'] // 1000}k: {r['hazard_per_bin']:.3f}" for r in lt))
    grid, F = km(t, cap)
    first = int(t[np.isfinite(t)].min())
    report.append(f'  earliest success {first:,} updates; KM P(success) at 10k {F[grid == 10000][0]:.3f}, '
                  f'20k {F[grid == 20000][0]:.3f}' + (f', 40k {F[grid == 40000][0]:.3f}' if 40000 in grid else ''))
    write(out, 'km_curve', [dict(updates=int(g), probability=float(f)) for g, f in zip(grid, F)])

    def draw(plt, size):
        fig, axes = plt.subplots(1, 2, figsize=size)
        ax = axes[0]
        ax.step(grid, F, where='post', color='black', lw=2, label='Kaplan-Meier')
        for i, dist in enumerate(('Exponential', 'Gamma', 'Weibull')):
            ax.plot(grid, _cdf(grid, fits[('pooled', dist)], dist), color=PALETTE[i], ls=['--', '-.', ':'][i], lw=1.8,
                    label=f'{dist} fit')
        ax.axvline(first, color='grey', lw=0.8, ls='-.')
        ax.text(first, 0.95, ' first success', fontsize=8, color='grey', va='top')
        ax.set(xlabel='Optimizer updates', ylabel='P(success by t)', ylim=(0, 1.02),
               title=f'Time to success ({len(t):,} runs)')
        ax.legend(frameon=False, loc='lower right', fontsize=8)
        ax = axes[1]
        mids = [(r['bin_start'] + r['bin_end']) / 2 for r in lt]
        ax.errorbar(mids, [r['hazard_per_bin'] for r in lt],
                    yerr=[[r['hazard_per_bin'] - r['ci_low'] for r in lt], [r['ci_high'] - r['hazard_per_bin'] for r in lt]],
                    fmt='o', color=PALETTE[0], capsize=3)
        ax.set(xlabel='Optimizer updates', ylabel='P(success in next 2k | none yet)', ylim=(0, None),
               title='Hazard per 2,000 updates')
        return fig
    figure(out, 'hazard', draw, size=(7.2, 3.1))
    return report


# ---------------------------------------------------------------- 2. error bands

def bands(traces, ids, until=None):
    sel = [traces[i] for i in ids if i in traces]
    steps = sel[0]['steps'] if until is None else sel[0]['steps'][sel[0]['steps'] <= until]
    M = np.vstack([s['err'][:len(steps)] for s in sel if len(s['err']) >= len(steps)])
    q = np.nanquantile(M, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    return steps, q, M.shape[0]


def error_band_section(runs, add, out):
    base = data_dir()
    report = []
    rows = [r for r in runs if r['status'] == 'completed' and r['cohort'] in ('calibration', 'validation')
            and int(r['max_updates']) == 20000]
    traces = load_traces(trace_paths(base, 'calibration') + trace_paths(base, 'validation', '*_u20000_*')) if rows else {}
    series = [('Constant LR (20k-update runs)', [r['run_id'] for r in rows], PALETTE[0], '-')]
    table = []
    ab = data_dir() / 'addendum'
    if any(r['stage'] == 'budget40k' for r in add):
        traces.update(load_traces(trace_paths(ab, 'budget40k', '*_u40000_*')))
        series.append(('Constant LR (40k-update runs)', [r['run_id'] for r in add if r['stage'] == 'budget40k'
                                                         and int(r['max_updates']) == 40000], PALETTE[2], '-'))
    if any(r['stage'] == 'decay' for r in add):
        traces.update(load_traces(trace_paths(ab, 'decay')))
        for i, cap in enumerate((20000, 10000, 5000)):
            series.append((f'Cosine decay, {cap // 1000}k-update runs', [r['run_id'] for r in add if r['stage'] == 'decay'
                                                                          and int(r['max_updates']) == cap],
                           PALETTE[1], ['-', '--', ':'][i]))
    computed = []
    for label, ids, color, ls in series:
        if not any(i in traces for i in ids):
            continue
        steps, q, n = bands(traces, ids)
        computed.append((label, steps, q, n, color, ls))
        for s in (2500, 5000, 10000, 20000, 40000):
            if s in steps:
                j = int(np.flatnonzero(steps == s)[0])
                table.append(dict(series=label, runs=n, updates=s, p10=q[0, j], p25=q[1, j], median=q[2, j],
                                  p75=q[3, j], p90=q[4, j]))
    write(out, 'error_bands', table)
    for r in table:
        report.append(f"  {r['series']}: at {r['updates']:,} updates median {100 * r['median']:.2f}% "
                      f"(IQR {100 * r['p25']:.2f}-{100 * r['p75']:.2f}%)")

    if not computed:
        return []

    def draw(plt, size):
        fig, ax = plt.subplots(figsize=size)
        for k, (label, steps, q, n, color, ls) in enumerate(computed):
            ax.plot(steps, q[2], color=color, ls=ls, lw=2, label=f'{label}, n={n}')
            if k == 0 or 'decay, 20k' in label or '40k' in label:
                ax.fill_between(steps, q[1], q[3], color=color, alpha=0.18, lw=0)
                ax.fill_between(steps, q[0], q[4], color=color, alpha=0.07, lw=0)
        ax.axhline(0.01, color='black', lw=0.8, ls='--')
        ax.text(500, 0.0105, 'success threshold (1%)', fontsize=8, va='bottom')
        ax.set_yscale('log')
        ax.set(xlabel='Optimizer updates', ylabel='Relative L2 error', ylim=(2e-3, 1.5))
        ax.legend(frameon=False, fontsize=8, loc='upper right')
        return fig
    figure(out, 'error_bands', draw, size=(6.4, 3.4))
    return ['Error bands:'] + report


# ---------------------------------------------------------------- 3. deployable error

def deployable(attempt_runs):
    """Run with the lowest final held-out residual (selectable without the exact solution)."""
    best = min(attempt_runs, key=lambda r: float(r['final_test_residual']))
    return float(best['final_rel_l2']), min(float(r['final_rel_l2']) for r in attempt_runs)


def deployable_section(rows, key, label, out, rng, reps=5000):
    """rows: completed run rows with split_seed,total_budget,k,attempt. Returns report lines."""
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r['split_seed']), int(r['total_budget']), int(r['k']), int(r['attempt']))].append(r)
    cells = defaultdict(lambda: defaultdict(list))
    for (split, B, k, a), g in groups.items():
        if len(g) == k:
            sel, orc = deployable(g)
            cells[(B, k)][split].append((sel, orc))
    table, report = [], [f'Deployable error ({label}): run kept by lowest final held-out residual']
    for (B, k) in sorted(cells):
        per_split = cells[(B, k)]
        sel = np.array([v[0] for s in per_split.values() for v in s])
        orc = np.array([v[1] for s in per_split.values() for v in s])
        base = cells.get((B, 1))
        diff_lo = diff_hi = float('nan')
        if base and k != 1:
            diffs = []
            for _ in range(reps):
                a_ = np.concatenate([rng.choice([v[0] for v in per_split[s]], len(per_split[s])) for s in per_split])
                b_ = np.concatenate([rng.choice([v[0] for v in base[s]], len(base[s])) for s in base])
                diffs.append(np.median(a_) - np.median(b_))
            diff_lo, diff_hi = np.quantile(diffs, [0.025, 0.975])
        b_med = np.median([v[0] for s in base.values() for v in s]) if base else float('nan')
        table.append(dict(sample=label, total_budget=B, k=k, attempts=len(sel), median_selected=np.median(sel),
                          p25_selected=np.quantile(sel, 0.25), p75_selected=np.quantile(sel, 0.75),
                          frac_selected_le_1pct=float(np.mean(sel <= 0.01)), frac_selected_le_2pct=float(np.mean(sel <= 0.02)),
                          median_oracle=np.median(orc), median_diff_vs_k1=np.median(sel) - b_med,
                          diff_ci_low=diff_lo, diff_ci_high=diff_hi))
        report.append(f'  B={B:,} k={k}: median {100 * np.median(sel):.2f}% (IQR {100 * np.quantile(sel, 0.25):.2f}-'
                      f'{100 * np.quantile(sel, 0.75):.2f}%), <=1%: {np.mean(sel <= 0.01):.2f}, <=2%: '
                      f'{np.mean(sel <= 0.02):.2f}; oracle median {100 * np.median(orc):.2f}%' +
                      (f'; vs k=1 {100 * (np.median(sel) - b_med):+.2f} pts (CI {100 * diff_lo:+.2f} to {100 * diff_hi:+.2f})'
                       if k != 1 and base else ''))
    write(out, f'deployable_error_{key}', table)
    return report


# ---------------------------------------------------------------- 4. addendum stages

def stage_tables(add, name, out, rng, reps=5000):
    rows = [r for r in add if r['stage'] == name]
    if not rows:
        return [], []
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r['split_seed']), int(r['total_budget']), int(r['k']), int(r['attempt']))].append(r)
    att = defaultdict(lambda: defaultdict(list))
    for (split, B, k, a), g in groups.items():
        att[k][split].append(any(truthy(r['success_event']) for r in g))
    B = int(rows[0]['total_budget'])
    table, tests, report = [], [], [f'{name} (B={B:,}):']
    for k in sorted(att):
        pooled = [x for s in att[k].values() for x in s]
        lo, hi = exact_ci(sum(pooled), len(pooled))
        per = ', '.join(f'{sum(att[k][s])}/{len(att[k][s])}' for s in SPLITS)
        table.append(dict(stage=name, total_budget=B, k=k, successes=sum(pooled), attempts=len(pooled),
                          probability=sum(pooled) / len(pooled), ci_low=lo, ci_high=hi, per_split=per))
        line = f'  k={k}: {sum(pooled)}/{len(pooled)} ({per})'
        if k != 1:
            diffs = []
            for _ in range(reps):
                a_ = np.concatenate([rng.choice(att[k][s], len(att[k][s])) for s in SPLITS])
                b_ = np.concatenate([rng.choice(att[1][s], len(att[1][s])) for s in SPLITS])
                diffs.append(a_.mean() - b_.mean())
            dlo, dhi = np.quantile(diffs, [0.025, 0.975])
            rd = sum(pooled) / len(pooled) - np.mean([x for s in att[1].values() for x in s])
            line += f'; pooled risk difference vs k=1 {rd:+.3f} (CI {dlo:+.3f} to {dhi:+.3f})'
            table[-1].update(risk_difference=rd, rd_ci_low=dlo, rd_ci_high=dhi)
            for s in SPLITS:
                a1, n1 = sum(att[k][s]), len(att[k][s])
                b1, m1 = sum(att[1][s]), len(att[1][s])
                p = stats.fisher_exact([[a1, n1 - a1], [b1, m1 - b1]])[1]
                tests.append(dict(stage=name, split_seed=s, total_budget=B, k=k, restart=f'{a1}/{n1}', long=f'{b1}/{m1}',
                                  p_value=p))
        report.append(line)
    # relapses and final errors of single runs, by cap
    for cap in sorted({int(r['max_updates']) for r in rows}, reverse=True):
        g = [r for r in rows if int(r['max_updates']) == cap]
        fe = np.array([float(r['final_rel_l2']) for r in g])
        succ = [r for r in g if truthy(r['success_event'])]
        rel = sum(truthy(r['relapsed']) for r in succ)
        report.append(f'  runs of {cap:,} updates: {len(succ)}/{len(g)} succeed, median final error '
                      f'{100 * np.median(fe):.2f}%, relapsed {rel}/{len(succ)}')
    write(out, f'{name}_success', table)
    return report, tests


def threshold_rows(add, name, out):
    """Attempt success re-derived from traces at several thresholds."""
    rows = [r for r in add if r['stage'] == name]
    if not rows:
        return []
    traces = load_traces(trace_paths(data_dir() / 'addendum', name))
    groups = defaultdict(list)
    for r in rows:
        if r['k'] != '':
            groups[(int(r['total_budget']), int(r['k']), int(r['split_seed']), int(r['attempt']))].append(r['run_id'])
    table, report = [], [f'{name} threshold sensitivity (pooled attempts):']
    for k in sorted({key[1] for key in groups}):
        line = {}
        for thr in THRESHOLDS:
            ok = [any(success_step(traces[i]['steps'], traces[i]['err'], thr) is not None for i in ids)
                  for key, ids in groups.items() if key[1] == k]
            line[thr] = (sum(ok), len(ok))
            table.append(dict(stage=name, k=k, threshold=thr, successes=sum(ok), attempts=len(ok)))
        report.append(f'  k={k}: ' + ', '.join(f'{thr:g}: {s}/{n}' for thr, (s, n) in line.items()))
    write(out, f'{name}_thresholds', table)
    return report


def burgers_section(add, out, rng, budgets=(10000, 20000, 40000), reps=2000):
    rows = [r for r in add if r['stage'] == 'burgers']
    if not rows:
        return []
    traces = load_traces(trace_paths(data_dir() / 'addendum', 'burgers'))
    ids = [r['run_id'] for r in rows]
    split = np.array([int(r['split_seed']) for r in rows])
    report = [f'Burgers: {len(rows)} runs to {max(int(r["max_updates"]) for r in rows):,} updates']
    fe = np.array([float(r['final_rel_l2']) for r in rows])
    me = np.array([float(r['min_rel_l2']) for r in rows])
    report.append(f'  final error median {100 * np.median(fe):.2f}% (IQR {100 * np.quantile(fe, 0.25):.2f}-'
                  f'{100 * np.quantile(fe, 0.75):.2f}%); best-ever median {100 * np.median(me):.2f}%')
    tr = traces[ids[0]]
    j = len(tr['steps']) - 1
    ratio = np.median([traces[i]['heldout'][j] / traces[i]['residual'][j] for i in ids])
    report.append(f'  final held-out / training residual ratio (median) {ratio:.1f}')
    table = []
    for thr in BURGERS_THRESHOLDS:
        t = np.array([success_step(traces[i]['steps'], traces[i]['err'], thr) or np.inf for i in ids], dtype=float)
        if not np.isfinite(t).any():
            report.append(f'  threshold {thr:g}: no run succeeds')
            continue
        line = []
        for B in budgets:
            for k in (1, 2, 4):
                def pred(tt):
                    F = np.mean(tt <= B // k)
                    return 1 - (1 - F) ** k
                p = pred(t)
                boot = [pred(np.concatenate([rng.choice(t[split == s], (split == s).sum()) for s in SPLITS]))
                        for _ in range(reps)]
                lo, hi = np.quantile(boot, [0.025, 0.975])
                table.append(dict(threshold=thr, total_budget=B, k=k, per_run=B // k, predicted_success=p,
                                  ci_low=lo, ci_high=hi, single_run_events=int(np.sum(t <= B // k))))
                line.append(f'B={B // 1000}k k={k}: {p:.2f}')
        report.append(f'  threshold {thr:g} (first success {int(t[np.isfinite(t)].min()):,}): ' + '; '.join(line))
    write(out, 'burgers_policies', table)
    steps, q, n = bands(traces, ids)
    write(out, 'burgers_error_bands', [dict(updates=int(s), p10=a, p25=b, median=m, p75=d, p90=e)
                                      for s, a, b, m, d, e in zip(steps, *q)][::10])
    return report


# ---------------------------------------------------------------- 5. policy simulation figure

def policy_figure(out):
    path = Path(out).parent / 'analysis' / 'policy_sim.csv'
    if not path.exists():
        return []
    rows = [r for r in read_csv(path) if r['split'] == 'pooled']
    base = next(r for r in rows if r['policy'] == 'one long run')
    p0, lo0, hi0 = (float(base[x]) for x in ('probability', 'ci_low', 'ci_high'))

    def draw(plt, size):
        fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
        for ax, k in zip(axes, (2, 4)):
            ax.axhspan(lo0, hi0, color='black', alpha=0.08, lw=0)
            ax.axhline(p0, color='black', lw=1.5, label='One run of 20k updates')
            for i, (crit, name) in enumerate((('heldout', 'Keep lowest held-out residual'),
                                              ('oracle', 'Keep lowest true error (oracle)'),
                                              ('random', 'Keep a random one'))):
                g = sorted((int(r['t0']), float(r['probability'])) for r in rows
                           if r['policy'] != 'one long run' and int(r['k']) == k and r['criterion'] == crit)
                ax.plot([x for x, _ in g], [y for _, y in g], marker='o', ms=4, color=PALETTE[i],
                        ls=['-', '--', ':'][i], label=name)
            ax.set(xlabel='Screening length $t_0$ (updates per seed)', title=f'Screen {k} seeds, continue the best',
                   ylim=(0, 0.6))
        axes[0].set_ylabel('P(success), B = 20,000')
        axes[0].legend(frameon=False, fontsize=7.5, loc='lower left')
        return fig
    figure(out, 'select_and_continue', draw, size=(7.2, 3.1))
    best = max((r for r in rows if r['policy'] != 'one long run' and r['criterion'] in ('heldout', 'train')),
               key=lambda r: float(r['probability']))
    return [f"Select-and-continue: best practical policy k={best['k']} t0={best['t0']} ({best['criterion']}) "
            f"{float(best['probability']):.3f} vs one long run {p0:.3f} ({lo0:.3f}-{hi0:.3f})"]


# ---------------------------------------------------------------- main

def analyze(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261209)
    runs, add = original_runs(), addendum_runs()
    report = ['PINN follow-up analysis (exploratory)', f'addendum runs found: {len(add)}']
    report += hazard_section(runs, add, out, rng) or []
    report += error_band_section(runs, add, out)
    val = [r for r in runs if r['cohort'] == 'validation' and r['status'] == 'completed']
    report += deployable_section(val, 'validation', 'original validation, constant LR', out, rng)
    tests = []
    for name in ('decay', 'budget40k'):
        lines, t = stage_tables(add, name, out, rng)
        report += lines
        tests += t
        report += threshold_rows(add, name, out)
        g = [r for r in add if r['stage'] == name]
        if g:
            report += deployable_section(g, name, name, out, rng)
    if tests:
        for t, p in zip(tests, holm([t['p_value'] for t in tests])):
            t['p_holm'] = float(p)
        write(out, 'addendum_tests', tests)
        report.append('Addendum Fisher tests (Holm over all addendum tests): ' + '; '.join(
            f"{t['stage']} s{SPLITS.index(t['split_seed']) + 1} k={t['k']}: {t['restart']} vs {t['long']} p={t['p_holm']:.3g}"
            for t in tests))
    report += burgers_section(add, out, rng)
    report += lbfgs_section(lbfgs_runs(), out, rng)
    report += policy_figure(out)
    (out / 'followup_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='output/pinn/followup')
    analyze(p.parse_args().out)


if __name__ == '__main__':
    main()
