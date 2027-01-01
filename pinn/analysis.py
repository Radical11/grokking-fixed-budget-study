"""Statistics and figures for the PINN fixed-budget study (pre-specified in docs/PINN_PROTOCOL.md).

Mirrors analysis/paper_v2.R: exact intervals, frozen-prediction checks with independent
bootstraps, 12 Holm-adjusted Fisher exact tests, censored timing fits, plus the GPU and
grokking panels. Works on partial data: each section runs only when its inputs exist.

    python -m pinn.analysis                     # reads $PINN_DATA (default data/pinn)
    python -m pinn.analysis --out output/pinn   # choose where tables/figures go
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from .study import data_dir, load, read_csv, write_csv

PALETTE = ['#175F96', '#B5562B', '#253F50', '#6A8E3B']


# ---------------------------------------------------------------- helpers

def exact_ci(successes, n, level=0.95):
    a = 1 - level
    low = 0.0 if successes == 0 else stats.beta.ppf(a / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else stats.beta.ppf(1 - a / 2, successes + 1, n - successes)
    return float(low), float(high)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def truthy(v):
    return v in (True, 'True', 'true', '1')


def times(rows):
    """Success times with unfinished runs as +inf (kept in the denominator)."""
    return np.array([float(r['success_time']) if truthy(r['success_event']) else np.inf for r in rows])


def qci(x):
    return tuple(float(v) for v in np.quantile(x, [0.025, 0.975]))


def figure(out, name, draw, size=(7.6, 4.6)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    from matplotlib.ticker import FuncFormatter
    fig = draw(plt, size)
    for ax in fig.axes:  # "10k" instead of crowded "10000" on update axes
        if 'updates' in ax.get_xlabel().lower():
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}k' if v else '0'))
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def write(out, name, rows):
    if rows:
        write_csv(out / f'{name}.csv', rows, list(rows[0]))


# ---------------------------------------------------------------- sections

def explore_section(c, runs, out):
    rows = [r for r in runs if r['cohort'] == 'explore' and r['status'] == 'completed']
    if not rows:
        return None
    table = []
    for beta in c['beta_candidates']:
        g = [r for r in rows if float(r['beta']) == float(beta)]
        if not g:
            continue
        t = times(g)
        s = int(np.isfinite(t).sum())
        lo, hi = exact_ci(s, len(g))
        table.append(dict(beta=beta, n=len(g), successes=s, success_fraction=s / len(g), ci_low=lo, ci_high=hi,
                          median_success_time=float(np.median(t[np.isfinite(t)])) if s else '',
                          median_final_rel_l2=float(np.median([float(r['final_rel_l2']) for r in g if r['final_rel_l2'] != '']))))
    write(out, 'explore', table)

    def draw(plt, size):
        fig, ax = plt.subplots(figsize=size)
        b = [t['beta'] for t in table]
        p = np.array([t['success_fraction'] for t in table])
        err = np.array([[t['success_fraction'] - t['ci_low'] for t in table], [t['ci_high'] - t['success_fraction'] for t in table]])
        ax.errorbar(b, p, yerr=err, fmt='o-', color=PALETTE[0], capsize=4)
        if c['beta'] is not None:
            ax.axvline(c['beta'], color='grey', ls=':', label=f"chosen beta = {c['beta']:g}")
            ax.legend(frameon=False)
        ax.set(xlabel='Advection speed beta', ylabel=f"P(success within {c['calibration_cap']:,} updates)", ylim=(-0.03, 1.05),
               title=f"Explore: {table[0]['n']} runs per beta (exact 95% CI)")
        return fig
    figure(out, 'explore', draw)
    return table


def completion(t, grid):
    return np.array([(t <= g).mean() for g in grid])


def calibration_section(c, runs, out):
    rows = [r for r in runs if r['cohort'] == 'calibration' and r['status'] == 'completed']
    if not rows:
        return None
    cap, step = c['calibration_cap'], c['eval_every']
    grid = np.arange(0, cap + step, step)
    stats_rows, curves = [], []
    for split in c['split_seeds']:
        g = [r for r in rows if int(r['split_seed']) == split]
        t = times(g)
        u = np.minimum(t, cap)
        s = int(np.isfinite(t).sum())
        lo, hi = exact_ci(s, len(g))
        stats_rows.append(dict(split_seed=split, n=len(g), events=s, censored=len(g) - s, probability=s / len(g),
                               ci_low=lo, ci_high=hi, mean_capped_time=float(u.mean()), median_capped_time=float(np.median(u)),
                               relapsed=sum(truthy(r['relapsed']) for r in g)))
        for time_, f in zip(grid, completion(t, grid)):
            curves.append(dict(split_seed=split, time=int(time_), n=len(g), probability=float(f)))
    write(out, 'calibration_statistics', stats_rows)
    write(out, 'completion_curves', curves)

    def draw(plt, size):
        fig, ax = plt.subplots(figsize=size)
        for i, split in enumerate(c['split_seeds']):
            g = [x for x in curves if x['split_seed'] == split]
            ax.step([x['time'] for x in g], [x['probability'] for x in g], where='post', color=PALETTE[i], lw=2,
                    ls=['-', '--', ':'][i], label=f'Split {i + 1}')
        if c['budgets']:
            per_run = sorted({b // k for b in c['budgets'] for k in c['policies']})
            for v in per_run:
                ax.axvline(v, color='grey', lw=0.6, alpha=0.6)
        ax.set(xlabel='Optimizer updates', ylabel='P(success by this many updates)', ylim=(0, 1.02),
               title=f"Calibration completion curves (beta = {c['beta']:g}, n = {c['calibration_per_split']} per split)")
        ax.legend(frameon=False, loc='lower right')
        return fig
    figure(out, 'completion_curves', draw)
    return rows


def policy_section(c, cal, attempts, frozen, out, rng):
    done = [a for a in attempts if a['status'] == 'completed']
    if not done or not cal:
        return None, None
    B_ = c['bootstrap_resamples']
    comparison, risks = [], []
    for split in c['split_seeds']:
        t_cal = times([r for r in cal if int(r['split_seed']) == split])
        for budget in c['budgets']:
            one = np.array([truthy(a['success']) for a in done if int(a['split_seed']) == split and int(a['total_budget']) == budget and int(a['k']) == 1])
            for k in c['policies']:
                obs = np.array([truthy(a['success']) for a in done if int(a['split_seed']) == split
                                and int(a['total_budget']) == budget and int(a['k']) == k])
                if not len(obs):
                    continue
                f = float((t_cal <= budget // k).mean())
                predicted = 1 - (1 - f) ** k
                fz = [x for x in frozen if int(x['split_seed']) == split and int(x['total_budget']) == budget and int(x['k']) == k]
                if fz and abs(float(fz[0]['predicted_success']) - predicted) > 1e-12:
                    raise AssertionError('Recomputed prediction differs from the frozen prediction.')
                pc = [1 - (1 - v) ** k for v in exact_ci(int(round(f * len(t_cal))), len(t_cal))]
                oc = exact_ci(int(obs.sum()), len(obs))
                tb = t_cal[rng.integers(0, len(t_cal), (B_, len(t_cal)))]
                fb = (tb <= budget // k).mean(1)
                ob = obs[rng.integers(0, len(obs), (B_, len(obs)))].mean(1)
                dc = qci((1 - (1 - fb) ** k) - ob)
                comparison.append(dict(split_seed=split, total_budget=budget, k=k, per_run_budget=budget // k, n=len(obs),
                                       successes=int(obs.sum()), observed_probability=float(obs.mean()), ci_low=oc[0], ci_high=oc[1],
                                       predicted_probability=predicted, predicted_ci_low=pc[0], predicted_ci_high=pc[1],
                                       prediction_minus_observation=predicted - float(obs.mean()),
                                       difference_ci_low=dc[0], difference_ci_high=dc[1], frozen=bool(fz)))
                if k != 1 and len(one):
                    table = [[int(obs.sum()), int((~obs).sum())], [int(one.sum()), int((~one).sum())]]
                    identical = (table[0][0] + table[1][0] == 0) or (table[0][1] + table[1][1] == 0)
                    p = 1.0 if identical else float(stats.fisher_exact(table, alternative='two-sided').pvalue)
                    rb = obs[rng.integers(0, len(obs), (B_, len(obs)))].mean(1) - one[rng.integers(0, len(one), (B_, len(one)))].mean(1)
                    rc = qci(rb)
                    risks.append(dict(split_seed=split, total_budget=budget, k=k, n_restart=len(obs), n_long=len(one),
                                      restart_successes=int(obs.sum()), long_successes=int(one.sum()),
                                      risk_difference=float(obs.mean() - one.mean()), ci_low=rc[0], ci_high=rc[1], p_value=p,
                                      method='All outcomes identical; p = 1' if identical else 'Two-sided Fisher exact'))
    if risks:
        for r, adj in zip(risks, holm([r['p_value'] for r in risks])):
            r['p_holm'] = float(adj)
            r['family_size'] = len(risks)
    write(out, 'policy_statistics', comparison)
    write(out, 'risk_differences', risks)
    splits = c['split_seeds']

    def draw_policy(plt, size):
        fig, axes = plt.subplots(len(c['budgets']), len(splits), figsize=(9, 6), sharey=True, squeeze=False)
        for i, budget in enumerate(c['budgets']):
            for j, split in enumerate(splits):
                ax = axes[i][j]
                g = sorted((x for x in comparison if x['split_seed'] == split and x['total_budget'] == budget), key=lambda x: x['k'])
                xs = np.arange(len(g))
                ax.errorbar(xs - 0.08, [x['observed_probability'] for x in g],
                            yerr=[[x['observed_probability'] - x['ci_low'] for x in g], [x['ci_high'] - x['observed_probability'] for x in g]],
                            fmt='o', color=PALETTE[0], capsize=3, label='Observed')
                ax.errorbar(xs + 0.08, [x['predicted_probability'] for x in g],
                            yerr=[[x['predicted_probability'] - x['predicted_ci_low'] for x in g], [x['predicted_ci_high'] - x['predicted_probability'] for x in g]],
                            fmt='s', mfc='white', color=PALETTE[1], capsize=3, label='Frozen prediction')
                ax.set_xticks(xs, [str(x['k']) for x in g])
                ax.set(ylim=(-0.03, 1.05), title=f'Split {j + 1} | B = {budget:,}')
                if i == len(c['budgets']) - 1:
                    ax.set_xlabel('Runs per attempt (k)')
                if j == 0:
                    ax.set_ylabel('P(attempt succeeds)')
        axes[0][0].legend(frameon=False, fontsize=8)
        return fig
    figure(out, 'policy_validation', draw_policy)

    if risks:
        def draw_risk(plt, size):
            fig, ax = plt.subplots(figsize=(7.6, 0.45 * len(risks) + 1.4))
            y = np.arange(len(risks))[::-1]
            ax.errorbar([r['risk_difference'] for r in risks], y,
                        xerr=[[r['risk_difference'] - r['ci_low'] for r in risks], [r['ci_high'] - r['risk_difference'] for r in risks]],
                        fmt='o', color=PALETTE[0], capsize=3)
            ax.axvline(0, color='grey', ls='--')
            ax.set_yticks(y, [f"S{splits.index(r['split_seed']) + 1} / B={r['total_budget'] // 1000}k / {r['k']} vs 1"
                              + (' *' if r['p_holm'] < 0.05 else '') for r in risks])
            ax.set(xlim=(-1, 1), xlabel='Success probability: restarts minus one long run',
                   title='Restarts vs one run (bootstrap 95% CI; * Holm p < 0.05)')
            return fig
        figure(out, 'risk_differences', draw_risk)
    return comparison, risks


SENSITIVITY_THRESHOLDS = (0.005, 0.01, 0.02, 0.05)


def threshold_sensitivity(c, runs, attempts, out):
    """Secondary, descriptive: attempt success re-derived from saved traces at other error thresholds."""
    from .protocol import endpoints
    val = [r for r in runs if r['cohort'] == 'validation' and r['status'] == 'completed']
    if not val:
        return None
    hit = {}
    for batch in sorted({r['batch_id'] for r in val}):
        traces = {}
        for t in read_csv(data_dir() / 'runs' / 'validation' / batch / 'trace.csv'):
            traces.setdefault(t['run_id'], []).append(t)
        for run_id, tr in traces.items():
            for thr in SENSITIVITY_THRESHOLDS:
                hit[run_id, thr] = endpoints(tr, thr, c['fit_threshold'], c['consecutive'])[0] is not None
    table = []
    for split in c['split_seeds']:
        for budget in c['budgets']:
            for k in c['policies']:
                cell = [a for a in attempts if a['status'] == 'completed' and int(a['split_seed']) == split
                        and int(a['total_budget']) == budget and int(a['k']) == k]
                if not cell:
                    continue
                for thr in SENSITIVITY_THRESHOLDS:
                    s = sum(any(hit[i, thr] for i in a['run_ids'].split(';')) for a in cell)
                    lo, hi = exact_ci(s, len(cell))
                    table.append(dict(split_seed=split, total_budget=budget, k=k, threshold=thr, n=len(cell),
                                      successes=s, probability=s / len(cell), ci_low=lo, ci_high=hi))
    write(out, 'threshold_sensitivity', table)

    def draw(plt, size):
        fig, axes = plt.subplots(1, len(c['budgets']), figsize=(9, 3.8), sharey=True, squeeze=False)
        for j, budget in enumerate(c['budgets']):
            ax = axes[0][j]
            for i, k in enumerate(c['policies']):
                g = [x for x in table if x['total_budget'] == budget and x['k'] == k]
                thr = list(SENSITIVITY_THRESHOLDS)
                s = [sum(x['successes'] for x in g if x['threshold'] == t) for t in thr]
                n = [sum(x['n'] for x in g if x['threshold'] == t) for t in thr]
                ax.semilogx(thr, np.array(s) / np.array(n), 'o-', color=PALETTE[i], label=f'k = {k}')
            ax.axvline(c['success_threshold'], color='grey', ls=':')
            ax.set(xlabel='Success threshold (relative L2 error)', title=f'B = {budget:,} (3 splits pooled)', ylim=(-0.03, 1.05))
            if j == 0:
                ax.set_ylabel('P(attempt succeeds)')
        axes[0][0].legend(frameon=False)
        fig.suptitle('Threshold sensitivity (descriptive; primary threshold dotted)')
        return fig
    figure(out, 'threshold_sensitivity', draw)
    return table


def timing_fits(c, cal, out):
    split = c['split_seeds'][0]
    t = times([r for r in cal if int(r['split_seed']) == split])
    events = t[np.isfinite(t)]
    if len(events) < 8:
        return None
    cap, step = c['calibration_cap'], c['eval_every']
    shift = (c['consecutive'] - 1) * step  # earliest possible confirmation

    def cdf(x, par, dist):
        z = np.maximum(0.0, x - shift)
        if dist == 'Exponential':
            return stats.expon.cdf(z, scale=1 / math.exp(par[0]))
        if dist == 'Gamma':
            return stats.gamma.cdf(z, a=math.exp(par[0]), scale=math.exp(par[1]))
        return stats.weibull_min.cdf(z, c=math.exp(par[0]), scale=math.exp(par[1]))

    def nll(par, dist):
        mass = cdf(events, par, dist) - cdf(events - step, par, dist)
        survival = 1 - cdf(np.array([cap]), par, dist)[0]
        return -np.log(np.maximum(mass, 1e-300)).sum() - (len(t) - len(events)) * math.log(max(survival, 1e-300))

    rows, fits = [], {}
    median = float(np.median(events)) - shift
    for dist in ('Exponential', 'Gamma', 'Weibull'):
        if dist == 'Exponential':
            res = optimize.minimize_scalar(lambda a: nll([a], dist), bounds=(math.log(1 / (cap * 1000)), 0.0), method='bounded')
            par, value, ok = [res.x], res.fun, res.success
        else:
            res = optimize.minimize(nll, [math.log(2), math.log(max(median, step) / 2)], args=(dist,), method='Nelder-Mead',
                                    options=dict(maxiter=3000))
            par, value, ok = list(res.x), res.fun, res.success
        fits[dist] = par
        rows.append(dict(distribution=dist, n=len(t), events=len(events), censored=len(t) - len(events), converged=bool(ok),
                         parameter_1=math.exp(par[0]), parameter_2=math.exp(par[1]) if len(par) > 1 else '',
                         negative_log_likelihood=float(value), AIC=2 * len(par) + 2 * float(value)))
    write(out, 'distribution_fits', rows)

    def draw(plt, size):
        fig, ax = plt.subplots(figsize=size)
        grid = np.arange(0, cap + step, step)
        ax.step(grid, completion(t, grid), where='post', color='black', lw=2, label='Empirical (split 1)')
        for i, (dist, par) in enumerate(fits.items()):
            ax.plot(grid, cdf(grid, par, dist), color=PALETTE[i], ls=['--', '-.', ':'][i], lw=2, label=dist)
        ax.set(xlabel='Optimizer updates', ylabel='P(success)', ylim=(0, 1.02),
               title='Censored timing fits (calibration, split 1)')
        ax.legend(frameon=False, loc='lower right')
        return fig
    figure(out, 'distribution_fits', draw)
    return rows


def grok_section(c, runs, out):
    rows = [r for r in runs if r['cohort'] == 'grok' and r['status'] == 'completed']
    if not rows:
        return None
    cells = []
    for ncol in c['grok_collocation']:
        for wd in c['grok_weight_decays']:
            g = [r for r in rows if int(r['n_collocation']) == ncol and float(r['weight_decay']) == float(wd)]
            if not g:
                continue
            fit = [float(r['fit_time']) for r in g if truthy(r['fit_event'])]
            succ = [float(r['success_time']) for r in g if truthy(r['success_event'])]
            delay = [float(r['delay']) for r in g if r['delay'] != '']
            memorised = sum(truthy(r['fit_event']) and not truthy(r['success_event']) for r in g)
            cells.append(dict(n_collocation=ncol, weight_decay=wd, n=len(g), fit_events=len(fit), success_events=len(succ),
                              fit_without_success=memorised,
                              median_fit_time=float(np.median(fit)) if fit else '',
                              median_success_time=float(np.median(succ)) if succ else '',
                              median_delay=float(np.median(delay)) if delay else '', max_delay=max(delay) if delay else '',
                              median_final_rel_l2=float(np.median([float(r['final_rel_l2']) for r in g if r['final_rel_l2'] != ''])),
                              median_final_test_residual=float(np.median([float(r['final_test_residual']) for r in g if r['final_test_residual'] != '']))))
    # Threshold-free memorisation signal: held-out residual / training residual over time.
    gap = {}
    for batch in sorted({r['batch_id'] for r in rows}):
        for t in read_csv(data_dir() / 'runs' / 'grok' / batch / 'trace.csv'):
            if t['test_residual'] and t['residual_loss'] and float(t['residual_loss']) > 0:
                gap.setdefault(t['run_id'], []).append((int(t['step']), float(t['test_residual']) / float(t['residual_loss'])))
    by_run = {r['run_id']: r for r in rows}
    for cell in cells:
        ids = [i for i in gap if int(by_run[i]['n_collocation']) == cell['n_collocation']
               and float(by_run[i]['weight_decay']) == float(cell['weight_decay'])]
        if ids:
            cell['median_final_gap_ratio'] = float(np.median([gap[i][-1][1] for i in ids]))
            cell['median_max_gap_ratio'] = float(np.median([max(v for _, v in gap[i] if _ > 0) for i in ids]))
    write(out, 'grok_cells', cells)

    def draw_gap(plt, size):
        fig, axes = plt.subplots(1, len(c['grok_collocation']), figsize=(9, 4), sharey=True, squeeze=False)
        for j, ncol in enumerate(c['grok_collocation']):
            ax = axes[0][j]
            for i, wd in enumerate(c['grok_weight_decays']):
                ids = [k for k in gap if int(by_run[k]['n_collocation']) == ncol and float(by_run[k]['weight_decay']) == float(wd)]
                if not ids:
                    continue
                series = [dict(gap[k]) for k in ids]  # runs that went non-finite simply drop out
                steps = sorted({s for d in series for s in d})
                med = [float(np.median([d[s] for d in series if s in d])) for s in steps]
                ax.semilogy(steps, med, color=PALETTE[i % 4], label=f'wd = {wd:g}')
            ax.axhline(1, color='grey', ls=':', lw=0.8)
            ax.set(xlabel='Optimizer updates', title=f'{ncol} collocation points')
            if j == 0:
                ax.set_ylabel('Held-out / training residual (median)')
        axes[0][0].legend(frameon=False, fontsize=8)
        fig.suptitle('Memorisation check: ratio >> 1 means the PDE is satisfied only at training points')
        return fig
    if gap:
        figure(out, 'grok_residual_gap', draw_gap)

    def draw(plt, size):
        fig, axes = plt.subplots(1, len(c['grok_collocation']), figsize=(9, 4.2), sharey=True, squeeze=False)
        for j, ncol in enumerate(c['grok_collocation']):
            ax = axes[0][j]
            for i, wd in enumerate(c['grok_weight_decays']):
                g = [r for r in rows if int(r['n_collocation']) == ncol and float(r['weight_decay']) == float(wd)]
                fx = [float(r['fit_time']) if truthy(r['fit_event']) else c['grok_cap'] * 1.05 for r in g]
                sy = [float(r['success_time']) if truthy(r['success_event']) else c['grok_cap'] * 1.05 for r in g]
                ax.scatter(fx, sy, s=22, color=PALETTE[i % 4], marker='osD^'[i % 4], alpha=0.8, label=f'wd = {wd:g}')
            lim = c['grok_cap'] * 1.1
            ax.plot([0, lim], [0, lim], color='grey', lw=0.8, ls='--')
            ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Fit time (training loss <= threshold)',
                   title=f'{ncol} collocation points')
            if j == 0:
                ax.set_ylabel(f"Success time (rel. L2 <= {c['success_threshold']:g})")
        axes[0][0].legend(frameon=False, fontsize=8, loc='lower right')
        fig.suptitle('Delayed generalisation check: points far above the diagonal = grokking-like; edges = never reached')
        return fig
    figure(out, 'grok_delays', draw)
    return cells


def gpu_section(c, runs, attempts, out):
    result = {}
    bench = sorted(data_dir().glob('benchmark_*.csv'))
    rows = [r for p in bench for r in read_csv(p)]
    if rows:
        write(out, 'benchmark', rows)

        def draw(plt, size):
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
            for i, dev in enumerate(sorted({r['device_name'] for r in rows})):
                g = sorted((r for r in rows if r['device_name'] == dev), key=lambda r: int(r['members']))
                e = [int(r['members']) for r in g]
                a1.loglog(e, [float(r['member_updates_per_second']) for r in g], 'o-', color=PALETTE[i], label=dev[:30])
                a2.semilogx(e, [float(r['seconds_per_step']) * 1e3 for r in g], 'o-', color=PALETTE[i])
            a1.set(xlabel='Independent runs trained together (E)', ylabel='Run-updates per second', title='Throughput')
            a2.set(xlabel='Independent runs trained together (E)', ylabel='Milliseconds per update step', title='Cost of one step', ylim=(0, None))
            a1.legend(frameon=False, fontsize=8)
            return fig
        figure(out, 'gpu_benchmark', draw)
        result['benchmark'] = rows
    val = [r for r in runs if r['cohort'] == 'validation' and r['status'] == 'completed']
    if val:
        share = {r['run_id']: float(r['batch_elapsed_seconds']) / int(r['batch_members']) for r in val}
        cells = {}
        for a in attempts:
            if a['status'] == 'completed':
                cells.setdefault((int(a['total_budget']), int(a['k'])), []).append(sum(share[i] for i in a['run_ids'].split(';')))
        table = [dict(total_budget=b, k=k, attempts=len(v), mean_device_seconds_per_attempt=float(np.mean(v)),
                      device=val[0]['device_name']) for (b, k), v in sorted(cells.items())]
        write(out, 'validation_device_seconds', table)
        result['validation_seconds'] = table
    return result


def example_traces(c, runs, out):
    rows = [r for r in runs if r['cohort'] == 'calibration' and r['status'] == 'completed'
            and int(r['split_seed']) == c['split_seeds'][0]]
    if not rows:
        return None
    ok = [r for r in rows if truthy(r['success_event'])]
    bad = [r for r in rows if not truthy(r['success_event'])]
    picks = []
    if ok:
        picks.append(('Succeeds', sorted(ok, key=lambda r: float(r['success_time']))[len(ok) // 2]))
    if bad:
        picks.append(('Fails', sorted(bad, key=lambda r: float(r['final_rel_l2'] or 'inf'))[len(bad) // 2]))
    traces = {}
    for label, r in picks:
        path = data_dir() / 'runs' / 'calibration' / r['batch_id'] / 'trace.csv'
        traces[label] = [t for t in read_csv(path) if t['run_id'] == r['run_id']]

    def draw(plt, size):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
        for i, (label, tr) in enumerate(traces.items()):
            s = [int(t['step']) for t in tr]
            a1.semilogy(s, [float(t['rel_l2'] or 'nan') for t in tr], color=PALETTE[i], label=label)
            a2.semilogy(s, [float(t['train_loss'] or 'nan') for t in tr], color=PALETTE[i], label=label)
        a1.axhline(c['success_threshold'], color='grey', ls=':')
        a2.axhline(c['fit_threshold'], color='grey', ls=':')
        a1.set(xlabel='Optimizer updates', ylabel='Relative L2 error', title='Solution error')
        a2.set(xlabel='Optimizer updates', ylabel='Training loss', title='PINN loss')
        a1.legend(frameon=False)
        return fig
    figure(out, 'example_traces', draw)
    return picks


def solution_snapshots(c, runs, out):
    """Exact solution vs a successful and a failed calibration network (needs checkpoints)."""
    import torch
    from .model import EnsembleMLP
    from .pde import Advection
    rows = [r for r in runs if r['cohort'] == 'calibration' and r['status'] == 'completed'
            and int(r['split_seed']) == c['split_seeds'][0]]
    if not rows:
        return None
    batch = rows[0]['batch_id']
    ckpt = data_dir() / 'runs' / 'calibration' / batch / 'checkpoint.pt'
    if not ckpt.exists():
        return None
    cfg = json.loads((ckpt.parent / 'config.json').read_text(encoding='utf-8'))
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    problem = Advection(cfg['beta'])
    model = EnsembleMLP([m['init_seed'] for m in cfg['members']], cfg['width'], cfg['depth'], problem.lower, problem.upper)
    model.load_state_dict(state['model'])
    x, t, U = problem.reference(257, 101)
    T, X = np.meshgrid(t, x, indexing='ij')
    grid = torch.tensor(np.stack((X.ravel(), T.ravel()), -1), dtype=torch.float32)
    with torch.no_grad():
        pred = model(grid.expand(model.members, -1, -1)).numpy().reshape(model.members, *U.shape)
    ids = [m['run_id'] for m in cfg['members']]
    final = {r['run_id']: r for r in rows if r['batch_id'] == batch}
    order = sorted(range(len(ids)), key=lambda i: float(final[ids[i]]['final_rel_l2'] or 'inf'))
    panels = [('Exact solution', U), (f'Best PINN (rel. L2 {float(final[ids[order[0]]]["final_rel_l2"]):.3f})', pred[order[0]]),
              (f'Worst PINN (rel. L2 {float(final[ids[order[-1]]]["final_rel_l2"]):.3f})', pred[order[-1]])]

    def draw(plt, size):
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
        for ax, (title, Z) in zip(axes, panels):
            im = ax.imshow(Z, origin='lower', aspect='auto', extent=[x[0], x[-1], t[0], t[-1]], cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set(title=title, xlabel='x')
        axes[0].set_ylabel('t')
        fig.colorbar(im, ax=axes, shrink=0.85, label='u(x, t)')
        return fig
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = draw(plt, None)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'solution_snapshots.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return True


def analyze(out=None):
    c = load()
    out = Path(out) if out else data_dir() / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(c['analysis_seed'])
    runs = read_csv(data_dir() / 'run_summary.csv') if (data_dir() / 'run_summary.csv').exists() else []
    attempts = read_csv(data_dir() / 'attempt_summary.csv') if (data_dir() / 'attempt_summary.csv').exists() else []
    frozen = read_csv(data_dir() / 'frozen_predictions.csv') if (data_dir() / 'frozen_predictions.csv').exists() else []
    report = ['PINN fixed-budget study analysis', f"beta = {c['beta']}, budgets = {c['budgets']}"]
    if explore_section(c, runs, out):
        report.append('explore: done')
    cal = calibration_section(c, runs, out) if c['beta'] is not None else None
    if cal:
        report.append(f'calibration: {len(cal)} runs')
        example_traces(c, runs, out)
        if solution_snapshots(c, runs, out):
            report.append('solution snapshots: done')
        if timing_fits(c, cal, out):
            report.append('timing fits: done')
    if cal and attempts:
        comparison, risks = policy_section(c, cal, attempts, frozen, out, rng)
        if comparison:
            report.append(f"validation: {len(comparison)} cells; frozen predictions used: {all(x['frozen'] for x in comparison)}")
        if threshold_sensitivity(c, runs, attempts, out):
            report.append('threshold sensitivity: done')
        for r in risks or []:
            report.append(f"  split {r['split_seed']} B={r['total_budget']} k={r['k']} vs 1: {r['restart_successes']}/{r['n_restart']} vs "
                          f"{r['long_successes']}/{r['n_long']}, Fisher p={r['p_value']:.4f}, Holm p={r['p_holm']:.4f}")
    if grok_section(c, runs, out):
        report.append('grok sweep: done')
    if gpu_section(c, runs, attempts, out):
        report.append('GPU timing: done')
    (out / 'analysis_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))
    print(f'Outputs in {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=None)
    analyze(p.parse_args().out)


if __name__ == '__main__':
    main()
