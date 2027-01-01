"""Analysis of the difficulty sweep (docs/PINN_SWEEP.md): one row per stage, difficulty value and threshold.

For each group of runs it reports:
  - the Kaplan-Meier completion curve F(t) (runs cut by the session guard are censored);
  - the first and median time to success;
  - a censored Weibull fit (shape > 1 means a rising hazard) with a bootstrap CI stratified by split,
    and its AIC advantage over the exponential;
  - predicted restart policies F_k(B) = 1 - (1 - F(B/k))^k at every budget, and the largest gain and
    loss of k = 2 and k = 4 over one run, with bootstrap CIs.

    python -m pinn.sweep_analysis --out output/pinn/sweep
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .followup import SPLITS, STEP, fit, km, load_traces
from .policy_sim import success_step
from .study import read_csv
from .sweep import root, sweep_config

UNITS = {'adam': 'updates', 'lbfgs': 'evaluations'}


def load_stage(stage):
    """Rows of finished or paused runs, with their traces (Adam batches, or L-BFGS member files)."""
    rows = [r for r in read_csv(root() / 'run_summary.csv') if r['stage'] == stage and r['status'] in ('completed', 'paused')]
    base = root() / 'runs' / stage
    traces = load_traces(sorted(base.glob('*/trace.csv')))
    missing = {r['run_id'] for r in rows} - set(traces)
    for p in base.glob('*/lbfgs/*.json'):  # unfinished L-BFGS batches keep per-member traces only
        d = json.loads(p.read_text(encoding='utf-8'))
        if d['run_id'] in missing:
            tr = d['trace']
            traces[d['run_id']] = dict(steps=np.array([int(r[1]) for r in tr]),
                                       err=np.array([np.nan if r[7] is None else float(r[7]) for r in tr]))
    return [r for r in rows if r['run_id'] in traces], traces


def times(rows, traces, threshold, final=False):
    """Success times (inf if none) and censoring times at a threshold.

    By default (the pre-specified analysis) a run without success is censored at its last check. An
    L-BFGS run that stopped before its cap (a stalled line search, or a non-finite loss) has stopped for
    good, so with final=True it is instead censored at its cap: it is known not to succeed within the
    budget. This was added after the first sweep's results were seen (docs/PINN_SWEEP2.md)."""
    t, c = [], []
    for r in rows:
        tr = traces[r['run_id']]
        s = success_step(tr['steps'], tr['err'], threshold)
        t.append(float(s) if s is not None else math.inf)
        c.append(float(r['max_updates']) if final and s is None else float(tr['steps'][-1]))
    return np.array(t), np.array(c)


def policy_curves(t, c, ks=(1, 2, 4)):
    """F_k(B) on budgets that every k divides on the evaluation grid, up to the common cap."""
    grid, F = km(t, c)
    # Budgets up to the earliest censoring of a run that has not succeeded (a successful run's later
    # censoring, e.g. an L-BFGS stall after success, does not limit what is known).
    open_ = ~np.isfinite(t)
    cap = int(np.min(c[open_])) if open_.any() else int(np.max(c))
    step = STEP * int(np.lcm.reduce(ks))
    budgets = np.arange(step, cap + 1, step)
    look = dict(zip(grid.tolist(), F.tolist()))
    return budgets, {k: np.array([1 - (1 - look[int(B // k)]) ** k for B in budgets]) for k in ks}


def gains(t, c):
    budgets, F = policy_curves(t, c)
    out = {}
    for k in (2, 4):
        d = F[k] - F[1]
        out[k] = (float(d.max()), int(budgets[d.argmax()]), float(d.min()), int(budgets[d.argmin()]))
    return out


def resample(t, c, split, rng):
    idx = np.concatenate([rng.choice(np.flatnonzero(split == s), (split == s).sum()) for s in np.unique(split)])
    return t[idx], c[idx]


def summarise(rows, traces, threshold, rng, reps, final=False):
    t, c = times(rows, traces, threshold, final)
    split = np.array([int(r['split_seed']) for r in rows])
    ev = np.isfinite(t)
    grid, F = km(t, c)
    out = dict(n=len(t), events=int(ev.sum()), cap=int(np.max(c)), censored_early=int(np.sum(~ev & (c < c.max()))),
               success_by_cap=float(F[-1]), first_success=int(t[ev].min()) if ev.any() else '',
               median_success=int(grid[np.argmax(F >= 0.5)]) if F[-1] >= 0.5 else '',
               weibull_shape='', shape_ci_low='', shape_ci_high='', weibull_scale='', aic_weibull_minus_exp='')
    if ev.sum() >= 5:
        par, nll_w = fit(t, c, 'Weibull')
        _, nll_e = fit(t, c, 'Exponential')
        shapes = []
        for _ in range(reps):
            tb, cb = resample(t, c, split, rng)
            if np.isfinite(tb).sum() >= 3:
                shapes.append(math.exp(fit(tb, cb, 'Weibull', start=par)[0][0]))
        lo, hi = np.quantile(shapes, [0.025, 0.975]) if shapes else ('', '')
        out.update(weibull_shape=math.exp(par[0]), shape_ci_low=lo, shape_ci_high=hi, weibull_scale=math.exp(par[1]),
                   aic_weibull_minus_exp=2 * (nll_w + 2) - 2 * (nll_e + 1))
    if ev.any():
        g = gains(t, c)
        boot = {2: [], 4: []}
        for _ in range(reps):
            gb = gains(*resample(t, c, split, rng))
            for k in (2, 4):
                boot[k].append((gb[k][0], gb[k][2]))
        for k in (2, 4):
            best, at_best, worst, at_worst = g[k]
            b = np.array(boot[k])
            out.update({f'gain_k{k}': best, f'gain_k{k}_budget': at_best,
                        f'gain_k{k}_ci_low': float(np.quantile(b[:, 0], 0.025)),
                        f'gain_k{k}_ci_high': float(np.quantile(b[:, 0], 0.975)),
                        f'loss_k{k}': worst, f'loss_k{k}_budget': at_worst,
                        f'loss_k{k}_ci_low': float(np.quantile(b[:, 1], 0.025)),
                        f'loss_k{k}_ci_high': float(np.quantile(b[:, 1], 0.975))})
    fe = np.array([float(r['final_rel_l2']) for r in rows if r['final_rel_l2'] not in ('', None)])
    out.update(final_error_median=float(np.median(fe)) if len(fe) else '',
               best_error_median=float(np.median([np.nanmin(traces[r['run_id']]['err']) for r in rows])))
    return out, (t, c)


def figure(table, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # L-BFGS rows with stalled runs counted as failures to the cap; Adam rows as pre-specified.
    table = [r for r in table if (r['optimizer'] == 'lbfgs') == (r['stall_treatment'] == 'final')]
    families = sorted({(r['pde'], r['param']) for r in table})
    fig, axes = plt.subplots(2, len(families), figsize=(4 * len(families), 6.5), squeeze=False)
    for j, (pde, param) in enumerate(families):
        for opt, marker in (('adam', 'o'), ('lbfgs', 's')):
            for thr, colour in ((0.01, 'C0'), (0.05, 'C1')):
                rs = sorted((r for r in table if r['pde'] == pde and r['optimizer'] == opt and r['threshold'] == thr),
                            key=lambda r: r['value'])
                if not rs:
                    continue
                label = f'{opt}, {100 * thr:g}%'
                x = [r['value'] for r in rs]
                axes[0, j].plot(x, [r['first_success'] if r['first_success'] != '' else np.nan for r in rs],
                                marker=marker, color=colour, ls='-' if opt == 'adam' else '--', label=label)
                y = [r['weibull_shape'] if r['weibull_shape'] != '' else np.nan for r in rs]
                lo = [r['shape_ci_low'] if r['shape_ci_low'] != '' else np.nan for r in rs]
                hi = [r['shape_ci_high'] if r['shape_ci_high'] != '' else np.nan for r in rs]
                axes[1, j].errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], marker=marker, color=colour,
                                    ls='-' if opt == 'adam' else '--', capsize=2, label=label)
        axes[0, j].set(title=f'{pde} ({param})', yscale='log', ylabel='first success (updates / evaluations)')
        axes[1, j].axhline(1, color='grey', lw=0.8)
        axes[1, j].set(xlabel=param, ylabel='Weibull shape (>1: rising hazard)', yscale='log')
        axes[0, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'sweep_regime_map.png', dpi=150)
    plt.close(fig)


def analyze(out, reps=200, seed=20261211):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    a = sweep_config()
    table, curves, report = [], [], []
    for stage, s in a['stages'].items():
        try:
            rows, traces = load_stage(stage)
        except FileNotFoundError:
            continue
        if not rows:
            continue
        treatments = ('censored', 'final') if s['optimizer'] == 'lbfgs' else ('censored',)
        for treatment in treatments:
            final = treatment == 'final'
            report.append(f'{stage} ({s["pde"]}, {s["optimizer"]}, {UNITS[s["optimizer"]]}): {len(rows)} runs analysed'
                          + ('; stalled runs counted as failures up to the cap' if final else ''))
            for value in s['values']:
                g = [r for r in rows if float(r['value']) == float(value)]
                if not g:
                    continue
                parts = []
                for thr in a['thresholds']:
                    summ, (t, c) = summarise(g, traces, thr, rng, reps, final)
                    row = dict(stage=stage, pde=s['pde'], param=s['param'], value=float(value),
                               optimizer=s['optimizer'], units=UNITS[s['optimizer']], threshold=thr,
                               stall_treatment=treatment, **summ)
                    table.append(row)
                    if np.isfinite(t).any():
                        budgets, F = policy_curves(t, c)
                        for i in range(0, len(budgets), max(1, len(budgets) // 50)):
                            curves.append(dict(stage=stage, value=float(value), threshold=thr, stall_treatment=treatment,
                                               budget=int(budgets[i]), F1=F[1][i], F2=F[2][i], F4=F[4][i]))
                    shape = f'{summ["weibull_shape"]:.2f} [{summ["shape_ci_low"]:.2f}, {summ["shape_ci_high"]:.2f}]' \
                        if summ['weibull_shape'] != '' else '-'
                    gain = (f'{summ["gain_k2"]:+.2f} [{summ["gain_k2_ci_low"]:+.2f}, {summ["gain_k2_ci_high"]:+.2f}]'
                            if 'gain_k2' in summ else '-')
                    parts.append(f'{100 * thr:g}%: {summ["events"]}/{summ["n"]} by {summ["cap"]:,}, first '
                                 f'{summ["first_success"] or "-"}, shape {shape}, best k=2 gain {gain}')
                report.append(f'  {s["param"]}={value:g}: ' + ' | '.join(parts))
    if not table:
        print('No sweep data found under', root())
        return
    fields = list(dict.fromkeys(k for r in table for k in r))
    from .study import write_csv
    write_csv(out / 'sweep_summary.csv', table, fields)
    write_csv(out / 'sweep_policy_curves.csv', curves, list(curves[0]) if curves else ['stage'])
    figure(table, out)
    flagged = [r for r in table if r.get('gain_k2_ci_low', -1) > 0 or r.get('gain_k4_ci_low', -1) > 0
               or (r['shape_ci_high'] != '' and r['shape_ci_high'] < 1)]
    report.append('')
    report.append(f'Groups that contradict the rule (restart gain CI above 0, or Weibull shape CI below 1): {len(flagged)}')
    for r in flagged:
        report.append(f'  {r["stage"]} {r["param"]}={r["value"]:g} at {100 * r["threshold"]:g}% '
                      f'({r["stall_treatment"]}): shape {r["weibull_shape"]}, k=2 gain {r.get("gain_k2")} '
                      f'[{r.get("gain_k2_ci_low")}, {r.get("gain_k2_ci_high")}], k=4 gain {r.get("gain_k4")} '
                      f'[{r.get("gain_k4_ci_low")}, {r.get("gain_k4_ci_high")}]')
    (out / 'sweep_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/sweep'))
    p.add_argument('--reps', type=int, default=200)
    a = p.parse_args()
    analyze(a.out, a.reps)


if __name__ == '__main__':
    main()
