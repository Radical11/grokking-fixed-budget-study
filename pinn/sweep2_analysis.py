"""Second-sweep analyses (docs/PINN_SWEEP2.md, analysis plan items 2-7; item 1 is pinn.sweep_analysis).

Reads both sweeps' runs ($PINN_DATA/sweep and $PINN_DATA/sweep2) and the per-group tables that
pinn.sweep_analysis wrote for each (Weibull shape and restart advantage with bootstrap CIs). Writes CSV
tables, figures and sweep2_report.txt to --out.

  2. Zoom: first and second sweeps pooled by difficulty value (Kaplan-Meier, each run censored at its own
     cap); log median time and first success against difficulty, with a line fitted to the log median.
  3. Robustness: every Part 2 group against the first sweep's advection beta = 20 runs (success by 60k,
     ratio of median times, split-stratified bootstrap CIs, restart advantage, held-out/training residual).
  4. Late-hazard ratio: the actuarial hazard in the last third of the cap over the middle third, with a
     split-stratified bootstrap CI, for every group with at least 10 events (both sweeps), plus six-bin
     life tables. Also the replication of the first sweep's reaction rho = 6 flag.
  5. Rule check: hazard shape (falling late / rising / unclear) against a restart advantage.
  6. Point sets: k-sample log-rank tests across the 10 point sets of rob_splits and rea_splits, and the
     between-set spread of success by half the cap.
  7. L-BFGS: success by the cap, stalls, evaluations; float64 against float32 with Fisher exact tests
     (Holm-adjusted, exploratory).

    python -m pinn.sweep2_analysis --out output/pinn/sweep2
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from . import sweep_analysis
from .analysis import exact_ci, holm
from .followup import STEP, load_traces
from .followup import km as followup_km
from .policy_sim import success_step
from .study import ROOT, data_dir, read_csv, write_csv
from .sweep_analysis import gains, resample


km = followup_km  # one implementation (vectorised, success times rounded up to the grid)
sweep_analysis.km = km  # the same function pinn.sweep_analysis imports

SWEEPS = {'sweep': ROOT / 'configs' / 'pinn_sweep.json', 'sweep2': ROOT / 'configs' / 'pinn_sweep2.json'}
FAMILIES = {'advection': ('adv_adam', 'adv_zoom'), 'reaction': ('rea_adam', 'rea_zoom'),
            'helmholtz': ('hel_adam', 'hel_zoom')}
BASELINE = ('sweep', 'adv_adam', 20.0)
ROBUST = ('rob_width', 'rob_depth', 'rob_lr', 'rob_decay', 'rob_points', 'rob_resample', 'rob_splits', 'rob_fp64')
MIN_EVENTS = 10
MAIN = 0.01
# Values that ran as something else. pinn.pde.Helmholtz took int(a2) until 13 Dec 2026, so the sweep-2
# "a2 = 2.5" runs solved a2 = 2 (a non-integer a2 has no zero-boundary exact solution). They are analysed
# as a2 = 2 (docs/PINN_SWEEP2.md, Results).
EFFECTIVE = {('sweep2', 'hel_zoom'): {2.5: 2.0}}


def config(sweep):
    return json.loads(SWEEPS[sweep].read_text(encoding='utf-8'))


def effective(sweep, stage, value):
    return EFFECTIVE.get((sweep, stage), {}).get(float(value), float(value))


def stage_values(sweep, stage):
    return [effective(sweep, stage, v) for v in config(sweep)['stages'][stage]['values']]


# ---------------------------------------------------------------- loading (cached)

_ROWS, _DATA, _TIMES = {}, {}, {}


def stage_data(sweep, stage):
    """(rows, traces) of a stage's finished or paused runs; rows carry a `stalled` flag for L-BFGS."""
    if (sweep, stage) not in _DATA:
        base = data_dir() / sweep
        if sweep not in _ROWS:
            _ROWS[sweep] = read_csv(base / 'run_summary.csv')
        rows = [dict(r) for r in _ROWS[sweep] if r['stage'] == stage and r['status'] in ('completed', 'paused')]
        traces = load_traces(sorted((base / 'runs' / stage).glob('*/trace.csv')))
        stalled = {}
        for p in (base / 'runs' / stage).glob('*/summary.json'):
            for r in json.loads(p.read_text(encoding='utf-8')).get('runs', []):
                stalled[r['run_id']] = bool(r.get('stalled'))
        for p in (base / 'runs' / stage).glob('*/lbfgs/*.json'):  # unfinished L-BFGS batches
            d = json.loads(p.read_text(encoding='utf-8'))
            stalled.setdefault(d['run_id'], bool(d.get('stalled')))
            if d['run_id'] not in traces:
                tr = d['trace']
                traces[d['run_id']] = dict(steps=np.array([int(r[1]) for r in tr]),
                                           err=np.array([np.nan if r[7] is None else float(r[7]) for r in tr]))
        rows = [r for r in rows if r['run_id'] in traces]
        for r in rows:
            r['stalled'] = stalled.get(r['run_id'], False)
            r['value'] = str(effective(sweep, stage, r['value']))
        _DATA[sweep, stage] = rows, traces
    return _DATA[sweep, stage]


def group(sweep, stage, value):
    rows, traces = stage_data(sweep, stage)
    return [r for r in rows if float(r['value']) == float(value)], traces


def times(sweep, stage, value, thr, final=False, censor_at=None):
    """Success times (inf if none), censoring times and split seeds of a group, as in pinn.sweep_analysis.times.
    final=True censors a run without success at its cap (L-BFGS stalls are final). censor_at cuts every run
    at that many updates (valid for constant or step-based learning rates: a prefix of a longer run)."""
    key = (sweep, stage, float(value), thr, final)
    if key not in _TIMES:
        rows, traces = group(sweep, stage, value)
        t, c = [], []
        for r in rows:
            tr = traces[r['run_id']]
            s = success_step(tr['steps'], tr['err'], thr)
            t.append(math.inf if s is None else float(s))
            c.append(float(r['max_updates']) if final and s is None else float(tr['steps'][-1]))
        _TIMES[key] = np.array(t), np.array(c), np.array([int(r['split_seed']) for r in rows])
    t, c, split = _TIMES[key]
    if censor_at is not None:
        t, c = np.where(t > censor_at, math.inf, t), np.minimum(c, censor_at)
    return t, c, split


def boot(t, c, split, fn, rng, reps):
    return np.array([fn(*resample(t, c, split, rng)) for _ in range(reps)], dtype=float)


def ci(x, level=0.95):
    """Percentile interval that tolerates inf (no interpolation) and drops undefined (nan) replicates."""
    x = x[~np.isnan(x)]
    if not len(x):
        return math.nan, math.nan
    a = (1 - level) / 2
    return float(np.quantile(x, a, method='inverted_cdf')), float(np.quantile(x, 1 - a, method='inverted_cdf'))


def median_time(t, c):
    grid, F = km(t, c)
    return float(grid[np.argmax(F >= 0.5)]) if F[-1] >= 0.5 else math.inf


def success_by(t, c, at):
    grid, F = km(t, c)
    return float(F[min(len(F) - 1, int(at // 100))])


def fmt(x, spec='.2f'):
    if isinstance(x, str) or x is None:
        return x or '-'
    return '-' if math.isnan(x) else ('inf' if math.isinf(x) else format(x, spec))


def summaries(path, sweep):
    """Per-group rows written by pinn.sweep_analysis, keyed by (stage, value, threshold, stall_treatment)."""
    out = {}
    for r in read_csv(path):
        for k, v in r.items():
            if k not in ('stage', 'pde', 'param', 'optimizer', 'units', 'stall_treatment'):
                r[k] = float(v) if v not in ('', None) else math.nan
        r['value'] = effective(sweep, r['stage'], r['value'])
        out[r['stage'], r['value'], r['threshold'], r['stall_treatment']] = r
    return out


# ---------------------------------------------------------------- 4. late-hazard ratio

def interval_hazard(t, c, lo, hi):
    """Actuarial hazard over (lo, hi]: events over runs at risk at lo, runs censored inside counting half."""
    at_risk = np.sum((t > lo) & (c > lo))
    events = np.sum((t > lo) & (t <= hi))
    censored = np.sum(~np.isfinite(t) & (c > lo) & (c < hi))
    exposed = at_risk - censored / 2
    return int(events), float(exposed)


def late_hazard_ratio(t, c, cap):
    e2, x2 = interval_hazard(t, c, cap / 3, 2 * cap / 3)
    e3, x3 = interval_hazard(t, c, 2 * cap / 3, cap)
    if x2 <= 0 or x3 <= 0:
        return math.nan
    h2, h3 = e2 / x2, e3 / x3
    if h2 == 0:
        return math.inf if h3 > 0 else math.nan
    return h3 / h2


def life_table6(t, c, cap):
    rows = []
    for i in range(6):
        e, x = interval_hazard(t, c, i * cap / 6, (i + 1) * cap / 6)
        rows.append(dict(bin=i + 1, bin_start=int(i * cap / 6), bin_end=int((i + 1) * cap / 6), events=e,
                         exposed=x, hazard=e / x if x > 0 else math.nan))
    return rows


def lhr_row(t, c, split, cap, rng, reps):
    est = late_hazard_ratio(t, c, cap)
    lo, hi = ci(boot(t, c, split, lambda tb, cb: late_hazard_ratio(tb, cb, cap), rng, reps))
    e2, x2 = interval_hazard(t, c, cap / 3, 2 * cap / 3)
    e3, x3 = interval_hazard(t, c, 2 * cap / 3, cap)
    return dict(lhr=est, lhr_ci_low=lo, lhr_ci_high=hi, events_mid=e2, exposed_mid=x2, events_late=e3, exposed_late=x3)


def all_groups():
    for sweep in SWEEPS:
        a = config(sweep)
        for stage, s in a['stages'].items():
            treatments = ('censored', 'final') if s['optimizer'] == 'lbfgs' else ('censored',)
            for value in stage_values(sweep, stage):
                for thr in a['thresholds']:
                    for treatment in treatments:
                        yield sweep, stage, s, float(value), thr, treatment


def hazard_section(out, rng, reps, report):
    lhr_rows, tables = [], []
    for sweep, stage, s, value, thr, treatment in all_groups():
        t, c, split = times(sweep, stage, value, thr, treatment == 'final')
        if len(t) == 0 or np.isfinite(t).sum() < MIN_EVENTS:
            continue
        cap = float(max(int(r['max_updates']) for r in group(sweep, stage, value)[0]))
        key = dict(sweep=sweep, stage=stage, pde=s['pde'], param=s['param'], value=value, optimizer=s['optimizer'],
                   threshold=thr, stall_treatment=treatment, n=len(t), events=int(np.isfinite(t).sum()), cap=int(cap))
        lhr_rows.append(dict(key, **lhr_row(t, c, split, cap, rng, reps)))
        tables += [dict(key, **b) for b in life_table6(t, c, cap)]
    write_csv(out / 'sweep2_late_hazard.csv', lhr_rows, list(lhr_rows[0]))
    write_csv(out / 'sweep2_life_tables.csv', tables, list(tables[0]))
    falling = [r for r in lhr_rows if r['lhr_ci_high'] < 1]
    report += ['', f'4. LATE-HAZARD RATIO (last third / middle third of the cap), {len(lhr_rows)} groups with '
               f'>= {MIN_EVENTS} events; CI wholly below 1 (hazard falls late) in {len(falling)}:']
    for r in falling:
        report.append(f'  {r["sweep"]} {r["stage"]} {r["param"]}={r["value"]:g} {100 * r["threshold"]:g}% '
                      f'({r["stall_treatment"]}): {r["events"]}/{r["n"]} events, ratio {fmt(r["lhr"])} '
                      f'[{fmt(r["lhr_ci_low"])}, {fmt(r["lhr_ci_high"])}]')
    return lhr_rows


def replication_section(rng, reps, report):
    """Prediction 2: the zoom's rho = 6 runs, cut at 60k like the first sweep, at 10%."""
    report += ['', '4b. REPLICATION OF THE FIRST-SWEEP FLAG (reaction rho = 6, 10% threshold)']
    rows = []
    for label, sweep, stage, cut in (('first sweep (flagged), cap 60k', 'sweep', 'rea_adam', None),
                                     ('zoom, cut at 60k (the replication)', 'sweep2', 'rea_zoom', 60000),
                                     ('zoom, full 200k cap', 'sweep2', 'rea_zoom', None),
                                     ('rea_splits (10 new point sets), 100k', 'sweep2', 'rea_splits', None)):
        t, c, split = times(sweep, stage, 6, 0.1, censor_at=cut)
        if not len(t):
            continue
        cap = float(cut or c.max())
        h = lhr_row(t, c, split, cap, rng, reps)
        g = gains(t, c)
        b = boot(t, c, split, lambda tb, cb: gains(tb, cb)[2][0], rng, reps)
        lo, hi = ci(b)
        rows.append(dict(label=label, n=len(t), events=int(np.isfinite(t).sum()), success_by_cap=success_by(t, c, cap),
                         gain_k2=g[2][0], gain_k2_budget=g[2][1], gain_k2_ci_low=lo, gain_k2_ci_high=hi, **h))
        report.append(f'  {label}: {rows[-1]["events"]}/{len(t)} succeed (KM {rows[-1]["success_by_cap"]:.2f}); '
                      f'late-hazard ratio {fmt(h["lhr"])} [{fmt(h["lhr_ci_low"])}, {fmt(h["lhr_ci_high"])}]; '
                      f'best k=2 gain {g[2][0]:+.2f} at {g[2][1]:,} [{lo:+.2f}, {hi:+.2f}]')
    return rows


# ---------------------------------------------------------------- 2. zoom

def zoom_section(out, rng, reps, report):
    rows, fits = [], []
    report += ['', '2. ZOOM: both sweeps pooled by difficulty (Kaplan-Meier, each run censored at its own cap)']
    for family, stages_ in FAMILIES.items():
        param = config('sweep')['stages'][stages_[0]]['param']
        values = sorted({v for sw, st in zip(SWEEPS, stages_) for v in stage_values(sw, st)})
        for thr in config('sweep2')['thresholds']:
            for value in values:
                parts = [times(sw, st, value, thr) for sw, st in zip(SWEEPS, stages_)
                         if float(value) in stage_values(sw, st)]
                t = np.concatenate([p[0] for p in parts])
                c = np.concatenate([p[1] for p in parts])
                split = np.concatenate([p[2] for p in parts])
                if not len(t):
                    continue
                med = median_time(t, c)
                lo, hi = ci(boot(t, c, split, median_time, rng, reps))
                ev = np.isfinite(t)
                rows.append(dict(family=family, param=param, value=value, threshold=thr, n=len(t), events=int(ev.sum()),
                                 max_cap=int(c.max()), success_by_max_cap=success_by(t, c, c.max()),
                                 success_by_60k=success_by(t, c, 60000), first_success=float(t[ev].min()) if ev.any() else math.inf,
                                 median=med, median_ci_low=lo, median_ci_high=hi,
                                 sweeps='+'.join(sw for sw, st in zip(SWEEPS, stages_)
                                                 if float(value) in stage_values(sw, st))))
            pts = [r for r in rows if r['family'] == family and r['threshold'] == thr and math.isfinite(r['median'])]
            if len(pts) >= 3:
                x, y = np.array([r['value'] for r in pts]), np.log([r['median'] for r in pts])
                (slope, icept), cov = np.polyfit(x, y, 1, cov=True)
                se = math.sqrt(cov[0, 0])
                tq = stats.t.ppf(0.975, len(x) - 2)
                fits.append(dict(family=family, param=param, threshold=thr, points=len(x), values=' '.join(f'{v:g}' for v in x),
                                 slope=slope, slope_ci_low=slope - tq * se, slope_ci_high=slope + tq * se,
                                 doubling=math.log(2) / slope if slope > 0 else math.inf,
                                 r2=1 - np.sum((y - (icept + slope * x)) ** 2) / np.sum((y - y.mean()) ** 2)))
        for r in rows:
            if r['family'] == family and r['threshold'] == MAIN:
                report.append(f'  {family} {param}={r["value"]:g} ({r["sweeps"]}): {r["events"]}/{r["n"]}, KM success by '
                              f'{r["max_cap"]:,} {r["success_by_max_cap"]:.2f} (by 60k {r["success_by_60k"]:.2f}), first '
                              f'{fmt(r["first_success"], ",.0f")}, median {fmt(r["median"], ",.0f")} '
                              f'[{fmt(r["median_ci_low"], ",.0f")}, {fmt(r["median_ci_high"], ",.0f")}]')
        for f in fits:
            if f['family'] == family:
                report.append(f'  fit {100 * f["threshold"]:g}%: log median slope {f["slope"]:.3f} per unit {param} '
                              f'[{f["slope_ci_low"]:.3f}, {f["slope_ci_high"]:.3f}], median doubles every '
                              f'{f["doubling"]:.2f} in {param} (points {f["values"]}, R^2 {f["r2"]:.2f})')
    write_csv(out / 'sweep2_zoom.csv', rows, list(rows[0]))
    write_csv(out / 'sweep2_zoom_fit.csv', fits, list(fits[0]) if fits else ['family'])
    zoom_figure(rows, fits, out)
    return rows, fits


def zoom_figure(rows, fits, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(4.2 * len(FAMILIES), 3.6), squeeze=False)
    for j, family in enumerate(FAMILIES):
        ax = axes[0, j]
        for thr, colour in ((0.01, 'C0'), (0.05, 'C1')):
            rs = [r for r in rows if r['family'] == family and r['threshold'] == thr]
            x = [r['value'] for r in rs]
            med = np.array([r['median'] for r in rs])
            ok = np.isfinite(med)
            lo = np.array([r['median_ci_low'] for r in rs])[ok]
            hi = np.array([r['median_ci_high'] for r in rs])[ok]
            hi = np.where(np.isfinite(hi), hi, med[ok] * 3)
            ax.errorbar(np.array(x)[ok], med[ok], yerr=[med[ok] - lo, hi - med[ok]], marker='o', color=colour, capsize=2,
                        label=f'median, {100 * thr:g}%')
            ax.plot(x, [r['first_success'] if math.isfinite(r['first_success']) else np.nan for r in rs], marker='^',
                    ls=':', color=colour, label=f'first success, {100 * thr:g}%')
            for f in fits:
                if f['family'] == family and f['threshold'] == thr:
                    xs = np.array([float(v) for v in f['values'].split()])
                    ys = np.exp(np.log(med[ok]).mean() + f['slope'] * (xs - np.array(x)[ok].mean()))
                    ax.plot(xs, ys, color=colour, lw=0.8, alpha=0.6)
        ax.set(title=family, xlabel=rows[[r['family'] for r in rows].index(family)]['param'], yscale='log',
               ylabel='updates')
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / 'sweep2_zoom.png', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. robustness

def residual_ratio(rows, traces):
    """Final held-out over final training PDE residual of each run (memorisation if much above 1)."""
    x = [traces[r['run_id']]['heldout'][-1] / traces[r['run_id']]['residual'][-1] for r in rows
         if 'heldout' in traces[r['run_id']]]
    return np.array([v for v in x if np.isfinite(v)])


def robustness_section(out, s2sum, rng, reps, report):
    rows = []
    a = config('sweep2')
    report += ['', '3. ROBUSTNESS at advection beta = 20 (cap 60k) against the first sweep\'s 90 runs']
    for thr in a['thresholds']:
        tb, cb, sb = times(*BASELINE, thr)
        base_p, base_med = success_by(tb, cb, 60000), median_time(tb, cb)
        base_ratio = residual_ratio(*group(*BASELINE))
        for stage in ROBUST:
            s = a['stages'][stage]
            for value in s['values']:
                t, c, split = times('sweep2', stage, value, thr)
                if not len(t):
                    continue
                diffs, ratios = [], []
                for _ in range(reps):
                    t1, c1 = resample(t, c, split, rng)
                    t0, c0 = resample(tb, cb, sb, rng)
                    diffs.append(success_by(t1, c1, 60000) - success_by(t0, c0, 60000))
                    m1, m0 = median_time(t1, c1), median_time(t0, c0)
                    ratios.append(m1 / m0 if math.isfinite(m0) else math.nan)
                p, med = success_by(t, c, 60000), median_time(t, c)
                summ = s2sum.get((stage, float(value), thr, 'censored'), {})
                rr = residual_ratio(*group('sweep2', stage, value))
                row = dict(stage=stage, param=s['param'], value=float(value), threshold=thr, n=len(t),
                           events=int(np.isfinite(t).sum()), success_by_60k=p, baseline_success=base_p,
                           diff=p - base_p, diff_ci_low=ci(np.array(diffs))[0], diff_ci_high=ci(np.array(diffs))[1],
                           median=med, baseline_median=base_med, median_ratio=med / base_med,
                           ratio_ci_low=ci(np.array(ratios))[0], ratio_ci_high=ci(np.array(ratios))[1],
                           weibull_shape=summ.get('weibull_shape', math.nan),
                           shape_ci_low=summ.get('shape_ci_low', math.nan), shape_ci_high=summ.get('shape_ci_high', math.nan),
                           gain_k2=summ.get('gain_k2', math.nan), gain_k2_ci_low=summ.get('gain_k2_ci_low', math.nan),
                           gain_k2_ci_high=summ.get('gain_k2_ci_high', math.nan),
                           gain_k4=summ.get('gain_k4', math.nan), gain_k4_ci_low=summ.get('gain_k4_ci_low', math.nan),
                           gain_k4_ci_high=summ.get('gain_k4_ci_high', math.nan),
                           resid_ratio_median=float(np.median(rr)) if len(rr) else math.nan,
                           baseline_resid_ratio_median=float(np.median(base_ratio)) if len(base_ratio) else math.nan)
                rows.append(row)
                if thr == MAIN or stage == 'rob_lr':
                    report.append(
                        f'  {stage} {s["param"]}={value:g} {100 * thr:g}%: success by 60k {p:.2f} vs {base_p:.2f} '
                        f'(diff {row["diff"]:+.2f} [{row["diff_ci_low"]:+.2f}, {row["diff_ci_high"]:+.2f}]); median '
                        f'{fmt(med, ",.0f")} vs {fmt(base_med, ",.0f")} (ratio {fmt(row["median_ratio"])} '
                        f'[{fmt(row["ratio_ci_low"])}, {fmt(row["ratio_ci_high"])}]); shape {fmt(row["weibull_shape"])} '
                        f'[{fmt(row["shape_ci_low"])}, {fmt(row["shape_ci_high"])}]; k=2 gain {fmt(row["gain_k2"], "+.2f")} '
                        f'[{fmt(row["gain_k2_ci_low"], "+.2f")}, {fmt(row["gain_k2_ci_high"], "+.2f")}]; k=4 gain '
                        f'{fmt(row["gain_k4"], "+.2f")} [{fmt(row["gain_k4_ci_low"], "+.2f")}, '
                        f'{fmt(row["gain_k4_ci_high"], "+.2f")}]; held-out/train residual {fmt(row["resid_ratio_median"])} '
                        f'(baseline {fmt(row["baseline_resid_ratio_median"])})')
    write_csv(out / 'sweep2_robustness.csv', rows, list(rows[0]))
    robustness_figure(rows, out)
    return rows


def robustness_figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rs = [r for r in rows if r['threshold'] == MAIN]
    labels = [f'{r["stage"][4:]} {r["value"]:g}' for r in rs]
    y = np.arange(len(rs))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.32 * len(rs) + 1.2), sharey=True)
    d = np.array([r['diff'] for r in rs])
    axes[0].errorbar(d, y, xerr=[d - [r['diff_ci_low'] for r in rs], np.array([r['diff_ci_high'] for r in rs]) - d],
                     fmt='o', capsize=2)
    axes[0].axvline(0, color='grey', lw=0.8)
    axes[0].set(xlabel='success by 60k minus baseline (1%)', yticks=y, yticklabels=labels)
    m = np.array([r['median_ratio'] for r in rs])
    lo = np.array([r['ratio_ci_low'] for r in rs])
    hi = np.array([r['ratio_ci_high'] for r in rs])
    ok = np.isfinite(m)
    hi = np.where(np.isfinite(hi), hi, 20)
    axes[1].errorbar(m[ok], y[ok], xerr=[m[ok] - lo[ok], hi[ok] - m[ok]], fmt='o', capsize=2)
    for yy in y[~ok]:
        axes[1].annotate('median > 60k', (1, yy), fontsize=7, va='center')
    axes[1].axvline(1, color='grey', lw=0.8)
    axes[1].set(xscale='log', xlabel='median time / baseline median (1%)')
    fig.tight_layout()
    fig.savefig(out / 'sweep2_robustness.png', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 5. rule check

def rule_section(out, lhr_rows, sums, report):
    rows = []
    for r in lhr_rows:
        summ = sums[r['sweep']].get((r['stage'], r['value'], r['threshold'], r['stall_treatment']), {})
        shape_lo = summ.get('shape_ci_low', math.nan)
        falling = r['lhr_ci_high'] < 1
        rising = not falling and shape_lo > 1
        adv = summ.get('gain_k2_ci_low', -1) > 0 or summ.get('gain_k4_ci_low', -1) > 0
        rows.append(dict(r, weibull_shape=summ.get('weibull_shape', math.nan), shape_ci_low=shape_lo,
                         shape_ci_high=summ.get('shape_ci_high', math.nan),
                         gain_k2=summ.get('gain_k2', math.nan), gain_k2_ci_low=summ.get('gain_k2_ci_low', math.nan),
                         gain_k4=summ.get('gain_k4', math.nan), gain_k4_ci_low=summ.get('gain_k4_ci_low', math.nan),
                         hazard='falling late' if falling else 'rising' if rising else 'unclear', advantage=adv))
    write_csv(out / 'sweep2_rule_check.csv', rows, list(rows[0]))
    for label, keep in (('Adam, and L-BFGS with stalls final (main)', lambda r: r['stall_treatment'] != 'censored' or r['optimizer'] == 'adam'),
                        ('L-BFGS with stalls censored (first-sweep convention)', lambda r: r['optimizer'] == 'lbfgs' and r['stall_treatment'] == 'censored')):
        sel = [r for r in rows if keep(r)]
        report += ['', f'5. RULE CHECK, {label}: {len(sel)} groups with >= {MIN_EVENTS} events',
                   '                 restart advantage   none']
        for h in ('falling late', 'rising', 'unclear'):
            report.append(f'  {h:14s} {sum(r["advantage"] for r in sel if r["hazard"] == h):10d} '
                          f'{sum(not r["advantage"] for r in sel if r["hazard"] == h):14d}')
        for r in sel:
            if r['advantage'] or r['hazard'] == 'falling late':
                report.append(f'    {r["hazard"]:12s} adv={"yes" if r["advantage"] else "no "} {r["sweep"]} {r["stage"]} '
                              f'{r["param"]}={r["value"]:g} {100 * r["threshold"]:g}%: shape {fmt(r["weibull_shape"])} '
                              f'[{fmt(r["shape_ci_low"])}, {fmt(r["shape_ci_high"])}], late ratio {fmt(r["lhr"])} '
                              f'[{fmt(r["lhr_ci_low"])}, {fmt(r["lhr_ci_high"])}], k=2 {fmt(r["gain_k2"], "+.2f")} '
                              f'(low {fmt(r["gain_k2_ci_low"], "+.2f")}), k=4 {fmt(r["gain_k4"], "+.2f")} '
                              f'(low {fmt(r["gain_k4_ci_low"], "+.2f")})')
        bad = [r for r in sel if r['hazard'] == 'rising' and r['advantage']]
        report.append(f'  Contradictions of the rule (rising hazard with a restart advantage): {len(bad)}')
    return rows


# ---------------------------------------------------------------- 6. point sets

def logrank(t, c, g):
    """k-sample log-rank test of equal completion curves; returns (chi2, df, p)."""
    labels = np.unique(g)
    k = len(labels)
    O, E, V = np.zeros(k), np.zeros(k), np.zeros((k, k))
    for s in np.unique(t[np.isfinite(t)]):
        n = np.array([np.sum((g == lab) & (t >= s) & (c >= s)) for lab in labels], dtype=float)
        d = np.array([np.sum((g == lab) & (t == s)) for lab in labels], dtype=float)
        N, D = n.sum(), d.sum()
        if N < 2:
            continue
        O += d
        E += D * n / N
        V += D * (N - D) / (N - 1) * (np.diag(n / N) - np.outer(n, n) / N ** 2)
    z = (O - E)[:-1]
    chi2 = float(z @ np.linalg.solve(V[:-1, :-1], z))
    return chi2, k - 1, float(stats.chi2.sf(chi2, k - 1))


def pointset_section(out, report):
    rows = []
    report += ['', '6. POINT SETS (10 new collocation sets, 9 runs each)']
    for stage, value, thrs in (('rob_splits', 20, (0.01,)), ('rea_splits', 6, (0.01, 0.1))):
        for thr in thrs:
            t, c, split = times('sweep2', stage, value, thr)
            if not len(t):
                continue
            chi2, df, p = logrank(t, c, split)
            half = float(c.max()) / 2
            per = {int(sp): success_by(t[split == sp], c[split == sp], half) for sp in np.unique(split)}
            ev = {int(sp): int(np.isfinite(t[split == sp]).sum()) for sp in np.unique(split)}
            v = np.array(list(per.values()))
            rows.append(dict(stage=stage, value=value, threshold=thr, n=len(t), events=int(np.isfinite(t).sum()),
                             logrank_chi2=chi2, df=df, p=p, half_cap=int(half), spread_min=v.min(), spread_max=v.max(),
                             spread_sd=v.std(ddof=1), per_set=' '.join(f'{sp}:{per[sp]:.2f}({ev[sp]})' for sp in per)))
            report.append(f'  {stage} {100 * thr:g}%: {rows[-1]["events"]}/{len(t)} events; log-rank chi2 {chi2:.1f} on '
                          f'{df} df, p = {p:.3g}; success by {int(half):,} per set {v.min():.2f}-{v.max():.2f} '
                          f'(SD {v.std(ddof=1):.2f}); events per set {" ".join(str(e) for e in ev.values())}')
    write_csv(out / 'sweep2_pointsets.csv', rows, list(rows[0]))
    return rows


# ---------------------------------------------------------------- 7. L-BFGS

def lbfgs_section(out, report):
    rows = []
    for sweep in SWEEPS:
        for stage, s in config(sweep)['stages'].items():
            if s['optimizer'] != 'lbfgs':
                continue
            for value in s['values']:
                g, traces = group(sweep, stage, value)
                if not g:
                    continue
                t, c, _ = times(sweep, stage, value, MAIN, final=True)
                ok = np.isfinite(t)
                stalled = np.array([r['stalled'] for r in g])
                used = np.array([float(r['completed_updates'] or 'nan') for r in g])
                lo, hi = exact_ci(int(ok.sum()), len(g))
                rows.append(dict(sweep=sweep, stage=stage, pde=s['pde'], param=s['param'], value=float(value),
                                 dtype=s.get('fixed', {}).get('dtype', 'float32'),
                                 adam_steps=int(value) if s['param'] == 'adam_steps' else 1000,
                                 n=len(g), successes=int(ok.sum()), success_rate=ok.mean(), ci_low=lo, ci_high=hi,
                                 stalled=int(stalled.sum()), stalled_without_success=int((stalled & ~ok).sum()),
                                 paused=sum(r['status'] == 'paused' for r in g),
                                 nonfinite=sum(r['nonfinite_step'] not in ('', None) for r in g),
                                 median_evaluations_used=float(np.nanmedian(used)),
                                 median_success_time=float(np.median(t[ok])) if ok.any() else math.nan,
                                 median_stall_at=float(np.nanmedian(used[stalled])) if stalled.any() else math.nan))
    tests = []
    for new, old in ((('lb_fp64', 30), ('adv_lbfgs_hi', 30)), (('lb_fp64', 40), ('adv_lbfgs_hi', 40)),
                     (('lb_fp64_rea', 5), ('rea_lbfgs', 5))):
        a_ = next((r for r in rows if (r['stage'], r['value']) == (new[0], float(new[1]))), None)
        b_ = next((r for r in rows if (r['stage'], r['value']) == (old[0], float(old[1]))), None)
        if a_ and b_:
            _, p = stats.fisher_exact([[a_['successes'], a_['n'] - a_['successes']],
                                       [b_['successes'], b_['n'] - b_['successes']]])
            tests.append(dict(comparison=f'{new[0]} {a_["param"]}={new[1]} (float64) vs {old[0]} (float32)',
                              float64=f'{a_["successes"]}/{a_["n"]}', float32=f'{b_["successes"]}/{b_["n"]}',
                              risk_difference=a_['success_rate'] - b_['success_rate'], p=p))
    for tt, ph in zip(tests, holm([tt['p'] for tt in tests]) if tests else []):
        tt['p_holm'] = float(ph)
    write_csv(out / 'sweep2_lbfgs.csv', rows, list(rows[0]))
    if tests:
        write_csv(out / 'sweep2_lbfgs_fp64_tests.csv', tests, list(tests[0]))
    report += ['', '7. L-BFGS (1% threshold; a stalled run is a failure up to its cap)']
    for r in rows:
        report.append(f'  {r["sweep"]} {r["stage"]} {r["param"]}={r["value"]:g} {r["dtype"]} (Adam steps {r["adam_steps"]}): '
                      f'{r["successes"]}/{r["n"]} ({r["success_rate"]:.2f} [{r["ci_low"]:.2f}, {r["ci_high"]:.2f}]); '
                      f'stalled {r["stalled"]} ({r["stalled_without_success"]} without success, median at '
                      f'{fmt(r["median_stall_at"], ",.0f")} evaluations); non-finite {r["nonfinite"]}; median success at '
                      f'{fmt(r["median_success_time"], ",.0f")}; paused {r["paused"]}')
    for tt in tests:
        report.append(f'  Fisher: {tt["comparison"]}: {tt["float64"]} vs {tt["float32"]}, difference '
                      f'{tt["risk_difference"]:+.2f}, p = {tt["p"]:.3g} (Holm {tt["p_holm"]:.3g})')
    return rows, tests


# ---------------------------------------------------------------- main

def analyze(out, reps=1000, seed=20261213):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sums = {'sweep': summaries(ROOT / 'output' / 'pinn' / 'sweep' / 'sweep_summary.csv', 'sweep'),
            'sweep2': summaries(out / 'sweep_summary.csv', 'sweep2')}
    report = ['Second-sweep analyses (docs/PINN_SWEEP2.md, analysis plan items 2-7). Exploratory.',
              f'Bootstrap: {reps} split-stratified replicates; seed {seed}.']
    zoom_section(out, rng, min(reps, 400), report)
    robustness_section(out, sums['sweep2'], rng, min(reps, 400), report)
    lhr_rows = hazard_section(out, rng, reps, report)
    replication_section(rng, reps, report)
    rule_section(out, lhr_rows, sums, report)
    pointset_section(out, report)
    lbfgs_section(out, report)
    (out / 'sweep2_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/sweep2'))
    p.add_argument('--reps', type=int, default=1000)
    a = p.parse_args()
    analyze(a.out, a.reps)


if __name__ == '__main__':
    main()
