"""Analysis of the self-adaptive loss-weight experiment (docs/PINN_ADAPTIVE.md, "Analysis plan").

Reads $PINN_DATA/adaptive (settings: configs/pinn_adaptive.json) and, when present, the earlier equal-weight
runs of the same two settings in $PINN_DATA/sweep2. Writes CSV tables and adaptive_report.txt to --out.

  1. Confirmatory: F_2(B) - F_1(B) at B = 200,000, averaged over the point sets, for the control and the
     primary self-adaptive arm on both equations (4 contrasts, Bonferroni: 98.75% likelihood-ratio intervals).
  2. Every arm and threshold: hazard class and restart advantage by the second sweep's criteria.
  3. Self-adaptive against control: success, median time and change of the restart contrast (95% intervals),
     then the conclusions that the protocol's tables attach to the results.
  4. Thirty-run pilots scored on other runs: does the recipe still pick a good k, and does a pilot of the
     control carry over to the self-adaptive arms?
  5. Checks: unfinished and non-finite runs, final errors, size of the weights.

    python -m pinn.adaptive_analysis --out output/pinn/adaptive
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import chi2

from .followup import km
from .study import ROOT, data_dir, read_csv, write_csv
from .sweep2_analysis import MIN_EVENTS, ci, fmt, group, lhr_row, life_table6, median_time, success_by, times
from .sweep_analysis import resample, summarise

CONFIG = ROOT / 'configs' / 'pinn_adaptive.json'
SUBDIR = 'adaptive'
KS = (1, 2, 4)
STEP = 0.002  # grid of the restart contrast in the likelihood; D lies in [-1, 0.25]
D_LOW, D_HIGH = -500, 125
CEILING, FLOOR = 0.95, 0.05
MAX_UNDEFINED = 0.025  # largest share of replicates without any median for which the ratio is still used
_PROFILE = {}
EQUATIONS = {'advection': ('adv_ctl', 30, 'adv_sa', 'adv_zoom'), 'reaction': ('rea_ctl', 6, 'rea_sa', 'rea_zoom')}


def config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def arms(pde, a=None):
    """(label, sweep folder, stage, value) of every arm of an equation; the earlier runs come last."""
    a = a or config()
    ctl, value, sa, earlier = EQUATIONS[pde]
    return ([('control', SUBDIR, ctl, value)]
            + [(f'SA {lr:g}', SUBDIR, sa, lr) for lr in a['stages'][sa]['values']]
            + [('earlier equal-weight runs', 'sweep2', earlier, value)])


def available(sweep, stage, value):
    return (data_dir() / sweep / 'run_summary.csv').exists() and bool(group(sweep, stage, value)[0])


def policy_success(t, c, budget, k):
    """F_k(B) = 1 - (1 - F(B/k))^k from the completion curve."""
    if budget % (100 * k):
        raise ValueError(f'budget {budget} does not split into {k} runs on the evaluation grid')
    return 1 - (1 - success_by(t, c, budget // k)) ** k


def policy_values(t, c, split, budget):
    """F_k(B) for k in KS, each point set's own curve first, then the mean over the sets. A pooled curve would
    overstate restarts on a fixed point set whenever the sets differ (by the variance of F(B/k) for k = 2)."""
    return np.mean([[policy_success(t[split == s], c[split == s], budget, k) for k in KS] for s in np.unique(split)], axis=0)


def contrast(t, c, split, budget, k):
    """Success of k runs of B/k minus success of one run of B, averaged over the point sets."""
    F = policy_values(t, c, split, budget)
    return float(F[KS.index(k)] - F[0])


def split_counts(t, split, budget):
    """Per point set: runs that succeed by B/2, between B/2 and B, and not by B. Needs runs followed to B."""
    return [(int(np.sum(t[split == s] <= budget / 2)), int(np.sum((t[split == s] > budget / 2) & (t[split == s] <= budget))),
             int(np.sum(t[split == s] > budget))) for s in np.unique(split)]


def profile(x, y, z):
    """Largest log-likelihood of one set's counts for every value of D = 1 - (1 - a)^2 - b on the grid, where
    a = F(B/2) and b = F(B); minus infinity where no a, b give that D."""
    if (x, y, z) not in _PROFILE:
        d = STEP * np.arange(D_LOW, D_HIGH + 1)[:, None]
        a = np.linspace(0, 1, 2001)[None, :]
        late, never = a - a ** 2 - d, (1 - a) ** 2 + d  # b - a and 1 - b
        ok = (late > -1e-9) & (never > -1e-9)
        ll = xlogy(x, a) + xlogy(y, np.clip(late, 0, None)) + xlogy(z, np.clip(never, 0, None))
        _PROFILE[x, y, z] = np.where(ok, ll, -np.inf).max(1)
    return _PROFILE[x, y, z]


def lr_statistic(counts):
    """Likelihood-ratio statistic for every value of the mean contrast over the sets: (values, statistic).

    The percentile bootstrap is not used here: when nearly every run succeeds by B it cannot vary F(B) and
    reports 'one run wins' far too often."""
    total = profile(*counts[0])
    for n in counts[1:]:
        p, out = profile(*n), np.full(len(total) + D_HIGH - D_LOW, -np.inf)
        for i in np.flatnonzero(np.isfinite(total)):
            np.maximum(out[i:i + len(p)], total[i] + p, out=out[i:i + len(p)])
        total = out
    best = sum(float(xlogy(n, np.array(n) / sum(n)).sum()) for n in counts)
    return (np.arange(len(total)) + len(counts) * D_LOW) * STEP / len(counts), np.maximum(0, 2 * (best - total))


def lr_interval(t, split, budget, level):
    """Interval for the mean contrast by inverting the likelihood-ratio test, and the p-value of D = 0."""
    d, stat = lr_statistic(split_counts(t, split, budget))
    inside = d[stat <= chi2.ppf(level, 1)]
    zero = float(stat[np.argmin(np.abs(d))])
    clean = [0.0 if abs(v) < 1e-9 else float(v) for v in (inside.min(), inside.max())]
    return clean[0], clean[1], float(chi2.sf(zero, 1))


def boot_many(t, c, split, fn, rng, reps):
    """Split-stratified bootstrap of a vector-valued statistic of (t, c, split): array (reps, len(fn(...)))."""
    ordered = np.sort(split)  # resample() returns the runs set by set
    return np.array([fn(*resample(t, c, split, rng), ordered) for _ in range(reps)], dtype=float)


def unfinished(sweep, stage, value, a):
    """Planned runs of a group that did not reach their cap (missing runs included)."""
    s = a['stages'][stage]
    done = sum(r['status'] == 'completed' for r in group(sweep, stage, value)[0])
    return 3 * s['runs_per_split'] - done


def verdict(lo, hi, p_short, p_long):
    """Outcome of a contrast, by the rule fixed in the protocol. p_short = F(B/2), p_long = F(B)."""
    if min(p_short, p_long) >= CEILING:
        return 'tie at the ceiling'
    if max(p_short, p_long) <= FLOOR:
        return 'tie at the floor'
    return 'restarts win' if lo > 0 else 'one run wins' if hi < 0 else 'undecided'


def weights_effect(control, adaptive):
    """What the two verdicts on one equation say about the weights (table in the protocol)."""
    decided = ('restarts win', 'one run wins')
    if adaptive == 'tie at the floor':
        return 'the self-adaptive setup fails here; nothing is learned about restarts'
    if adaptive == 'tie at the ceiling':
        return 'one run and two restarts both nearly always succeed with the weights; more, shorter runs may not'
    if control in decided and adaptive in decided:
        return ('the better of one run and two restarts is the same with and without the weights' if control == adaptive
                else 'the better of one run and two restarts changes with the weights')
    return 'no conclusion about the effect of the weights'


def strength(row):
    """Is the self-adaptive arm stronger than the control? Rule fixed in the protocol; 95% intervals. An
    undefined (nan) interval for the ratio of medians counts neither way."""
    better = row['success_by_cap_ci_low'] > 0 or row['median_ratio_ci_high'] < 1
    worse = row['success_by_cap_ci_high'] < 0 or row['median_ratio_ci_low'] > 1
    return 'mixed' if better and worse else 'stronger' if better else 'weaker' if worse else 'not shown to differ'


def hazard_class(row):
    """The second sweep's pre-specified classes (docs/PINN_SWEEP2.md, plan item 5)."""
    if row['lhr_ci_high'] < 1:
        return 'falling late'
    return 'rising' if row['shape_ci_low'] != '' and row['shape_ci_low'] > 1 else 'unclear'


def confirmatory(a, report):
    q = a['analysis']
    B, level, rows = q['budget'], q['primary_level'], []
    report += ['', f'1. CONFIRMATORY: two runs of {B // 2:,} minus one run of {B:,} ({100 * level:g}% intervals, 4 contrasts)']
    for pde in EQUATIONS:
        thr = q['primary_threshold'][pde]
        for label, sweep, stage, value in arms(pde, a):
            if label not in ('control', f'SA {q["primary_sa_lr"]:g}'):
                continue
            if not available(sweep, stage, value):
                report.append(f'  {pde} {label}: no data')
                continue
            missing = unfinished(sweep, stage, value, a)
            if missing:
                report.append(f'  {pde} {label}: {missing} runs unfinished. Resume them first; not tested.')
                continue
            t, c, split = times(sweep, stage, value, thr)
            est = contrast(t, c, split, B, 2)
            lo, hi, p = lr_interval(t, split, B, level)
            short, long = success_by(t, c, B // 2), success_by(t, c, B)
            sets = [f'{x}/{x + y}/{x + y + z}' for x, y, z in split_counts(t, split, B)]
            rows.append(dict(pde=pde, arm=label, threshold=thr, n=len(t), budget=B, F_half=short, F1=long, F2=long + est,
                             contrast=est, ci_low=lo, ci_high=hi, level=level, p_value=p,
                             contrast_pooled=policy_success(t, c, B, 2) - long, sets=' '.join(sets),
                             verdict=verdict(lo, hi, short, long)))
            r = rows[-1]
            report.append(f'  {pde} {label} at {100 * thr:g}%: F1 {long:.2f}, F2 {r["F2"]:.2f}, difference {est:+.3f} '
                          f'[{lo:+.3f}, {hi:+.3f}], p = {p:.2g}: {r["verdict"]}. By {B // 2:,} / by {B:,} / runs in each '
                          f'set: {", ".join(sets)}; pooled over sets {r["contrast_pooled"]:+.3f}')
    return rows


def groups_section(a, rng, reps, report):
    rows, tables = [], []
    B = a['analysis']['budget']
    report += ['', '2. ALL ARMS: hazard class and restart advantage (second-sweep criteria, 95% intervals)']
    for pde in EQUATIONS:
        for label, sweep, stage, value in arms(pde, a):
            if not available(sweep, stage, value):
                report.append(f'  {pde} {label}: no data')
                continue
            if sweep == SUBDIR and unfinished(sweep, stage, value, a):
                report.append(f'  {pde} {label}: unfinished runs, not analysed')
                continue
            g, traces = group(sweep, stage, value)
            for thr in a['thresholds']:
                t, c, split = times(sweep, stage, value, thr)
                summ, _ = summarise(g, traces, thr, rng, reps)
                F = policy_values(t, c, split, B)
                row = dict(pde=pde, arm=label, threshold=thr, F1=F[0], F2=F[1], F4=F[2], contrast_k2=F[1] - F[0],
                           contrast_ci_low='', contrast_ci_high='', **summ)
                if np.all(np.isfinite(t) | (c >= B)):
                    row['contrast_ci_low'], row['contrast_ci_high'], _ = lr_interval(t, split, B, 0.95)
                row.update(lhr_row(t, c, split, B, rng, 1000))
                enough = summ['events'] >= MIN_EVENTS
                row['hazard'] = hazard_class(row) if enough else 'too few events'
                row['advantage'] = enough and (summ['gain_k2_ci_low'] > 0 or summ['gain_k4_ci_low'] > 0)
                row['against'] = row['hazard'] == 'rising' and row['contrast_ci_low'] != '' and row['contrast_ci_low'] > 0
                rows.append(row)
                tables += [dict(pde=pde, arm=label, threshold=thr, **b) for b in life_table6(t, c, B)]
                report.append(
                    f'  {pde} {label} {100 * thr:g}%: {summ["events"]}/{summ["n"]}, median '
                    f'{fmt(summ["median_success"], ",.0f")}, F1/F2/F4 at {B:,} {row["F1"]:.2f}/{row["F2"]:.2f}/{row["F4"]:.2f}, F2-F1 '
                    f'{F[1] - F[0]:+.2f} [{fmt(row["contrast_ci_low"], "+.2f")}, {fmt(row["contrast_ci_high"], "+.2f")}], '
                    f'shape {fmt(summ["weibull_shape"])} [{fmt(summ["shape_ci_low"])}, {fmt(summ["shape_ci_high"])}], late ratio '
                    f'{fmt(row["lhr"])} [{fmt(row["lhr_ci_low"])}, {fmt(row["lhr_ci_high"])}]: {row["hazard"]}, '
                    f'{"restart advantage" if row["advantage"] else "no restart advantage"}')
    new = [r for r in rows if r['arm'].startswith('SA') and r['hazard'] != 'too few events']
    report.append(f'  Self-adaptive groups with a rising hazard in which restarts win at {B:,} (against the diagnosis): '
                  f'{sum(r["against"] for r in new)} of {len(new)}')
    return rows, tables


def comparison_section(a, rng, reps, report):
    rows, B = [], a['analysis']['budget']
    report += ['', '3. SELF-ADAPTIVE AGAINST CONTROL (95% intervals, exploratory)']

    def stats_(t, c, split):
        F = policy_values(t, c, split, B)
        return success_by(t, c, B // 2), success_by(t, c, B), median_time(t, c), F[1] - F[0], F[2] - F[0]

    def compare(x, y):
        """SA minus control, except the median, which is a ratio: inf when only SA never reaches one half, 0 when
        only the control does not, undefined (nan) when neither does."""
        x, y = np.atleast_2d(x), np.atleast_2d(y)
        d = np.full(x.shape, np.nan)
        cols = [0, 1, 3, 4]
        d[:, cols] = x[:, cols] - y[:, cols]
        defined = np.isfinite(x[:, 2]) | np.isfinite(y[:, 2])
        d[defined, 2] = x[defined, 2] / y[defined, 2]
        return d
    names = ('success_by_half', 'success_by_cap', 'median_ratio', 'contrast_k2', 'contrast_k4')
    for pde in EQUATIONS:
        (_, *ctl), *others = arms(pde, a)
        if not available(*ctl) or unfinished(*ctl, a):
            report.append(f'  {pde}: control missing or unfinished, no comparison')
            continue
        for label, *arm in others:
            if not label.startswith('SA') or not available(*arm):
                continue
            if unfinished(*arm, a):
                report.append(f'  {pde} {label}: unfinished runs, not compared')
                continue
            for thr in a['thresholds']:
                t0, c0, s0 = times(*ctl, thr)
                t1, c1, s1 = times(*arm, thr)
                est = compare(stats_(t1, c1, s1), stats_(t0, c0, s0))[0]
                b = compare(boot_many(t1, c1, s1, stats_, rng, reps), boot_many(t0, c0, s0, stats_, rng, reps))
                row = dict(pde=pde, arm=label, threshold=thr)
                for i, name in enumerate(names):
                    lo, hi = ci(b[:, i])
                    row.update({name: est[i], f'{name}_ci_low': lo, f'{name}_ci_high': hi})
                row['median_ratio_undefined'] = float(np.mean(np.isnan(b[:, 2])))
                if row['median_ratio_undefined'] > MAX_UNDEFINED:  # the rest would be a biased selection
                    row['median_ratio_ci_low'] = row['median_ratio_ci_high'] = math.nan
                rows.append(row)
                report.append(f'  {pde} {label} {100 * thr:g}%: ' + '; '.join(
                    f'{n.replace("_", " ")} {fmt(row[n], ".2f" if n == "median_ratio" else "+.2f")} '
                    f'[{fmt(row[n + "_ci_low"])}, {fmt(row[n + "_ci_high"])}]' for n in names)
                    + (f' (undefined in {100 * row["median_ratio_undefined"]:.0f}% of replicates)'
                       if row['median_ratio_undefined'] else ''))
    return rows


def conclusions_section(a, primary, groups, comparison, report):
    q, rows = a['analysis'], []
    label = f'SA {q["primary_sa_lr"]:g}'
    report += ['', '3b. CONCLUSIONS by the tables fixed in the protocol (each at its own error threshold and budget)']
    for pde in EQUATIONS:
        v = {r['arm']: r['verdict'] for r in primary if r['pde'] == pde}
        row = next((r for r in comparison if (r['pde'], r['arm'], r['threshold']) == (pde, label, q['primary_threshold'][pde])), None)
        if len(v) < 2 or row is None:
            report.append(f'  {pde}: not available until both arms are finished')
            continue
        rows.append(dict(pde=pde, threshold=row['threshold'], control=v['control'], adaptive=v[label],
                         effect=weights_effect(v['control'], v[label]), strength=strength(row),
                         fewer_failures=row['success_by_cap_ci_low'] > 0))
        r = rows[-1]
        report.append(f'  {pde}: control "{r["control"]}", {label} "{r["adaptive"]}": {r["effect"]}. The arm is '
                      f'{r["strength"]} relative to the control. Fewer runs that never succeed: '
                      f'{"yes" if r["fewer_failures"] else "not shown"}')
        for x in groups:
            if x['pde'] == pde and x['arm'] in v and x['threshold'] == r['threshold']:
                report.append(f'    {x["arm"]}: one run {x["F1"]:.2f}, two restarts {x["F2"]:.2f}, four {x["F4"]:.2f}')
    return rows


def choose(t, c, split, idx, budget):
    """Position in KS of the policy a pilot (the runs idx) picks. As in the recipe, the pilot's runs are pooled
    into one curve. The first maximum counts, so ties go to one run."""
    return int(np.argmax([policy_success(t[idx], c[idx], budget, k) for k in KS]))


def draw(split, size, rng):
    sets = np.unique(split)
    return np.concatenate([rng.choice(np.flatnonzero(split == s), size // len(sets), replace=False) for s in sets])


def pilot_section(a, rng, report):
    """Loss of success from following a pilot, always measured on runs that are not in the pilot."""
    q, rows, B = a['analysis'], [], a['analysis']['budget']
    report += ['', f'4. PILOTS of {q["pilot_size"]} runs ({q["pilot_reps"]} per case) at {B:,}, scored on runs outside the pilot. '
               'Loss = success of the best k on the scoring runs minus that of the chosen k']
    for pde in EQUATIONS:
        known = [x for x in arms(pde, a) if x[1] == SUBDIR and available(*x[1:]) and not unfinished(*x[1:], a)]
        for thr in a['thresholds']:
            control = None
            for label, *arm in known:
                t, c, split = times(*arm, thr)
                if label == 'control':
                    control = t, c, split
                full = policy_values(t, c, split, B)
                same, other, always = [], [], []
                for _ in range(q['pilot_reps']):
                    idx = draw(split, q['pilot_size'], rng)
                    rest = np.setdiff1d(np.arange(len(t)), idx)
                    F = policy_values(t[rest], c[rest], split[rest], B)
                    same.append(F.max() - F[choose(t, c, split, idx, B)])
                    always.append(F.max() - F[0])
                    if control is not None and label != 'control':  # the control's runs are all separate runs
                        other.append(full.max() - full[choose(*control, draw(control[2], q['pilot_size'], rng), B)])
                cross = []  # all runs of one point set choose; the other sets are scored
                for s in np.unique(split):
                    out = split != s
                    F = policy_values(t[out], c[out], split[out], B)
                    cross.append(F.max() - F[choose(t, c, split, np.flatnonzero(~out), B)])
                rows.append(dict(pde=pde, arm=label, threshold=thr, budget=B, F1=full[0], F2=full[1], F4=full[2],
                                 best_k=KS[int(np.argmax(full))], loss_pilot=float(np.mean(same)),
                                 loss_pilot_max=float(np.max(same)), loss_always_one_run=float(np.mean(always)),
                                 loss_new_point_set=float(np.mean(cross)),
                                 loss_control_pilot=float(np.mean(other)) if other else math.nan))
                r = rows[-1]
                report.append(f'  {pde} {label} {100 * thr:g}%: best k = {r["best_k"]}; mean loss {r["loss_pilot"]:.3f} with a '
                              f'pilot, {r["loss_always_one_run"]:.3f} always using one run, {r["loss_new_point_set"]:.3f} with a '
                              f'pilot on another point set, {fmt(r["loss_control_pilot"], ".3f")} with a pilot of the control')
    return rows


def checks_section(a, report):
    rows = []
    report += ['', '5. CHECKS']
    for pde in EQUATIONS:
        for label, sweep, stage, value in arms(pde, a):
            if sweep != SUBDIR or not available(sweep, stage, value):
                continue
            g, traces = group(sweep, stage, value)
            err = np.array([traces[r['run_id']]['err'][-1] for r in g])
            thr = a['analysis']['primary_threshold'][pde]
            won = np.isfinite(times(sweep, stage, value, thr)[0])
            bad = np.array([r['nonfinite_step'] not in ('', None) for r in g])
            ids = {r['run_id'] for r in g}
            final = {}
            for p in (data_dir() / sweep / 'runs' / stage).glob('*/weights.csv'):
                for w in read_csv(p):
                    if w['run_id'] in ids:
                        final[w['run_id']] = w  # rows are in step order

            def weight(name):
                x = [float(w[name]) for w in final.values() if w[name] not in ('', None)]
                return float(np.median(x)) if x else math.nan
            rows.append(dict(pde=pde, arm=label, n=len(g), unfinished=unfinished(sweep, stage, value, a),
                             nonfinite=int(bad.sum()), nonfinite_after_success=int((bad & won).sum()),
                             success_then_above_threshold=int((won & ~(err <= thr)).sum()),
                             final_error_median=float(np.nanmedian(err)) if np.isfinite(err).any() else math.nan,
                             **{f'weight_{n}': weight(n) for n in ('collocation_mean', 'collocation_max', 'initial_mean',
                                                                      'initial_max', 'boundary_mean', 'boundary_max')}))
            r = rows[-1]
            report.append(f'  {pde} {label}: {r["n"]} runs, {r["unfinished"]} unfinished, {r["nonfinite"]} non-finite '
                          f'({r["nonfinite_after_success"]} of them after success); {r["success_then_above_threshold"]} succeeded and '
                          f'ended above the threshold; median '
                          f'final error {100 * r["final_error_median"]:.2f}%; median final weights: collocation mean '
                          f'{fmt(r["weight_collocation_mean"], ".3g")}, max {fmt(r["weight_collocation_max"], ".3g")}; initial mean '
                          f'{fmt(r["weight_initial_mean"], ".3g")}, max {fmt(r["weight_initial_max"], ".3g")}; '
                          f'boundary mean {fmt(r["weight_boundary_mean"], ".3g")}, max {fmt(r["weight_boundary_max"], ".3g")}')
    return rows


def figure(a, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(EQUATIONS), figsize=(9, 3.6), sharey=True)
    for ax, pde in zip(axes, EQUATIONS):
        thr = a['analysis']['primary_threshold'][pde]
        for (label, *arm), colour, ls in zip(arms(pde, a), ('#222222', '#0072B2', '#D55E00', '#888888'), ('-', '-', '-', ':')):
            if available(*arm):
                t, c, _ = times(*arm, thr)
                grid, F = km(t, c)
                ax.step(grid / 1000, F, where='post', color=colour, ls=ls, label=label)
        ax.set(title=f'{pde}, error at most {100 * thr:g}%', xlabel='updates (thousands)', ylim=(0, 1.02))
    axes[0].set_ylabel('share of runs that succeeded')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'adaptive_completion.png', dpi=200)
    plt.close(fig)


def analyze(out, reps=None, shape_reps=None, pilot_reps=None):
    a = config()
    q = a['analysis']
    reps, shape_reps = reps or q['bootstrap_reps'], shape_reps or q['shape_reps']
    q['pilot_reps'] = pilot_reps or q['pilot_reps']
    if not (data_dir() / SUBDIR / 'run_summary.csv').exists():
        raise SystemExit(f'No runs under {data_dir() / SUBDIR}')
    out.mkdir(parents=True, exist_ok=True)
    report = ['Self-adaptive loss weights (docs/PINN_ADAPTIVE.md). Section 1 is confirmatory; the rest is exploratory.',
              *([] if (data_dir() / 'sweep2' / 'run_summary.csv').exists() else
                ['WARNING: no sweep2 folder under PINN_DATA, so the comparison with the earlier runs is missing.']),
              f'Bootstrap (sections 2 and 3): {reps} split-stratified replicates ({shape_reps} for Weibull shapes and gains); seed {q["seed"]}.']
    # One stream per section, so that no section's draws depend on another section.
    rng = [np.random.default_rng([q['seed'], i]) for i in range(3)]
    primary = confirmatory(a, report)
    groups, tables = groups_section(a, rng[0], shape_reps, report)
    comparison = comparison_section(a, rng[1], reps, report)
    conclusions = conclusions_section(a, primary, groups, comparison, report)
    pilots = pilot_section(a, rng[2], report)
    checks = checks_section(a, report)
    for name, rows in (('confirmatory', primary), ('groups', groups), ('life_tables', tables), ('comparison', comparison),
                       ('conclusions', conclusions),
                       ('pilots', pilots), ('checks', checks)):
        if rows:
            write_csv(out / f'adaptive_{name}.csv', rows, list(dict.fromkeys(k for r in rows for k in r)))
    figure(a, out)
    (out / 'adaptive_report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report))
    return dict(primary=primary, groups=groups, comparison=comparison, conclusions=conclusions, pilots=pilots, checks=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('output/pinn/adaptive'))
    a = p.parse_args()
    analyze(a.out)


if __name__ == '__main__':
    main()
