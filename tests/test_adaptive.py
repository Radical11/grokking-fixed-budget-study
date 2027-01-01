"""Tests for self-adaptive loss weights (docs/PINN_ADAPTIVE.md) and their analysis."""
import csv
import json
import math

import numpy as np
import pytest
import torch

from pinn.ensemble import TRACE_FIELDS, pinn_losses, self_adaptive_weights, signature, train_batch
from pinn.model import EnsembleMLP
from pinn.pde import make_problem
from pinn.sampling import sample_points, to_tensors
from pinn.study import BATCH_KEYS, ROOT, read_csv

SA = dict(loss_weighting='self_adaptive', sa_lr=0.1, sa_betas=[0.9, 0.999], sa_eps=1e-7, sa_log_every=100)


def _cfg(seeds=(7300, 7301), **kw):
    from pinn.sweep import base_config
    c = base_config()
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device='cpu', cpu_threads=1, version='t', batch_id='b', stage='t', pde='reaction', rho=6, beta=None,
               split_seed=c['split_seeds'][0], weight_decay=0.0, n_collocation=100, max_updates=400, eval_every=100,
               checkpoint_every=10 ** 6, members=[dict(run_id=f'r{s}', init_seed=s) for s in seeds])
    cfg.update(kw)
    return cfg


def _setup(cfg):
    p = make_problem(cfg)
    pts = to_tensors(sample_points(p, cfg['split_seed'], cfg['n_collocation'], cfg['n_initial'], cfg['n_boundary'],
                                   cfg['n_test_residual']), 'cpu')
    return p, pts, EnsembleMLP([m['init_seed'] for m in cfg['members']], cfg['width'], cfg['depth'], p.lower, p.upper)


def test_unit_weights_are_equal_weighting():
    cfg = _cfg(**SA)
    p, pts, model = _setup(cfg)
    w, _ = self_adaptive_weights(cfg, 2, torch.float32, 'cpu')
    assert {k: tuple(v.shape) for k, v in w.items()} == {k: (2, cfg[f'n_{k}']) for k in ('collocation', 'initial', 'boundary')}
    for a, b in zip(pinn_losses(p, model, pts), pinn_losses(p, model, pts, w)):
        assert torch.equal(a, b)


def test_weighted_loss_matches_its_definition():
    cfg = _cfg(**SA)
    p, pts, model = _setup(cfg)
    g = torch.Generator().manual_seed(0)
    w = dict(collocation=1 + torch.rand(2, 100, generator=g), initial=1 + torch.rand(2, cfg['n_initial'], generator=g),
             boundary=1 + torch.rand(2, cfg['n_boundary'], generator=g))
    res, ini, bnd = pinn_losses(p, model, pts, w)
    X = pts['collocation'].expand(2, -1, -1).clone().requires_grad_(True)
    r = p.residual(model, X)
    X0 = torch.stack((pts['initial_x'], torch.zeros_like(pts['initial_x'])), -1).expand(2, -1, -1)
    e = model(X0) - pts['initial_u']
    assert torch.allclose(res, ((w['collocation'] * r) ** 2).mean(-1))
    assert torch.allclose(ini, ((w['initial'] * e) ** 2).mean(-1))
    tb = pts['boundary_t'].expand(2, -1)
    left, right = (model(torch.stack((torch.full_like(tb, x), tb), -1)) for x in (p.lower[0], p.upper[0]))
    assert torch.allclose(bnd, ((w['boundary'] * (left - right)) ** 2).mean(-1))


def test_first_weight_update_is_ascent():
    """One Adam step from 1: lambda + lr * g / (|g| + eps) with g = d loss / d lambda = 2 e^2 / N >= 0."""
    cfg = _cfg(**SA)
    p, pts, model = _setup(cfg)
    w, opt = self_adaptive_weights(cfg, 2, torch.float32, 'cpu')
    sum(x.sum() for x in pinn_losses(p, model, pts, w)).backward()
    X0 = torch.stack((pts['initial_x'], torch.zeros_like(pts['initial_x'])), -1).expand(2, -1, -1)
    g = 2 * (model(X0) - pts['initial_u']).detach() ** 2 / cfg['n_initial']
    assert torch.allclose(w['initial'].grad, g, rtol=1e-4)
    opt.step()
    assert torch.allclose(w['initial'].detach(), 1 + 0.1 * g / (g + 1e-7), rtol=1e-5)
    assert (w['collocation'] >= 1).all()


def test_weights_change_training_but_not_the_reported_losses(tmp_path):
    train_batch(_cfg(), tmp_path / 'equal')
    train_batch(_cfg(**SA), tmp_path / 'sa')
    a, b = read_csv(tmp_path / 'equal' / 'trace.csv'), read_csv(tmp_path / 'sa' / 'trace.csv')
    assert [r for r in a if r['step'] == '0'] == [r for r in b if r['step'] == '0'] and a != b
    for r in b:  # the trace holds unweighted losses, so thresholds mean the same in every arm
        assert float(r['train_loss']) == pytest.approx(sum(float(r[k]) for k in ('residual_loss', 'initial_loss', 'boundary_loss')), rel=1e-5)
    log = read_csv(tmp_path / 'sa' / 'weights.csv')
    assert [int(r['step']) for r in log if r['run_id'] == 'r7300'] == [100, 200, 300, 400]
    assert all(float(r['collocation_max']) >= float(r['collocation_mean']) > 1 for r in log)
    assert all(float(r['boundary_max']) >= float(r['boundary_mean']) > 1 for r in log)
    assert not (tmp_path / 'equal' / 'weights.csv').exists()


def test_shorter_run_is_a_prefix(tmp_path):
    train_batch(_cfg(**SA), tmp_path / 'long')
    train_batch(_cfg(**{**SA, 'max_updates': 200}), tmp_path / 'short')
    for name in ('trace.csv', 'weights.csv'):
        assert read_csv(tmp_path / 'short' / name) == [r for r in read_csv(tmp_path / 'long' / name) if int(r['step']) <= 200]


def test_resumed_training_matches_continuous(tmp_path):
    """Chunks of 150 stop between log points, so weights, their optimiser and the log must all be restored."""
    from pinn.sweep import train_adam_chunked
    train_batch(_cfg(**SA), tmp_path / 'whole')
    train_adam_chunked(_cfg(**SA), tmp_path / 'parts', 150)
    for name in ('trace.csv', 'weights.csv'):
        assert read_csv(tmp_path / 'whole' / name) == read_csv(tmp_path / 'parts' / name)


def test_members_do_not_affect_each_other():
    """Loss, network gradients and weight gradients of a member are the same alone and in a batch."""
    out = []
    for seeds in ((7300, 7301, 7302), (7301,)):
        cfg = _cfg(seeds=seeds, **SA)
        p, pts, model = _setup(cfg)
        w, _ = self_adaptive_weights(cfg, len(seeds), torch.float32, 'cpu')
        sum(x.sum() for x in pinn_losses(p, model, pts, w)).backward()
        i = seeds.index(7301)
        out.append([v.grad[i] for v in (*model.weights, *w.values())])
    for a, b in zip(*out):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-7)


def test_unsupported_combinations_are_refused(tmp_path):
    with pytest.raises(ValueError, match='resampling'):
        train_batch(_cfg(**SA, resample_every=10), tmp_path / 'a')
    with pytest.raises(ValueError, match='periodic'):
        train_batch(_cfg(**SA, pde='wave', c=1.0), tmp_path / 'w')
    with pytest.raises(ValueError, match='Unknown loss_weighting'):
        train_batch(_cfg(loss_weighting='other'), tmp_path / 'b')
    from pinn.lbfgs import lbfgs_config, train_lbfgs_batch
    with pytest.raises(ValueError, match='equal loss weights'):
        train_lbfgs_batch(_cfg(**SA, adam_steps=100, lbfgs=lbfgs_config()['lbfgs']), tmp_path / 'c')


@pytest.fixture
def adaptive(monkeypatch, tmp_path):
    from pinn import sweep, sweep2_analysis
    monkeypatch.setattr(sweep, 'SWEEP_CONFIG', ROOT / 'configs' / 'pinn_adaptive.json')
    monkeypatch.setenv('PINN_DATA', str(tmp_path))
    monkeypatch.delenv('PINN_CPU_THREADS', raising=False)
    for cache in ('_ROWS', '_DATA', '_TIMES'):
        monkeypatch.setattr(sweep2_analysis, cache, {})
    return sweep


def test_plan(adaptive):
    s = adaptive
    assert s.all_seeds_disjoint() and s.root().name == 'adaptive'
    rows = [r for n in s.stages() for r in s.plan(n)]
    assert len(rows) == 540 and {r['max_updates'] for r in rows} == {200000}
    assert {r['split_seed'] for r in rows} == {20261204, 20261205, 20261206}
    order = [w[2][0]['split_seed'] for w in s.pending_batches(s.stages())]
    assert order == sorted(order) and len(order) == 18  # every arm's first point set before any second


def test_control_equals_the_second_sweep(adaptive, monkeypatch):
    """The control repeats sweep 2's advection beta = 30 and reaction rho = 6 with new seeds only."""
    s = adaptive

    def configs(names):
        return {n: s.batch_config(n, next(g for g in s.batches(s.plan(n)).values() if g[0]['value'] in (30, 6))) for n in names}
    new = configs(('adv_ctl', 'rea_ctl'))
    monkeypatch.setattr(s, 'SWEEP_CONFIG', ROOT / 'configs' / 'pinn_sweep2.json')
    old = configs(('adv_zoom', 'rea_zoom'))
    for a, b in (('adv_ctl', 'adv_zoom'), ('rea_ctl', 'rea_zoom')):
        differ = {k for k in new[a].keys() | old[b].keys() if new[a].get(k) != old[b].get(k)}
        assert differ == {'version', 'batch_id', 'stage', 'members'}


def test_arms_differ_only_in_the_weighting(adaptive):
    s = adaptive
    for ctl, sa in (('adv_ctl', 'adv_sa'), ('rea_ctl', 'rea_sa')):
        a = s.batch_config(ctl, next(iter(s.batches(s.plan(ctl)).values())))
        for g in s.batches(s.plan(sa)).values():
            b = s.batch_config(sa, g)
            differ = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} - {'split_seed'}
            assert differ == {'batch_id', 'stage', 'members', 'loss_weighting', 'sa_lr', 'sa_betas', 'sa_eps', 'sa_log_every'}
            assert b['sa_lr'] in (0.1, 0.005) and signature(a) != signature(b)


def test_verdicts():
    from pinn.adaptive_analysis import verdict
    assert verdict(0.02, 0.2, 0.5, 0.6) == 'restarts win' and verdict(-0.4, -0.1, 0.4, 0.9) == 'one run wins'
    assert verdict(0, 0, 1, 1) == 'tie at the ceiling' and verdict(0, 0, 0, 0) == 'tie at the floor'
    assert verdict(-0.1, 0.1, 0.4, 0.6) == 'undecided' and verdict(-0.1, 0.1, 0.01, 0.97) == 'undecided'
    assert verdict(-0.01, -0.001, 0.96, 1) == 'tie at the ceiling'  # too small a difference to matter


def test_conclusions_need_both_arms():
    from pinn.adaptive_analysis import strength, weights_effect
    R, O, U = 'restarts win', 'one run wins', 'undecided'
    assert 'same' in weights_effect(R, R) and 'changes' in weights_effect(R, O)
    assert all(weights_effect(*v).startswith('no conclusion') for v in ((U, R), (R, U), ('tie at the ceiling', O)))
    assert 'more, shorter runs may not' in weights_effect(R, 'tie at the ceiling') and 'fails' in weights_effect(O, 'tie at the floor')

    def row(a, b, c, d):
        return dict(success_by_cap_ci_low=a, success_by_cap_ci_high=b, median_ratio_ci_low=c, median_ratio_ci_high=d)
    assert strength(row(0.1, 0.3, 0.8, 1.2)) == 'stronger' and strength(row(-0.3, -0.1, 0.8, 1.2)) == 'weaker'
    assert strength(row(-0.3, -0.1, 0.4, 0.6)) == 'mixed' and strength(row(-0.1, 0.1, 0.8, 1.2)) == 'not shown to differ'
    assert strength(row(-0.1, 0.1, math.nan, math.nan)) == 'not shown to differ' and strength(row(0.1, 0.3, math.nan, math.nan)) == 'stronger'


def _arm(counts):
    """Runs of each point set as (successes by 100k, successes by 200k but later, never)."""
    t = np.concatenate([[50000.0] * x + [150000.0] * y + [math.inf] * z for x, y, z in counts])
    return t, np.full(len(t), 200000.0), np.repeat(np.arange(len(counts)), [sum(n) for n in counts])


def test_likelihood_interval_covers_the_estimate_and_matches_a_direct_fit():
    from scipy.optimize import minimize
    from scipy.stats import chi2
    from pinn.adaptive_analysis import contrast, lr_interval, lr_statistic
    counts = [(15, 5, 10), (18, 3, 9), (12, 9, 9)]
    t, c, s = _arm(counts)
    lo, hi, p = lr_interval(t, s, 200000, 0.95)
    assert lo < contrast(t, c, s, 200000, 2) < hi and (p < 0.05) == (lo > 0 or hi < 0)

    def nll(v):
        a, b = v[:3], v[3:]
        return -sum(x * np.log(a[i]) + y * np.log(b[i] - a[i]) + z * np.log(1 - b[i]) for i, (x, y, z) in enumerate(counts))
    fit = minimize(nll, [0.45] * 3 + [0.7] * 3, method='SLSQP', bounds=[(0.05, 0.95)] * 6, options=dict(ftol=1e-12, maxiter=500),
                   constraints=dict(type='eq', fun=lambda v: np.sum(1 - (1 - v[:3]) ** 2 - v[3:])))
    best = -sum(k * np.log(k / 30) for n in counts for k in n)
    d, stat = lr_statistic(counts)
    assert stat[np.argmin(abs(d))] == pytest.approx(2 * (fit.fun - best), abs=0.02)
    assert p == pytest.approx(chi2.sf(2 * (fit.fun - best), 1), abs=0.01)


def test_no_false_win_near_the_ceiling():
    """84 of 90 by half the budget and the rest later: a bootstrap called this a win for one run."""
    from pinn.adaptive_analysis import lr_interval, verdict
    for counts in ([(28, 2, 0)] * 3, [(27, 3, 0)] * 3, [(30, 0, 0)] * 3):
        t, c, s = _arm(counts)
        lo, hi, _ = lr_interval(t, s, 200000, 0.9875)
        assert lo <= 0 <= hi, (counts, lo, hi)
        assert 'win' not in verdict(lo, hi, np.mean(t <= 1e5), 1.0)


def test_contrast_is_taken_within_point_sets():
    """No set gains from restarts, so neither may the average, although the pooled curve suggests a gain."""
    from pinn.adaptive_analysis import contrast, lr_interval, policy_success
    t, c, s = _arm([(0, 0, 40), (20, 10, 10), (40, 0, 0)])  # F2 - F1 = 0 in every set
    assert contrast(t, c, s, 200000, 2) == pytest.approx(0)
    assert policy_success(t, c, 200000, 2) - policy_success(t, c, 200000, 1) > 0.1
    lo, hi, p = lr_interval(t, s, 200000, 0.9875)
    assert lo < 0 < hi and p > 0.9


def test_contrast_by_hand():
    """20 of 40 runs succeed by 100k and 4 more by 200k: F2 = 1 - 0.5^2 = 0.75, F1 = 0.6."""
    from pinn.adaptive_analysis import contrast, policy_success
    t = np.array([50000.0] * 20 + [150000.0] * 4 + [math.inf] * 16)
    c = np.full(40, 200000.0)
    assert policy_success(t, c, 200000, 1) == pytest.approx(0.6)
    assert contrast(t, c, np.zeros(40), 200000, 2) == pytest.approx(0.15)
    with pytest.raises(ValueError, match='evaluation grid'):
        contrast(t, c, np.zeros(40), 200100, 2)


def _fake(sweep, success, drop=0):
    """Fake finished runs of every stage; success(stage, value, i) gives run i's success time or None."""
    cap, steps = 200000, np.arange(0, 200001, 10000)
    for name in sweep.stages():
        for batch_id, g in sweep.batches(sweep.plan(name)).items():
            d = sweep.batch_dir(name, batch_id)
            d.mkdir(parents=True)
            runs = []
            with (d / 'trace.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(TRACE_FIELDS)
                for i, r in enumerate(g):
                    ts = success(name, r['value'], i)
                    # three consecutive checks end at ts
                    at = sorted(set(steps.tolist()) | ({ts - 200, ts - 100, ts} if ts else set()))
                    w.writerows([r['run_id'], s, 1, 1, 0, 0, 1, 0.005 if ts and s >= ts - 200 else 0.5] for s in at)
                    runs.append(dict(run_id=r['run_id'], completed_updates=cap, success_time=ts, success_event=ts is not None,
                                     nonfinite_step=None, final_rel_l2=0.005 if ts else 0.5))
            status = 'paused' if drop and name == 'adv_sa' else 'completed'
            (d / 'summary.json').write_text(json.dumps(dict(status=status, completed_updates=cap, runs=runs, elapsed_seconds=1,
                                                            device_name='cpu')))
    sweep.export()


def _slow_or_stuck(name, value, i):
    if name.startswith('adv'):
        return 105000 + 3000 * i  # slow: nobody by 100k, everybody by 200k
    return 20000 + 1000 * i if i < 15 else None  # stuck: half succeed early, the rest never


def test_analysis_recovers_known_answers(adaptive, tmp_path):
    from pinn.adaptive_analysis import analyze
    _fake(adaptive, _slow_or_stuck)
    r = analyze(tmp_path / 'out', reps=50, shape_reps=5, pilot_reps=10)
    primary, groups, comparison, pilots, checks = (r[k] for k in ('primary', 'groups', 'comparison', 'pilots', 'checks'))
    assert all('same' in x['effect'] and x['strength'] == 'not shown to differ' for x in r['conclusions']) and len(r['conclusions']) == 2
    assert {(r['pde'], r['arm']): r['verdict'] for r in primary} == {
        ('advection', 'control'): 'one run wins', ('advection', 'SA 0.1'): 'one run wins',
        ('reaction', 'control'): 'restarts win', ('reaction', 'SA 0.1'): 'restarts win'}
    assert {r['threshold'] for r in primary if r['pde'] == 'reaction'} == {0.1}
    assert next(r for r in primary if r['pde'] == 'reaction')['contrast'] == pytest.approx(0.25)
    adv = [r for r in groups if r['pde'] == 'advection']
    assert all(r['hazard'] == 'rising' and not r['advantage'] for r in adv) and len(groups) == 2 * 3 * 4
    assert all(r['advantage'] for r in groups if r['pde'] == 'reaction')
    assert all(r['success_by_cap'] == 0 and r['contrast_k2'] == 0 for r in comparison)
    assert all(r['loss_control_pilot'] == 0 for r in pilots if r['arm'] != 'control')
    assert all(r['unfinished'] == 0 and r['nonfinite'] == 0 for r in checks)
    assert (tmp_path / 'out' / 'adaptive_completion.png').exists()


def test_unfinished_arm_is_not_tested(adaptive, tmp_path):
    from pinn.adaptive_analysis import confirmatory, config
    _fake(adaptive, _slow_or_stuck, drop=1)
    report = []
    rows = confirmatory(config(), report)
    assert ('advection', 'SA 0.1') not in {(r['pde'], r['arm']) for r in rows} and len(rows) == 3
    assert any('90 runs unfinished' in line for line in report)
    from pinn.adaptive_analysis import comparison_section, groups_section
    rng = np.random.default_rng(0)
    assert not [r for r in comparison_section(config(), rng, 5, report) if r['pde'] == 'advection']
    assert {r['arm'] for r in groups_section(config(), rng, 5, report)[0] if r['pde'] == 'advection'} == {'control'}


def test_ratio_of_medians_is_dropped_when_often_undefined(adaptive):
    """Both arms succeed in 4 of 10 runs: most replicates have no median, so no ratio may be claimed."""
    from pinn.adaptive_analysis import comparison_section, config, strength
    _fake(adaptive, lambda name, value, i: 20000 + 1000 * i if i < 12 else None)
    rows = comparison_section(config(), np.random.default_rng(0), 200, [])
    assert len(rows) == 16 and all(r['median_ratio_undefined'] > 0.5 and math.isnan(r['median_ratio_ci_low']) for r in rows)
    assert all(strength(r) == 'not shown to differ' for r in rows)
