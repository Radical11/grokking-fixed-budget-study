"""Tests for the second sweep: step-based decay, resampling, float64 and per-stage settings."""
import numpy as np
import pytest
import torch

from pinn.study import BATCH_KEYS, ROOT, read_csv


def _cfg(**kw):
    from pinn.sweep import base_config
    c = base_config()
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device='cpu', cpu_threads=1, version='t', batch_id='b', stage='t', pde='advection', beta=20,
               split_seed=c['split_seeds'][0], weight_decay=0.0, n_collocation=200, max_updates=600, eval_every=100,
               checkpoint_every=10 ** 6, members=[dict(run_id=f'r{j}', init_seed=7100 + j) for j in range(2)])
    cfg.update(kw)
    return cfg


def _trace(path):
    return read_csv(path / 'trace.csv')


def test_exponential_decay_values():
    from pinn.ensemble import learning_rate
    cfg = dict(learning_rate=1e-3, lr_schedule='exponential', lr_decay_rate=0.9, lr_decay_every=1000)
    assert learning_rate(cfg, 1) == pytest.approx(1e-3)
    assert learning_rate(cfg, 1001) == pytest.approx(9e-4)
    assert learning_rate(cfg, 60000) == pytest.approx(1e-3 * 0.9 ** 59.999)


def test_exponential_decay_keeps_prefix_property(tmp_path):
    """A step-based schedule does not depend on the cap: a shorter run is a prefix of a longer one."""
    from pinn.ensemble import train_batch
    kw = dict(lr_schedule='exponential', lr_decay_rate=0.5, lr_decay_every=100)
    train_batch(_cfg(max_updates=600, **kw), tmp_path / 'long')
    train_batch(_cfg(max_updates=300, **kw), tmp_path / 'short')
    long, short = _trace(tmp_path / 'long'), _trace(tmp_path / 'short')
    assert short == [r for r in long if int(r['step']) <= 300]
    assert _trace(tmp_path / 'long') != _trace_constant(tmp_path)


def _trace_constant(tmp_path):
    from pinn.ensemble import train_batch
    train_batch(_cfg(), tmp_path / 'constant')
    return _trace(tmp_path / 'constant')


def test_cosine_still_needs_its_horizon(tmp_path):
    from pinn.ensemble import train_batch
    with pytest.raises(ValueError, match='lr_horizon'):
        train_batch(_cfg(lr_schedule='cosine', lr_horizon=300), tmp_path / 'x')


def test_resampled_collocation():
    from pinn.pde import make_problem
    from pinn.sampling import resampled_collocation, sample_points
    p = make_problem(_cfg())
    fixed = sample_points(p, 20261204, 200, 4, 4, 4)['collocation']
    assert np.array_equal(resampled_collocation(p, 20261204, 200, 0), fixed)
    e1, e2 = resampled_collocation(p, 20261204, 200, 1), resampled_collocation(p, 20261204, 200, 2)
    assert not np.array_equal(e1, fixed) and not np.array_equal(e1, e2)
    assert np.array_equal(e1, resampled_collocation(p, 20261204, 200, 1))
    assert (e1 >= np.array(p.lower)).all() and (e1 <= np.array(p.upper)).all()


def test_resampling_prefix_and_resume(tmp_path):
    """Resampling after M updates: identical to fixed points for the first M updates, different after,
    and training in chunks (resume across an epoch boundary) equals one continuous run."""
    from pinn.ensemble import train_batch
    from pinn.sweep import train_adam_chunked
    train_batch(_cfg(), tmp_path / 'fixed')
    train_batch(_cfg(resample_every=200), tmp_path / 'whole')
    train_adam_chunked(_cfg(resample_every=200), tmp_path / 'parts', 300)
    fixed, whole = _trace(tmp_path / 'fixed'), _trace(tmp_path / 'whole')
    assert [r for r in whole if int(r['step']) <= 200] == [r for r in fixed if int(r['step']) <= 200]
    assert [r for r in whole if int(r['step']) > 200] != [r for r in fixed if int(r['step']) > 200]
    assert _trace(tmp_path / 'parts') == whole
    train_batch(_cfg(resample_every=1000), tmp_path / 'late')  # no new epoch within 600 updates
    assert _trace(tmp_path / 'late') == fixed


def test_float64_training(tmp_path):
    from pinn.ensemble import train_batch
    s64 = train_batch(_cfg(max_updates=200, dtype='float64'), tmp_path / 'f64')
    s32 = train_batch(_cfg(max_updates=200), tmp_path / 'f32')
    state = torch.load(tmp_path / 'f64' / 'checkpoint.pt', map_location='cpu', weights_only=False)
    assert all(v.dtype == torch.float64 for k, v in state['model'].items() if k.startswith(('weights', 'biases')))
    t64, t32 = _trace(tmp_path / 'f64'), _trace(tmp_path / 'f32')
    assert float(t64[0]['rel_l2']) == pytest.approx(float(t32[0]['rel_l2']), rel=1e-5)  # same init
    assert t64 != t32 and s64['status'] == s32['status'] == 'completed'


def test_lbfgs_float64(tmp_path):
    from pinn.lbfgs import lbfgs_config, train_lbfgs_batch
    lb = lbfgs_config()
    cfg = _cfg(max_updates=400, dtype='float64', adam_steps=100, lbfgs=lb['lbfgs'],
               members=[dict(run_id='r0', init_seed=7200)])
    s = train_lbfgs_batch(cfg, tmp_path / 'lb')
    assert s['status'] == 'completed' and s['runs'][0]['completed_updates'] > 100
    with pytest.raises(ValueError, match='fixed points'):
        train_lbfgs_batch(_cfg(max_updates=400, adam_steps=100, lbfgs=lb['lbfgs'], resample_every=10,
                               members=[dict(run_id='r0', init_seed=7200)]), tmp_path / 'lb2')


def test_stalled_runs_counted_as_final():
    """Half the runs succeed at 1,000 and half stall at 2,000 with a cap of 8,000 (an L-BFGS trap).
    Censored at the stall, nothing is known past 2,000; counted as failures to the cap, the curve is flat
    at 0.5 and two runs of 4,000 beat one run of 8,000."""
    from pinn.sweep_analysis import gains, policy_curves, times
    steps_ok, steps_stall = np.arange(0, 3001, 100), np.arange(0, 2001, 100)
    err_ok = np.where(steps_ok >= 1000, 0.001, 0.5)
    traces = {f'ok{i}': dict(steps=steps_ok, err=err_ok) for i in range(10)}
    traces.update({f'st{i}': dict(steps=steps_stall, err=np.full(len(steps_stall), 0.5)) for i in range(10)})
    rows = [dict(run_id=k, max_updates=8000) for k in traces]
    t, c = times(rows, traces, 0.01)
    assert policy_curves(t, c)[0].max() <= 2000
    t, c = times(rows, traces, 0.01, final=True)
    budgets, F = policy_curves(t, c)
    assert budgets.max() == 8000 and F[1][-1] == pytest.approx(0.5)
    assert gains(t, c)[2][0] == pytest.approx(0.25) and gains(t, c)[4][0] == pytest.approx(1 - 0.5 ** 4 - 0.5)


@pytest.fixture
def sweep2(monkeypatch, tmp_path):
    from pinn import sweep
    monkeypatch.setattr(sweep, 'SWEEP_CONFIG', ROOT / 'configs' / 'pinn_sweep2.json')
    monkeypatch.setenv('PINN_DATA', str(tmp_path))
    return sweep


def test_sweep2_plan(sweep2):
    s = sweep2
    assert s.all_seeds_disjoint()
    assert s.root().name == 'sweep2'
    seeds = {r['init_seed'] for n in s.stages() for r in s.plan(n)}
    assert min(seeds) >= 2_000_000 and max(seeds) < 3_000_000
    rows = s.plan('rob_splits')
    assert len({r['split_seed'] for r in rows}) == 10 and len(rows) == 90
    order = [w[2][0]['split_seed'] for w in s.pending_batches(['rob_splits', 'rob_lr'])]
    assert order[:3] == [20261204, 20261204, 20261301]  # first point set of every stage first
    zoom = s.plan('adv_zoom')
    assert {r['max_updates'] for r in zoom if r['value'] == 35} == {250000}
    cfg_names = set(s.sweep_config()['kernels']['gpu-a'] + s.sweep_config()['kernels']['gpu-b']
                    + s.sweep_config()['kernels']['gpu-c'] + s.sweep_config()['kernels']['cpu-a']
                    + s.sweep_config()['kernels']['cpu-b'])
    assert cfg_names == set(s.stages())


def test_sweep2_batch_config(sweep2):
    s = sweep2

    def first(name, value):
        g = next(g for g in s.batches(s.plan(name)).values() if g[0]['value'] == value)
        return s.batch_config(name, g)

    d = first('rob_decay', 1000)
    assert (d['lr_schedule'], d['lr_decay_rate'], d['lr_decay_every'], d['beta']) == ('exponential', 0.9, 1000, 20)
    p = first('rob_points', 250)
    assert p['n_collocation'] == 250 and s.plan('rob_points')[0]['n_collocation'] == 250
    lb = first('lb_switch', 300)
    assert lb['adam_steps'] == 300 and lb['beta'] == 20 and lb['lbfgs']['line_search_fn'] == 'strong_wolfe'
    assert first('lb_fp64', 40)['dtype'] == 'float64'
    assert first('rob_lr', 0.003)['learning_rate'] == 0.003
    assert first('rob_width', 200)['width'] == 200 and first('rob_width', 200)['depth'] == 4
    z = first('rea_zoom', 4.5)
    assert z['rho'] == 4.5 and z['beta'] is None and 'dtype' not in z


def test_first_sweep_config_unchanged(monkeypatch, tmp_path):
    """The first sweep's batches must keep their configs (and so their signatures) after the changes."""
    from pinn import sweep
    from pinn.ensemble import signature
    monkeypatch.setattr(sweep, 'SWEEP_CONFIG', ROOT / 'configs' / 'pinn_sweep.json')
    monkeypatch.setenv('PINN_DATA', str(tmp_path))
    monkeypatch.delenv('PINN_CPU_THREADS', raising=False)
    assert sweep.root().name == 'sweep'
    g = next(iter(sweep.batches(sweep.plan('adv_adam')).values()))
    cfg = sweep.batch_config('adv_adam', g)
    assert not {'dtype', 'resample_every', 'lr_schedule', 'fixed'} & set(cfg)
    g = next(iter(sweep.batches(sweep.plan('adv_lbfgs_hi')).values()))
    assert sweep.batch_config('adv_lbfgs_hi', g)['cpu_threads'] == 1
    assert len(signature(cfg)) == 64
