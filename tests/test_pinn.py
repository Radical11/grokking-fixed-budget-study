import csv
import json
import math

import numpy as np
import pytest
import torch

from pinn import study
from pinn.ensemble import pinn_losses, train_batch
from pinn.model import EnsembleMLP
from pinn.pde import Advection, Burgers, burgers_cole_hopf, burgers_fd
from pinn.protocol import PinnDetector, allocate_budget, endpoints, success_probability
from pinn.sampling import reference_points, sample_points, to_tensors


def config(**kw):
    c = dict(batch_id='t', stage='test', version='test', pde='advection', beta=10.0, nu=0.01 / math.pi,
             split_seed=20261204, n_collocation=200, n_initial=64, n_boundary=64, n_test_residual=200, width=20,
             depth=2, learning_rate=1e-3, betas=[0.9, 0.999], weight_decay=0.0, max_updates=60, eval_every=10,
             checkpoint_every=20, success_threshold=0.01, fit_threshold=1e-3, consecutive=3, device='cpu',
             cpu_threads=2, members=[dict(run_id=f'r{i}', init_seed=100 + i) for i in range(3)])
    c.update(kw)
    return c


class Exact(torch.nn.Module):
    """Stands in for a network: returns the exact advection solution."""
    members = 2

    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def forward(self, X):
        return torch.sin(X[..., 0] - self.beta * X[..., 1])


def test_exact_advection_has_zero_loss():
    p = Advection(30)
    pts = to_tensors(sample_points(p, 1, 500, 100, 100, 100), 'cpu', torch.float64)
    res, ic, bc = pinn_losses(p, Exact(30.0), pts)
    assert torch.all(res < 1e-20) and torch.all(ic < 1e-20) and torch.all(bc < 1e-20)


def test_points_fixed_by_split_and_nested():
    p = Advection(10)
    a = sample_points(p, 7, 100, 50, 50, 50)
    b = sample_points(p, 7, 1000, 50, 50, 50)
    assert np.array_equal(a['collocation'], b['collocation'][:100])
    assert np.array_equal(a['initial_x'], b['initial_x']) and np.array_equal(a['test'], b['test'])
    assert not np.array_equal(a['collocation'], sample_points(p, 8, 100, 50, 50, 50)['collocation'])
    lo, hi = np.array(p.lower), np.array(p.upper)
    assert np.all(b['collocation'] >= lo) and np.all(b['collocation'] <= hi)


def test_member_init_independent_of_ensemble():
    alone = EnsembleMLP([5], 20, 2)
    inside = EnsembleMLP([9, 5, 11], 20, 2)
    for w1, w3 in zip(alone.weights, inside.weights):
        assert torch.equal(w1[0], w3[1])
    X = torch.rand(1, 30, 2)
    assert torch.allclose(alone(X)[0], inside(X.expand(3, -1, -1))[1], atol=1e-6)


def test_ensemble_derivatives_do_not_mix_members():
    m = EnsembleMLP([1, 2], 20, 2)
    pts = torch.rand(40, 2)
    X = pts.expand(2, -1, -1).clone().requires_grad_(True)
    g = torch.autograd.grad(m(X).sum(), X)[0]
    for e in range(2):
        single = EnsembleMLP([e + 1], 20, 2)
        Xe = pts[None].clone().requires_grad_(True)
        ge = torch.autograd.grad(single(Xe).sum(), Xe)[0]
        assert torch.allclose(g[e], ge[0], atol=1e-6)


def test_vectorised_training_matches_one_at_a_time(tmp_path):
    together = train_batch(config(), tmp_path / 'together')
    for i in range(3):
        alone = train_batch(config(batch_id=f'a{i}', members=[dict(run_id=f'r{i}', init_seed=100 + i)]), tmp_path / f'a{i}')
        assert alone['runs'][0]['final_rel_l2'] == pytest.approx(together['runs'][i]['final_rel_l2'], rel=1e-4)
        assert alone['runs'][0]['final_train_loss'] == pytest.approx(together['runs'][i]['final_train_loss'], rel=1e-3)


def test_resume_matches_uninterrupted(tmp_path):
    direct = train_batch(config(), tmp_path / 'direct')
    paused = train_batch(config(), tmp_path / 'resume', stop_after=30)
    assert paused['status'] == 'paused'
    resumed = train_batch(config(), tmp_path / 'resume')
    assert resumed['status'] == 'completed'
    assert (tmp_path / 'direct/trace.csv').read_bytes() == (tmp_path / 'resume/trace.csv').read_bytes()
    assert [r['final_rel_l2'] for r in direct['runs']] == [r['final_rel_l2'] for r in resumed['runs']]


def test_collision_and_no_shrink(tmp_path):
    train_batch(config(), tmp_path / 'b')
    with pytest.raises(ValueError, match='collision'):
        train_batch(config(learning_rate=1e-2), tmp_path / 'b')
    with pytest.raises(ValueError, match='shrink'):
        train_batch(config(max_updates=30), tmp_path / 'b')


def test_trace_reproduces_detector(tmp_path):
    s = train_batch(config(max_updates=200, success_threshold=0.9, fit_threshold=0.5), tmp_path / 'b')
    with (tmp_path / 'b/trace.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    for run in s['runs']:
        trace = [r for r in rows if r['run_id'] == run['run_id']]
        assert endpoints(trace, 0.9, 0.5, 3) == (run['success_time'], run['fit_time'], run['relapsed'])


def test_detector_rules():
    d = PinnDetector(0.01, 1e-3, 3)
    d.observe(0, 0.0, 0.0)  # step zero never counts
    for step, loss, err in [(10, 1e-4, .005), (20, 1e-4, .005), (30, 1e-4, .02), (40, 1e-4, .005),
                            (50, 1e-4, .005), (60, 1e-4, float('nan')), (70, 1e-4, .005)]:
        d.observe(step, loss, err)
    assert d.fit_time == 30 and d.success_time is None
    d.observe(80, 1e-4, .005)
    d.observe(90, 1e-4, .005)
    assert d.success_time == 90 and not d.relapsed
    d.observe(100, 1e-4, .5)
    assert d.relapsed


def test_budget_rules():
    assert allocate_budget(20000, 4) == [5000] * 4
    with pytest.raises(ValueError):
        allocate_budget(10, 3)
    assert success_probability(0.5, 2) == 0.75


def test_burgers_reference_methods_agree():
    nu = 0.01 / math.pi
    x, t, U = burgers_fd(nu, nx=1025, dt=1e-4, save_every=500)  # frames at t = 0, .05, ..., 1
    for frame in (5, 10, 20):  # t = 0.25, 0.5, 1.0 (shock at x = 0 after t ~ 0.32)
        exact = burgers_cole_hopf(x[::8], t[frame], nu)
        err = np.linalg.norm(U[frame, ::8] - exact) / np.linalg.norm(exact)
        assert err < 1e-2, (t[frame], err)
    assert np.all(U[:, 0] == 0) and np.all(U[:, -1] == 0)


def test_burgers_residual_runs_and_reference_grid():
    p = Burgers()
    X, U = reference_points(p, nx=17, nt=11)
    assert X.shape == (17 * 11, 2) and np.allclose(U[:17], -np.sin(np.pi * X[:17, 0]), atol=1e-12)
    m = EnsembleMLP([1, 2], 20, 2, p.lower, p.upper)
    pts = to_tensors(sample_points(p, 1, 100, 20, 20, 20), 'cpu')
    res, ic, bc = pinn_losses(p, m, pts)
    assert res.shape == ic.shape == bc.shape == (2,)


def test_study_plan_counts_and_seeds():
    c = json.loads(study.CONFIG.read_text())
    c.update(beta=20, budgets=[10000, 20000])
    explore = study.plan(c, 'explore')
    cal = study.plan(c, 'calibration')
    val = study.plan(c, 'validation')
    grok = study.plan(c, 'grok')
    assert len(explore) == len(c['beta_candidates']) * c['explore_per_beta']
    assert len(cal) == 90 and len(grok) == 80
    assert len(val) == 3 * 2 * 30 * (1 + 2 + 4)
    attempts = {}
    for r in val:
        attempts.setdefault((r['split_seed'], r['total_budget'], r['k'], r['attempt']), []).append(r)
    assert len(attempts) == 540
    assert all(sum(r['max_updates'] for r in g) == key[1] for key, g in attempts.items())
    seeds = [r['init_seed'] for rows in (explore, cal, val, grok) for r in rows]
    assert len(seeds) == len(set(seeds))
    for rows in (explore, cal, val, grok):
        for g in study.batches(rows).values():
            assert len(g) <= c['max_members_per_batch']
            assert len({(r['split_seed'], r['beta'], r['weight_decay'], r['n_collocation'], r['max_updates']) for r in g}) == 1


def test_plan_requires_choice():
    c = json.loads(study.CONFIG.read_text())
    with pytest.raises(ValueError, match='not chosen'):
        study.plan(c, 'calibration')
    c.update(beta=20, budgets=[10100, 20000])
    with pytest.raises(ValueError, match='multiple'):
        study.plan(c, 'validation')
