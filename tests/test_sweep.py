"""Tests for the difficulty-sweep problems (reaction, wave, Helmholtz) and the sweep driver."""
import json
import math

import numpy as np
import pytest
import torch

from pinn.pde import Helmholtz, Reaction, Wave, make_problem
from pinn.sampling import reference_points


def exact_model(problem):
    """A 'model' that returns the exact solution, in float64, for (E, N, 2) inputs."""
    if isinstance(problem, Reaction):
        def f(X):
            x, t = X[..., 0], X[..., 1]
            h = torch.exp(-(x - math.pi) ** 2 / (2 * (math.pi / 4) ** 2))
            e = torch.exp(problem.rho * t)
            return h * e / (h * e + 1 - h)
    elif isinstance(problem, Wave):
        def f(X):
            x, t = X[..., 0], X[..., 1]
            c = problem.c
            return torch.sin(math.pi * x) * torch.cos(c * math.pi * t) + 0.5 * torch.sin(4 * math.pi * x) * torch.cos(
                4 * c * math.pi * t)
    else:
        def f(X):
            return torch.sin(problem.a1 * math.pi * X[..., 0]) * torch.sin(problem.a2 * math.pi * X[..., 1])
    return f


PROBLEMS = [Reaction(1.0), Reaction(5.0), Wave(1.0), Wave(2.0), Helmholtz(1), Helmholtz(4)]


@pytest.mark.parametrize('problem', PROBLEMS, ids=lambda p: f'{p.name}')
def test_exact_solution_has_zero_losses(problem):
    torch.manual_seed(0)
    model = exact_model(problem)
    lo, hi = torch.tensor(problem.lower, dtype=torch.float64), torch.tensor(problem.upper, dtype=torch.float64)
    X = (lo + (hi - lo) * torch.rand(2, 300, 2, dtype=torch.float64)).requires_grad_(True)
    r = problem.residual(model, X)
    assert r.shape == (2, 300)
    assert r.abs().max().item() < 1e-8
    tb = lo[1] + (hi[1] - lo[1]) * torch.rand(2, 64, dtype=torch.float64)
    b = problem.boundary_loss(model, tb)
    assert b.shape == (2,)
    assert b.max().item() < 1e-20
    x = np.linspace(problem.lower[0], problem.upper[0], 50)
    X0 = torch.tensor(np.stack((x, np.full_like(x, problem.lower[1])), -1))[None]
    assert np.allclose(problem.initial(x), model(X0)[0].numpy(), atol=1e-12)


@pytest.mark.parametrize('problem', PROBLEMS, ids=lambda p: f'{p.name}')
def test_reference_matches_exact(problem):
    X, U = reference_points(problem)
    exact = model_values = exact_model(problem)(torch.tensor(X)[None])[0].numpy()
    assert X.shape == (129 * 51, 2) and U.shape == (129 * 51,)
    assert np.allclose(U, exact, atol=1e-12)
    assert np.linalg.norm(model_values) > 1


def test_wave_initial_velocity_is_penalised():
    """A model with the right shape at t=0 but u_t != 0 must have a positive boundary loss."""
    problem = Wave(1.0)

    def moving(X):
        return exact_model(problem)(X) + X[..., 1] * torch.sin(math.pi * X[..., 0])

    tb = torch.rand(1, 64, dtype=torch.float64)
    assert problem.boundary_loss(moving, tb).item() > 0.1


def test_make_problem_dispatch():
    assert isinstance(make_problem(dict(pde='reaction', rho=3)), Reaction)
    assert isinstance(make_problem(dict(pde='wave', c=1.5)), Wave)
    h = make_problem(dict(pde='helmholtz', a2=3))
    assert isinstance(h, Helmholtz) and (h.a1, h.a2, h.k) == (1, 3, 1.0)


def test_chunked_training_matches_continuous(tmp_path):
    """The sweep trains Adam batches in chunks; the trace must equal one continuous run (prefix property)."""
    from pinn.ensemble import train_batch
    from pinn.sweep import base_config, train_adam_chunked
    from pinn.study import BATCH_KEYS, read_csv
    c = base_config()
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device='cpu', cpu_threads=1, version='t', batch_id='b', stage='t', pde='reaction', rho=3, beta=None,
               split_seed=c['split_seeds'][0], weight_decay=0.0, n_collocation=200, max_updates=600,
               eval_every=100, checkpoint_every=10 ** 6, members=[dict(run_id=f'r{j}', init_seed=7000 + j) for j in range(2)])
    whole = train_batch(dict(cfg), tmp_path / 'whole')
    parts = train_adam_chunked(dict(cfg), tmp_path / 'parts', 200)
    assert parts['status'] == whole['status'] == 'completed'
    assert read_csv(tmp_path / 'whole' / 'trace.csv') == read_csv(tmp_path / 'parts' / 'trace.csv')


def test_sweep_plan_is_disjoint_and_ordered():
    from pinn.sweep import all_seeds_disjoint, pending_batches, plan, stages
    assert all_seeds_disjoint()
    rows = plan('adv_adam')
    assert len(rows) == 12 * 3 * 30 and {r['max_updates'] for r in rows if r['value'] >= 30} == {100000}
    lb = plan('adv_lbfgs_hi')
    assert max(sum(1 for r in lb if r['batch_id'] == b) for b in {r['batch_id'] for r in lb}) == 5
    assert set(stages()) >= {'adv_adam', 'rea_adam', 'wav_adam', 'hel_adam', 'rea_lbfgs'}


def _fake_sweep(tmp_path, monkeypatch, success_times, cap=4000):
    """A fake sweep data directory: one adv_adam batch whose runs reach 0.5% error at given steps."""
    import csv as _csv
    from pinn import sweep
    monkeypatch.setenv('PINN_DATA', str(tmp_path))
    rows = [r for r in sweep.plan('adv_adam') if r['value'] == 5 and r['split_seed'] == 20261204]
    d = sweep.batch_dir('adv_adam', rows[0]['batch_id'])
    d.mkdir(parents=True)
    from pinn.ensemble import TRACE_FIELDS
    with (d / 'trace.csv').open('w', newline='') as f:
        w = _csv.writer(f)
        w.writerow(TRACE_FIELDS)
        for r, ts in zip(rows, success_times):
            for step in range(0, cap + 1, 100):
                err = 0.005 if (ts is not None and step >= ts - 200) else 0.5
                w.writerow([r['run_id'], step, 1, 1, 0, 0, 1, err])
    runs = [dict(run_id=r['run_id'], completed_updates=cap, success_time=ts, success_event=ts is not None,
                 final_rel_l2=0.005 if ts else 0.5) for r, ts in zip(rows, success_times)]
    (d / 'summary.json').write_text(json.dumps(dict(status='completed', completed_updates=cap, runs=runs,
                                                    elapsed_seconds=1, device_name='cpu')))
    sweep.export()
    return rows


def test_analysis_on_rising_hazard(tmp_path, monkeypatch):
    """Runs that all need about 2,000 updates: shape far above 1, and k=2/k=4 never gain."""
    from pinn.sweep_analysis import analyze
    rng = np.random.default_rng(0)
    ts = [int(100 * round(rng.normal(2000, 150) / 100)) for _ in range(30)]
    _fake_sweep(tmp_path, monkeypatch, ts)
    out = tmp_path / 'out'
    analyze(out, reps=20)
    from pinn.study import read_csv
    row = [r for r in read_csv(out / 'sweep_summary.csv') if float(r['threshold']) == 0.01][0]
    assert int(row['events']) == 30 and float(row['weibull_shape']) > 3
    assert float(row['gain_k2']) <= 0 and float(row['loss_k4']) < -0.5
    assert (out / 'sweep_regime_map.png').exists()


def test_analysis_on_bad_seeds(tmp_path, monkeypatch):
    """Half the seeds succeed early and the rest never: restarts must show a gain."""
    from pinn.sweep_analysis import analyze
    _fake_sweep(tmp_path, monkeypatch, [500] * 15 + [None] * 15)
    out = tmp_path / 'out'
    analyze(out, reps=20)
    from pinn.study import read_csv
    row = [r for r in read_csv(out / 'sweep_summary.csv') if float(r['threshold']) == 0.01][0]
    assert float(row['gain_k2']) > 0.2 and float(row['gain_k4']) > 0.3
