import copy

import torch

from pinn import lbfgs
from pinn.ensemble import pinn_losses
from pinn.model import EnsembleMLP
from pinn.pde import Advection
from pinn.sampling import sample_points, to_tensors
from tests.test_pinn import config

LB = dict(lr=1.0, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=0.0, tolerance_change=0.0)


def cfg(**kw):
    c = config(adam_steps=20, max_updates=120, lbfgs=LB, members=[dict(run_id=f'r{i}', init_seed=100 + i)
                                                                    for i in range(2)])
    c.update(kw)
    return c


def problem_and_points():
    p = Advection(10.0)
    pts = to_tensors(sample_points(p, 20261204, 200, 64, 64, 200), 'cpu')
    return p, pts


def test_cached_closure_matches_one_long_lbfgs_call():
    """Calling step() once per iteration (with the cache) = one long step() call, in result and in cost."""
    torch.manual_seed(0)
    p, pts = problem_and_points()
    a = EnsembleMLP([7], 20, 2, p.lower, p.upper)
    b = copy.deepcopy(a)
    evals = [0]

    def plain():
        a.zero_grad()
        r, i, bd = pinn_losses(p, a, pts)
        loss = (r + i + bd).sum()
        loss.backward()
        evals[0] += 1
        return loss

    long = torch.optim.LBFGS(a.parameters(), max_iter=15, max_eval=10 ** 9, **LB)
    long.step(plain)
    short = lbfgs.make_lbfgs(b, LB)
    closure, counter = lbfgs.counting_closure(p, b, pts)
    for _ in range(15):
        short.step(closure)
    for x, y in zip(a.parameters(), b.parameters()):
        assert torch.equal(x, y)
    assert counter['evals'] == evals[0]


def test_lbfgs_batch_uses_the_budget_and_improves(tmp_path):
    s = lbfgs.train_lbfgs_batch(cfg(), tmp_path / 'b')
    assert s['status'] == 'completed' and s['members'] == 2
    rows = list(csv_rows(tmp_path / 'b' / 'trace.csv'))
    for r in s['runs']:
        assert 120 <= r['completed_updates'] <= 120 + 25
        assert r['lbfgs_iterations'] > 0 and not r['stalled'] and r['nonfinite_step'] is None
        steps = [int(x['step']) for x in rows if x['run_id'] == r['run_id']]
        assert steps[:3] == [0, 10, 20] and steps == sorted(set(steps)) and steps[-1] == r['completed_updates']
        adam_end = float(next(x['train_loss'] for x in rows if x['run_id'] == r['run_id'] and x['step'] == '20'))
        assert r['final_train_loss'] < adam_end
    again = lbfgs.train_lbfgs_batch(cfg(), tmp_path / 'b')  # completed batch is returned, not retrained
    assert again['runs'] == s['runs']


def test_prefix_property_and_resume(tmp_path):
    short = lbfgs.train_lbfgs_batch(cfg(max_updates=70), tmp_path / 's')
    long = lbfgs.train_lbfgs_batch(cfg(max_updates=150), tmp_path / 'l')
    rs, rl = list(csv_rows(tmp_path / 's' / 'trace.csv')), list(csv_rows(tmp_path / 'l' / 'trace.csv'))
    for run in ('r0', 'r1'):
        a = [x for x in rs if x['run_id'] == run]
        b = [x for x in rl if x['run_id'] == run][:len(a)]
        assert a == b
    # Resume: lose one member's result and the summary; retraining gives identical results.
    (tmp_path / 'l' / 'summary.json').unlink()
    (tmp_path / 'l' / 'lbfgs' / 'r1.json').unlink()
    again = lbfgs.train_lbfgs_batch(cfg(max_updates=150), tmp_path / 'l')
    strip = lambda runs: [{k: v for k, v in r.items() if k != 'seconds'} for r in runs]
    assert strip(again['runs']) == strip(long['runs'])


def test_plan_counts_and_seeds():
    assert lbfgs.all_seeds_disjoint()
    pilot, grid, g72 = lbfgs.plan('pilot'), lbfgs.plan('lbfgs'), lbfgs.plan('lbfgs7200')
    assert len(pilot) == 30 and len(grid) == len(g72) == 3 * 30 * (1 + 2 + 4)
    assert {int(r['max_updates']) for r in grid} == {8000, 4000, 2000}
    assert {int(r['max_updates']) for r in g72} == {7200, 3600, 1800}
    for r in grid + g72:
        assert int(r['max_updates']) * int(r['k']) == int(r['total_budget'])
    sizes = {b: len(g) for b, g in lbfgs.batches(grid).items()}
    assert max(len(g) * int(g[0]['max_updates']) for g in lbfgs.batches(grid).values()) <= 60000
    assert sum(sizes.values()) == len(grid)


def test_success_within_uses_the_check_at_the_cap():
    steps = [0, 100, 1000, 1103, 1201, 1300]
    assert lbfgs.success_within(steps, 1201, 1200)
    assert not lbfgs.success_within(steps, 1300, 1200)
    assert not lbfgs.success_within(steps, None, 1200)


def csv_rows(path):
    import csv
    with open(path, newline='', encoding='utf-8') as f:
        yield from csv.DictReader(f)
