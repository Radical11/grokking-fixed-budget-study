import math

import numpy as np
import pytest

from pinn import addendum
from pinn.ensemble import learning_rate, train_batch
from pinn.policy_sim import success_step
from tests.test_pinn import config


def test_constant_schedule_is_default():
    c = dict(learning_rate=1e-3)
    assert learning_rate(c, 1) == learning_rate(c, 5000) == 1e-3


def test_cosine_schedule_starts_at_lr_and_ends_near_zero():
    c = dict(learning_rate=1e-3, lr_schedule='cosine', lr_horizon=1000)
    assert learning_rate(c, 1) == pytest.approx(1e-3)
    assert learning_rate(c, 501) == pytest.approx(5e-4)
    assert 0 < learning_rate(c, 1000) < 1e-8
    lrs = [learning_rate(c, s) for s in range(1, 1001)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_scheduled_run_cannot_be_extended(tmp_path):
    cfg = config(lr_schedule='cosine', lr_horizon=40)
    with pytest.raises(ValueError):
        train_batch(cfg, tmp_path / 'x')


def test_cosine_changes_training_but_constant_matches_default(tmp_path):
    base = train_batch(config(), tmp_path / 'a')
    same = train_batch(config(lr_schedule='constant'), tmp_path / 'b')
    cos = train_batch(config(lr_schedule='cosine', lr_horizon=60), tmp_path / 'c')
    f = lambda s: [r['final_rel_l2'] for r in s['runs']]
    assert f(base) == f(same)
    assert f(base) != f(cos)


def test_addendum_plan_counts_and_seeds():
    assert addendum.all_seeds_disjoint()
    decay, b40, bur = (addendum.plan(n) for n in addendum.STAGES)
    assert len(decay) == len(b40) == 3 * 30 * (1 + 2 + 4)
    assert len(bur) == 90
    assert sum(int(r['max_updates']) for r in decay) == 3 * 3 * 30 * 20000
    assert {int(r['max_updates']) for r in b40} == {40000, 20000, 10000}
    for rows in (decay, b40):
        for r in rows:
            assert int(r['max_updates']) * int(r['k']) == int(r['total_budget'])
    cfg = addendum.batch_config('decay', addendum.batches(decay)['decay_s20261204_u5000_c0'])
    assert cfg['lr_schedule'] == 'cosine' and cfg['lr_horizon'] == cfg['max_updates'] == 5000
    cfg = addendum.batch_config('burgers', addendum.batches(bur)['burgers_s20261204_u40000_c0'])
    assert cfg['pde'] == 'burgers' and cfg['n_collocation'] == 10000 and 'lr_schedule' not in cfg
    assert math.isclose(cfg['nu'], 0.01 / math.pi)


def test_batch_claims_are_exclusive(tmp_path, monkeypatch):
    monkeypatch.setenv('PINN_DATA', str(tmp_path))
    assert addendum.claim('b1') and not addendum.claim('b1') and addendum.claim('b2')


def test_success_step_matches_protocol_rule():
    steps = np.arange(0, 1000, 100)
    err = np.array([1, .5, .009, .009, .02, .009, .009, .009, .5, .5])
    assert success_step(steps, err) == 700
    assert success_step(steps, err, consecutive=2) == 300
    assert success_step(steps, np.full(10, .5)) is None
