import math

import numpy as np

from pinn.observable import F_at, censor, choose, common_budget, has_losses, observable_loss


def test_observable_loss_adds_heldout_initial_and_boundary():
    tr = dict(heldout=np.array([1.0, 0.1]), initial=np.array([0.5, 0.01]), boundary=np.array([0.2, 0.001]))
    assert np.allclose(observable_loss(tr), [1.7, 0.111])
    assert has_losses(tr)
    assert not has_losses(dict(steps=np.array([0]), err=np.array([1.0])))


def test_censor_cuts_every_run_at_the_budget():
    t = np.array([300.0, 900.0, math.inf])
    cap = np.array([1000.0, 1000.0, 1000.0])
    tb, cb = censor(t, cap, 800)
    assert tb[0] == 300 and math.isinf(tb[1]) and math.isinf(tb[2])
    assert np.all(cb == 800)
    assert common_budget(np.array([1000.0, 1250.0])) == 800


def test_choose_prefers_restarts_only_when_they_win():
    # trapped runs: half succeed at 200, the rest never; at B = 800 two runs beat one
    t = np.array([200.0] * 10 + [math.inf] * 10)
    c = np.full(20, 800.0)
    F = F_at(t, c, 800)
    assert F[1] > F[0]
    assert choose(t, c, 800) != 0
    # slow runs: all succeed at 700; only one run of 800 gets there
    t2 = np.full(20, 700.0)
    assert choose(t2, c, 800) == 0
    assert choose(np.full(20, math.inf), c, 800) == 0


def test_relative_mode_divides_by_the_loss_at_initialisation():
    import pinn.observable as ob
    tr = dict(steps=np.array([0, 100, 200]), heldout=np.array([1.0, 0.01, 0.001]),
              initial=np.array([1.0, 0.0, 0.0]), boundary=np.array([0.0, 0.0, 0.0]))
    old = ob.MODE
    try:
        ob.MODE = 'relative'
        assert np.allclose(ob.observable_value(tr), [1.0, 0.005, 0.0005])
        ob.MODE = 'absolute'
        assert np.allclose(ob.observable_value(tr), [2.0, 0.01, 0.001])
    finally:
        ob.MODE = old
