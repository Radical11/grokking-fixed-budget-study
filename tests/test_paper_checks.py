import math

import numpy as np

from pinn.paper_checks import per_set_curves
from pinn.sweep_analysis import policy_curves


def test_one_set_matches_pooled():
    rng = np.random.default_rng(0)
    t = rng.choice([800, 1600, 4000, math.inf], 30).astype(float)
    c = np.full(30, 8000.0)
    split = np.zeros(30, dtype=int)
    b1, F1 = policy_curves(t, c)
    b2, F2 = per_set_curves(t, c, split)
    assert np.array_equal(b1, b2)
    for k in (1, 2, 4):
        assert np.allclose(F1[k], F2[k])


def test_sets_that_differ_lower_restart_success():
    # set 0 always succeeds at 800, set 1 never does: pooled F(800) = 0.5, so pooled F_2(1600) = 0.75,
    # but within a set restarting changes nothing: per set F_2(1600) = 0.5
    t = np.array([800.0] * 10 + [math.inf] * 10)
    c = np.full(20, 8000.0)
    split = np.array([0] * 10 + [1] * 10)
    b, F = per_set_curves(t, c, split)
    i = int(np.searchsorted(b, 1600))
    assert F[1][i] == 0.5 and F[2][i] == 0.5
    bp, Fp = policy_curves(t, c)
    assert Fp[2][int(np.searchsorted(bp, 1600))] == 0.75


def test_set_where_every_run_succeeded_does_not_truncate_budgets():
    # set 0: all succeed at 800 and then stall at 1,000; set 1: half succeed at 800, the rest run to 8,000
    t = np.array([800.0] * 4 + [800.0] * 2 + [math.inf] * 2)
    c = np.array([1000.0] * 4 + [1000.0] * 2 + [8000.0] * 2)
    split = np.array([0] * 4 + [1] * 4)
    b, F = per_set_curves(t, c, split)
    assert b[-1] == 8000
    assert np.isclose(F[1][-1], 0.75)


def test_km_counts_off_grid_successes_at_next_grid_point():
    from pinn.followup import km
    # L-BFGS checks can land a few evaluations past the grid; all three runs succeed, one at 1,401
    t = np.array([1000.0, 1401.0, 1500.0])
    c = np.array([3000.0, 2000.0, 3000.0])
    grid, F = km(t, c)
    assert np.isclose(F[grid == 1400][0], 1 / 3)
    assert np.isclose(F[grid == 1500][0], 1.0)


def test_km_matches_empirical_cdf_without_censoring():
    from pinn.followup import km
    rng = np.random.default_rng(3)
    t = rng.integers(1, 80, 50) * 100.0 + rng.choice([0.0, 1.0, 37.0], 50)
    c = np.full(50, 9000.0)
    grid, F = km(t, c)
    assert np.allclose(F, [np.mean(t <= g) for g in grid])
