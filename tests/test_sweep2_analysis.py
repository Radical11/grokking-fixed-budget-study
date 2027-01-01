"""Tests for the second-sweep analysis helpers (late-hazard ratio, log-rank test, interval with inf)."""
import math

import numpy as np
import pytest

from pinn.sweep2_analysis import ci, interval_hazard, late_hazard_ratio, logrank


def test_interval_hazard_counts_half_of_censored_runs():
    t = np.array([150.0, 250.0, math.inf, math.inf, math.inf])
    c = np.array([300.0, 300.0, 180.0, 300.0, 300.0])
    events, exposed = interval_hazard(t, c, 100, 200)
    assert events == 1 and exposed == pytest.approx(5 - 0.5)


def test_late_hazard_ratio_near_one_for_constant_hazard():
    rng = np.random.default_rng(0)
    t = np.ceil(rng.exponential(30000, 20000) / 100) * 100
    t[t > 60000] = math.inf
    c = np.full(len(t), 60000.0)
    assert late_hazard_ratio(t, c, 60000) == pytest.approx(1, abs=0.08)


def test_late_hazard_ratio_detects_a_falling_hazard():
    # half of the runs succeed early, the rest never: no events in the last third
    t = np.array([5000.0] * 10 + [25000.0] * 10 + [math.inf] * 20)
    c = np.full(len(t), 60000.0)
    assert late_hazard_ratio(t, c, 60000) == 0
    assert math.isinf(late_hazard_ratio(np.array([50000.0, math.inf]), np.array([60000.0] * 2), 60000))


def test_logrank_same_and_different_groups():
    rng = np.random.default_rng(1)
    t = np.ceil(rng.exponential(20000, 300) / 100) * 100
    c = np.full(300, 60000.0)
    t[t > 60000] = math.inf
    g = np.repeat([1, 2, 3], 100)
    assert logrank(t, c, g)[2] > 0.01
    t2 = t.copy()
    t2[g == 3] = math.inf
    chi2, df, p = logrank(t2, c, g)
    assert df == 2 and p < 1e-6


def test_logrank_two_groups_matches_lifelines_style_example():
    # Two groups with clear separation and no ties across groups: chi2 > 0 and symmetric in labels
    t = np.array([1, 2, 3, 4, 5, 6, 7, 8.0]) * 100
    c = np.full(8, 1000.0)
    g = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    a = logrank(t, c, g)
    b = logrank(t, c, 1 - g)
    assert a[0] == pytest.approx(b[0]) and a[0] > 3


def test_fast_km_matches_loop_km():
    from pinn.followup import km as km_loop
    from pinn.sweep2_analysis import km as km_fast
    rng = np.random.default_rng(2)
    for _ in range(20):
        n = rng.integers(5, 200)
        cap = float(rng.choice([20000, 60000, 100000]))
        t = np.ceil(rng.exponential(cap / 2, n) / 100) * 100
        c = np.full(n, cap)
        early = rng.random(n) < 0.2  # some runs censored early (paused, or a stall)
        c[early] = np.ceil(rng.uniform(100, cap, early.sum()) / 100) * 100
        t[(t > c)] = math.inf
        c[np.isfinite(t)] = np.maximum(c[np.isfinite(t)], t[np.isfinite(t)])
        t[rng.random(n) < 0.05] = 1234.0  # an off-grid success time is never counted
        g1, f1 = km_loop(t, c)
        g2, f2 = km_fast(t, c)
        assert np.array_equal(g1, g2) and np.allclose(f1, f2)


def test_ci_tolerates_inf_and_drops_nan():
    lo, hi = ci(np.array([0.5] * 50 + [math.inf] * 50 + [math.nan] * 10))
    assert lo == 0.5 and math.isinf(hi)


def test_helmholtz_rejects_non_integer_wavenumbers():
    from pinn.pde import Helmholtz
    with pytest.raises(ValueError):
        Helmholtz(2.5)
    assert Helmholtz(3.0).a2 == 3


def test_mislabelled_helmholtz_runs_map_to_a2_2():
    from pinn.sweep2_analysis import effective, stage_values
    assert effective('sweep2', 'hel_zoom', 2.5) == 2.0
    assert stage_values('sweep2', 'hel_zoom') == [2.0, 3.0]
    assert effective('sweep', 'hel_adam', 2) == 2.0
