"""Pure outcome rules shared by training, aggregation, analysis and tests."""
import math
from dataclasses import dataclass


def _finite(value):
    return value is not None and math.isfinite(value)


@dataclass
class PinnDetector:
    """Success and fit events for one PINN run, observed at evaluation checks.

    success: relative L2 error <= success_threshold on `consecutive` checks in a row.
    fit:     total training loss <= fit_threshold on `consecutive` checks in a row.
    Step zero never counts and a failed (or non-finite) check resets the streak.
    The recorded time is the step of the final confirming check, never backdated.
    """
    success_threshold: float = 1e-2
    fit_threshold: float = 1e-3
    consecutive: int = 3
    success_streak: int = 0
    fit_streak: int = 0
    success_time: int | None = None
    fit_time: int | None = None
    relapsed: bool = False

    def observe(self, step, train_loss, rel_l2):
        if step <= 0:
            return
        ok = _finite(rel_l2) and rel_l2 <= self.success_threshold
        fit = _finite(train_loss) and train_loss <= self.fit_threshold
        self.success_streak = self.success_streak + 1 if ok else 0
        self.fit_streak = self.fit_streak + 1 if fit else 0
        if self.success_time is None and self.success_streak >= self.consecutive:
            self.success_time = step
        if self.fit_time is None and self.fit_streak >= self.consecutive:
            self.fit_time = step
        if self.success_time is not None and not ok:
            self.relapsed = True


def number(value):
    """Parse a saved trace value; blanks (non-finite at save time) become NaN."""
    return float('nan') if value in ('', None) else float(value)


def endpoints(trace, success_threshold, fit_threshold, consecutive):
    """Recompute (success_time, fit_time, relapsed) from one run's saved trace rows."""
    d = PinnDetector(success_threshold, fit_threshold, consecutive)
    for row in sorted(trace, key=lambda r: int(r['step'])):
        d.observe(int(row['step']), number(row['train_loss']), number(row['rel_l2']))
    return d.success_time, d.fit_time, d.relapsed


def allocate_budget(budget, k):
    if k <= 0 or budget <= 0 or budget % k:
        raise ValueError('Budget must be positive and divisible by k.')
    return [budget // k] * k


def success_probability(f, k):
    """Probability that at least one of k independent runs succeeds when each does with probability f."""
    if not 0 <= f <= 1 or k <= 0:
        raise ValueError('Invalid probability or number of runs.')
    return 1 - (1 - f) ** k
