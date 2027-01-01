"""Training/evaluation points, fixed by the split seed (independent of init seeds).

Each point set uses its own generator stream, so changing the number of collocation
points leaves the initial/boundary/test points unchanged, and a smaller collocation
set is a prefix of a larger one.
"""
import numpy as np
import torch

STREAMS = {'collocation': 0, 'initial': 1, 'boundary': 2, 'test': 3}


def _rng(split_seed, name):
    return np.random.default_rng([int(split_seed), STREAMS[name]])


def sample_points(problem, split_seed, n_collocation, n_initial, n_boundary, n_test):
    lo, hi = np.array(problem.lower), np.array(problem.upper)
    collocation = lo + (hi - lo) * _rng(split_seed, 'collocation').random((n_collocation, 2))
    initial_x = lo[0] + (hi[0] - lo[0]) * _rng(split_seed, 'initial').random(n_initial)
    boundary_t = lo[1] + (hi[1] - lo[1]) * _rng(split_seed, 'boundary').random(n_boundary)
    test = lo + (hi - lo) * _rng(split_seed, 'test').random((n_test, 2))
    return dict(collocation=collocation, initial_x=initial_x, initial_u=problem.initial(initial_x),
                boundary_t=boundary_t, test=test)


def resampled_collocation(problem, split_seed, n_collocation, epoch):
    """Collocation points of resampling epoch `epoch`: epoch 0 is the split's fixed set, so the first
    epoch of a resampled run sees exactly the points of a fixed run; later epochs use their own
    stream of the split seed (deterministic, independent of init seeds)."""
    lo, hi = np.array(problem.lower), np.array(problem.upper)
    seed = [int(split_seed), STREAMS['collocation']] + ([int(epoch)] if epoch else [])
    return lo + (hi - lo) * np.random.default_rng(seed).random((n_collocation, 2))


def reference_points(problem, nx=129, nt=51):
    """Flattened (x, t) evaluation grid and reference values."""
    x, t, U = problem.reference(nx, nt)
    T, Xg = np.meshgrid(t, x, indexing='ij')
    return np.stack((Xg.ravel(), T.ravel()), -1), U.ravel()


def to_tensors(arrays, device, dtype=torch.float32):
    return {k: torch.as_tensor(np.asarray(v), dtype=dtype, device=device) for k, v in arrays.items()}
