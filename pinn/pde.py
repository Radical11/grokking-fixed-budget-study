"""PDE problems: domains, PINN losses and reference solutions.

PINN inputs are tensors of shape (E, N, 2) holding (x, t) for each of E ensemble
members. Each member gets its own copy of the points, so autograd derivatives of a
summed output never mix members: u[e, i] depends only on X[e, i] and member e's weights.
"""
import math
from functools import lru_cache

import numpy as np
import torch


def _grad(outputs, inputs):
    return torch.autograd.grad(outputs.sum(), inputs, create_graph=True)[0]


class Advection:
    """u_t + beta u_x = 0 on [0, 2pi] x [0, 1]; u(x, 0) = sin x; periodic in x.

    Exact solution u = sin(x - beta t). PINN training is known to fail more often as
    beta grows (Krishnapriyan et al., 2021), which gives a seed-dependent success rate.
    """
    name = 'advection'

    def __init__(self, beta):
        self.beta = float(beta)
        self.lower = (0.0, 0.0)
        self.upper = (2 * math.pi, 1.0)

    def initial(self, x):
        return np.sin(x)

    def residual(self, model, X):
        g = _grad(model(X), X)
        return g[..., 1] + self.beta * g[..., 0]

    def boundary_loss(self, model, tb):
        left = torch.stack((torch.full_like(tb, self.lower[0]), tb), -1)
        right = torch.stack((torch.full_like(tb, self.upper[0]), tb), -1)
        return ((model(left) - model(right)) ** 2).mean(-1)

    def reference(self, nx=129, nt=51):
        x = np.linspace(self.lower[0], self.upper[0], nx)
        t = np.linspace(self.lower[1], self.upper[1], nt)
        T, Xg = np.meshgrid(t, x, indexing='ij')
        return x, t, np.sin(Xg - self.beta * T)


class Burgers:
    """u_t + u u_x - nu u_xx = 0 on [-1, 1] x [0, 1]; u(x, 0) = -sin(pi x); u(+-1, t) = 0."""
    name = 'burgers'

    def __init__(self, nu=0.01 / math.pi):
        self.nu = float(nu)
        self.lower = (-1.0, 0.0)
        self.upper = (1.0, 1.0)

    def initial(self, x):
        return -np.sin(np.pi * x)

    def residual(self, model, X):
        u = model(X)
        g = _grad(u, X)
        ux, ut = g[..., 0], g[..., 1]
        uxx = _grad(ux, X)[..., 0]
        return ut + u * ux - self.nu * uxx

    def boundary_loss(self, model, tb):
        left = torch.stack((torch.full_like(tb, self.lower[0]), tb), -1)
        right = torch.stack((torch.full_like(tb, self.upper[0]), tb), -1)
        return (model(left) ** 2).mean(-1) + (model(right) ** 2).mean(-1)

    def reference(self, nx=129, nt=51):
        return burgers_reference(self.nu, nx, nt)


def make_problem(config):
    if config['pde'] == 'advection':
        return Advection(config['beta'])
    if config['pde'] == 'burgers':
        return Burgers(config['nu'])
    raise ValueError(f"Unknown PDE {config['pde']!r}")


def burgers_fd(nu, nx=2049, t_end=1.0, dt=1e-4, save_every=100, xp=np):
    """Finite-difference reference for viscous Burgers' equation.

    Conservative central differences in space, classical RK4 in time, zero Dirichlet
    boundaries. `xp` may be numpy or cupy (same code runs on a GPU with CuPy).
    Returns x (nx,), t (frames,), U (frames, nx) as NumPy arrays.
    """
    x = xp.linspace(-1.0, 1.0, nx)
    dx = float(2.0 / (nx - 1))
    if dt * 4 * nu / dx ** 2 > 2.5:
        raise ValueError('Time step too large for explicit RK4 diffusion stability.')
    u = -xp.sin(xp.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    def rhs(v):
        r = xp.zeros_like(v)
        r[1:-1] = (-(v[2:] ** 2 - v[:-2] ** 2) / (4 * dx)
                   + nu * (v[2:] - 2 * v[1:-1] + v[:-2]) / dx ** 2)
        return r

    steps = int(round(t_end / dt))
    if steps % save_every:
        raise ValueError('save_every must divide the number of steps.')
    frames = [u.copy()]
    for n in range(1, steps + 1):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if n % save_every == 0:
            frames.append(u.copy())
    U = xp.stack(frames)
    if xp is not np:
        U, x = xp.asnumpy(U), xp.asnumpy(x)
    return np.asarray(x), np.linspace(0.0, t_end, len(frames)), np.asarray(U)


def burgers_cole_hopf(x, t, nu, n=40001):
    """Exact Burgers' solution via the Cole-Hopf transform, by direct quadrature.

    u(x,t) = int u0(x-e) phi0(x-e) G(e) de / int phi0(x-e) G(e) de, with
    phi0(y) = exp(-cos(pi y) / (2 pi nu)) and G(e) = exp(-e^2 / (4 nu t)).
    Log-weights are shifted by their maximum to avoid overflow.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if t == 0:
        return -np.sin(np.pi * x)
    s = math.sqrt(nu * t)
    eta = np.linspace(-30 * s, 30 * s, n)
    out = np.empty_like(x)
    for i, xi in enumerate(x):
        y = xi - eta
        logw = -np.cos(np.pi * y) / (2 * np.pi * nu) - eta ** 2 / (4 * nu * t)
        w = np.exp(logw - logw.max())
        out[i] = -np.trapezoid(np.sin(np.pi * y) * w, eta) / np.trapezoid(w, eta)
    return out


@lru_cache(maxsize=4)
def burgers_reference(nu, nx=129, nt=51):
    """Reference grid for PINN evaluation, subsampled from a 2049-point FD solution."""
    fine_x, fine_t, U = burgers_fd(nu)
    xi = np.linspace(0, len(fine_x) - 1, nx).round().astype(int)
    ti = np.linspace(0, len(fine_t) - 1, nt).round().astype(int)
    if not (np.allclose(fine_x[xi], np.linspace(-1, 1, nx)) and np.allclose(fine_t[ti], np.linspace(0, 1, nt))):
        raise ValueError('Evaluation grid must be a subgrid of the FD grid.')
    return fine_x[xi], fine_t[ti], U[np.ix_(ti, xi)]
