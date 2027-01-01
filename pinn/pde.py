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

    def boundary_terms(self, model, tb):
        """Squared periodicity error at each boundary time."""
        left = torch.stack((torch.full_like(tb, self.lower[0]), tb), -1)
        right = torch.stack((torch.full_like(tb, self.upper[0]), tb), -1)
        return (model(left) - model(right)) ** 2

    def boundary_loss(self, model, tb):
        return self.boundary_terms(model, tb).mean(-1)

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


def _grid(lower, upper, nx, nt):
    x = np.linspace(lower[0], upper[0], nx)
    t = np.linspace(lower[1], upper[1], nt)
    T, Xg = np.meshgrid(t, x, indexing='ij')
    return x, t, Xg, T


class Reaction:
    """u_t - rho u (1 - u) = 0 on [0, 2pi] x [0, 1]; u(x, 0) = exp(-(x - pi)^2 / (2 (pi/4)^2)); periodic in x.

    Exact solution u = h e^(rho t) / (h e^(rho t) + 1 - h) with h = u(x, 0). Plain PINNs fail more often
    as rho grows (Krishnapriyan et al., 2021).
    """
    name = 'reaction'

    def __init__(self, rho):
        self.rho = float(rho)
        self.lower = (0.0, 0.0)
        self.upper = (2 * math.pi, 1.0)

    def initial(self, x):
        return np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))

    def residual(self, model, X):
        u = model(X)
        return _grad(u, X)[..., 1] - self.rho * u * (1 - u)

    boundary_terms = Advection.boundary_terms  # periodic in x
    boundary_loss = Advection.boundary_loss

    def reference(self, nx=129, nt=51):
        x, t, Xg, T = _grid(self.lower, self.upper, nx, nt)
        h, e = self.initial(Xg), np.exp(self.rho * T)
        return x, t, h * e / (h * e + 1 - h)


class Wave:
    """u_tt - c^2 u_xx = 0 on [0, 1] x [0, 1]; u(0, t) = u(1, t) = 0;
    u(x, 0) = sin(pi x) + 0.5 sin(4 pi x); u_t(x, 0) = 0.

    Exact solution u = sin(pi x) cos(c pi t) + 0.5 sin(4 pi x) cos(4 c pi t). With c = 2 this is the
    wave benchmark of Wang, Yu and Perdikaris (2022), where plain PINNs fail. The initial-velocity
    term u_t(x, 0) = 0 is added to the boundary loss, at x positions spread like the boundary times.
    """
    name = 'wave'

    def __init__(self, c):
        self.c = float(c)
        self.lower = (0.0, 0.0)
        self.upper = (1.0, 1.0)

    def initial(self, x):
        return np.sin(np.pi * x) + 0.5 * np.sin(4 * np.pi * x)

    def residual(self, model, X):
        g = _grad(model(X), X)
        uxx = _grad(g[..., 0], X)[..., 0]
        utt = _grad(g[..., 1], X)[..., 1]
        return utt - self.c ** 2 * uxx

    def boundary_loss(self, model, tb):
        left = torch.stack((torch.full_like(tb, self.lower[0]), tb), -1)
        right = torch.stack((torch.full_like(tb, self.upper[0]), tb), -1)
        x0 = self.lower[0] + (tb - self.lower[1]) / (self.upper[1] - self.lower[1]) * (self.upper[0] - self.lower[0])
        X0 = torch.stack((x0, torch.full_like(x0, self.lower[1])), -1).detach().requires_grad_(True)
        velocity = _grad(model(X0), X0)[..., 1]
        return (model(left) ** 2).mean(-1) + (model(right) ** 2).mean(-1) + (velocity ** 2).mean(-1)

    def reference(self, nx=129, nt=51):
        x, t, Xg, T = _grid(self.lower, self.upper, nx, nt)
        c = self.c
        return x, t, np.sin(np.pi * Xg) * np.cos(c * np.pi * T) + 0.5 * np.sin(4 * np.pi * Xg) * np.cos(4 * c * np.pi * T)


class Helmholtz:
    """u_xx + u_yy + k^2 u = q(x, y) on [-1, 1]^2 with u = 0 on the boundary;
    exact solution u = sin(a1 pi x) sin(a2 pi y) for integer a1, a2.

    Steady problem: the second input plays the role of t. The 'initial' line is y = -1 and the boundary
    loss covers x = -1, x = 1 and y = 1 (at x positions spread like the boundary samples). Wang, Teng and
    Perdikaris (2021) use a1 = 1, a2 = 4, k = 1, where plain PINNs train poorly.
    """
    name = 'helmholtz'

    def __init__(self, a2, a1=1, k=1.0):
        # The exact solution vanishes on the boundary only for integer a1, a2. Until 13 Dec 2026 this
        # silently took int(), so sweep 2's "a2 = 2.5" runs solved a2 = 2 (docs/PINN_SWEEP2.md).
        if float(a1) != int(a1) or float(a2) != int(a2):
            raise ValueError(f'Helmholtz needs integer a1 and a2, got a1={a1}, a2={a2}')
        self.a1, self.a2, self.k = int(a1), int(a2), float(k)
        self.lower = (-1.0, -1.0)
        self.upper = (1.0, 1.0)

    def _exact_t(self, X):
        return torch.sin(self.a1 * math.pi * X[..., 0]) * torch.sin(self.a2 * math.pi * X[..., 1])

    def initial(self, x):
        return np.sin(self.a1 * np.pi * x) * np.sin(self.a2 * np.pi * self.lower[1])

    def residual(self, model, X):
        u = model(X)
        g = _grad(u, X)
        uxx = _grad(g[..., 0], X)[..., 0]
        uyy = _grad(g[..., 1], X)[..., 1]
        q = (self.k ** 2 - (self.a1 ** 2 + self.a2 ** 2) * math.pi ** 2) * self._exact_t(X)
        return uxx + uyy + self.k ** 2 * u - q

    def boundary_loss(self, model, tb):
        xs = self.lower[0] + (tb - self.lower[1]) / (self.upper[1] - self.lower[1]) * (self.upper[0] - self.lower[0])
        edges = (torch.stack((torch.full_like(tb, self.lower[0]), tb), -1),
                 torch.stack((torch.full_like(tb, self.upper[0]), tb), -1),
                 torch.stack((xs, torch.full_like(xs, self.upper[1])), -1))
        return sum(((model(E) - self._exact_t(E)) ** 2).mean(-1) for E in edges)

    def reference(self, nx=129, nt=51):
        x, t, Xg, T = _grid(self.lower, self.upper, nx, nt)
        return x, t, np.sin(self.a1 * np.pi * Xg) * np.sin(self.a2 * np.pi * T)


def make_problem(config):
    if config['pde'] == 'advection':
        return Advection(config['beta'])
    if config['pde'] == 'burgers':
        return Burgers(config['nu'])
    if config['pde'] == 'reaction':
        return Reaction(config['rho'])
    if config['pde'] == 'wave':
        return Wave(config['c'])
    if config['pde'] == 'helmholtz':
        return Helmholtz(config['a2'], config.get('a1', 1), config.get('k', 1.0))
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
