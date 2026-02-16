"""
Reference solvers for the 1D diffusion equation, used to validate the PINN.

Two independent solutions:
  - Analytical: c(x,t) = c0 * erfc(x / sqrt(4*D*t)), the standard textbook
    result for diffusion with a constant source (Crank, 1975).
  - FDM: explicit finite difference (forward Euler + central differences).
"""

import numpy as np
import scipy.special as sp


def analytical_solution(x, t, D, c0):
    """Exact solution using the complementary error function: c0 * erfc(x / sqrt(4Dt))."""
    if np.isscalar(t) and t == 0:
        return np.zeros_like(x)
    return c0 * (1 - sp.erf(x / np.sqrt(4 * D * t)))


def fdm_simulation(config):
    """Explicit finite difference method (forward Euler in time, central differences in space)."""
    D = config['physics']['diffusion_coeff']
    c0 = config['physics']['c0']

    points_in_x = 20
    x = np.linspace(0, 1, points_in_x)
    dx = x[1] - x[0]

    # stability condition: dt <= 0.5 * dx^2 / D
    dt = 0.5 * dx**2 / D
    points_in_t = int(1.0 / dt)
    t = np.linspace(0, 1, points_in_t)
    real_dt = t[1] - t[0]

    c = np.zeros((len(t), len(x)))

    for n in range(len(t) - 1):
        c[n+1, 0] = c0  # Dirichlet at x=0

        for i in range(1, len(x) - 1):
            c[n+1, i] = c[n, i] + real_dt * D * (c[n, i+1] - 2*c[n, i] + c[n, i-1]) / dx**2

        c[n+1, -1] = c[n+1, -2]  # Neumann (zero flux) at x=1

    return x, t, c
