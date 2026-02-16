"""
Reference solvers for the 2D heat equation, used to validate the PINN.

Two independent solutions:
  - Analytical: sin(pi*x)*sin(pi*y)*exp(-2*pi^2*D*t), the first eigenmode.
  - FDM: explicit 2D finite difference (forward Euler + central differences).
"""

import numpy as np


def analytical_solution(x, y, t, D):
    """Exact: sin(pi*x)*sin(pi*y)*exp(-2*pi^2*D*t)."""
    return np.sin(np.pi * x) * np.sin(np.pi * y) * np.exp(-2 * np.pi**2 * D * t)


def fdm_simulation(config):
    """Explicit 2D finite difference (forward Euler + central differences)."""
    D = config['physics']['diffusion_coeff']
    nx = config['data'].get('nx', 20)
    ny = config['data'].get('ny', 20)

    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # 2D stability condition
    dt = 0.5 * (dx**2 * dy**2) / ((dx**2 + dy**2) * D)
    nt = int(1.0 / dt)
    t = np.linspace(0, 1, nt)

    u = np.zeros((len(t), nx, ny))

    # IC: sin(pi*x)*sin(pi*y) on interior
    X_ij, Y_ij = np.meshgrid(x[1:-1], y[1:-1], indexing='ij')
    u[0, 1:-1, 1:-1] = np.sin(np.pi * X_ij) * np.sin(np.pi * Y_ij)

    for n in range(len(t) - 1):
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                u[n+1, i, j] = u[n, i, j] + dt * D * (
                    (u[n, i+1, j] - 2*u[n, i, j] + u[n, i-1, j]) / dx**2 +
                    (u[n, i, j+1] - 2*u[n, i, j] + u[n, i, j-1]) / dy**2
                )
        # Dirichlet u=0 on all boundaries
        u[n+1, [0, -1], :] = 0
        u[n+1, :, [0, -1]] = 0

    return x, y, t, u
