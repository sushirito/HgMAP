"""
Physics loss functions for the 1D diffusion equation.

Computes the PDE residual u_t - D * u_xx = 0 at collocation points via autograd.
Also has loss functions for Dirichlet BCs (match boundary values) and Neumann
BCs (enforce du/dx = 0 at the boundary).
"""

import torch
import torch.nn as nn
from ..utils import gradients


class DiffusionPhysics:
    def __init__(self, config):
        self.D = config['physics']['diffusion_coeff']
        self.criterion = nn.MSELoss()

    def loss_pde(self, model, x_collocation):
        """PDE residual: u_t - D*u_xx = 0 (1D diffusion equation)."""
        x_collocation.requires_grad_(True)
        u = model(x_collocation)

        grads = gradients(u, x_collocation)
        u_x = grads[:, 0:1]
        u_t = grads[:, 1:2]
        u_xx = gradients(u_x, x_collocation)[:, 0:1]

        residual = u_t - self.D * u_xx
        return self.criterion(residual, torch.zeros_like(residual))

    def loss_dirichlet(self, model, x_dirichlet, u_target):
        return self.criterion(model(x_dirichlet), u_target)

    def loss_neumann(self, model, x_neumann):
        """Zero-flux BC: du/dx = 0 at boundary."""
        u = model(x_neumann)
        u_x = gradients(u, x_neumann)[:, 0:1]
        return self.criterion(u_x, torch.zeros_like(u_x))
