"""
Physics loss functions for the 2D heat equation.

Computes the PDE residual u_t - D * (u_xx + u_yy) = 0 at collocation points
via autograd. Also has a Dirichlet BC loss for the edges and initial condition.
"""

import torch
import torch.nn as nn
from ..utils import gradients


class DiffusionPhysics:
    def __init__(self, config):
        self.D = config['physics']['diffusion_coeff']
        self.criterion = nn.MSELoss()

    def loss_pde(self, model, x_collocation):
        """PDE residual: u_t - D*(u_xx + u_yy) = 0 (2D heat equation)."""
        x_collocation.requires_grad_(True)
        u = model(x_collocation)

        grads = gradients(u, x_collocation)
        u_x = grads[:, 0:1]
        u_y = grads[:, 1:2]
        u_t = grads[:, 2:3]

        u_xx = gradients(u_x, x_collocation)[:, 0:1]
        u_yy = gradients(u_y, x_collocation)[:, 1:2]

        residual = u_t - self.D * (u_xx + u_yy)
        return self.criterion(residual, torch.zeros_like(residual))

    def loss_bc(self, model, x_bc, u_bc_target):
        return self.criterion(model(x_bc), u_bc_target)
