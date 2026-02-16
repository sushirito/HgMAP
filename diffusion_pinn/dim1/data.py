"""
Training data generation for the 1D diffusion problem.

Samples interior collocation points via Latin Hypercube Sampling, plus
Dirichlet BCs (u=0 at t=0, u=c0 at x=0) and Neumann BCs (du/dx=0 at x=1).
"""

import torch
import numpy as np
from pyDOE import lhs
from ..utils import get_device


class DiffusionData:
    def __init__(self, config):
        self.domain_x = config['physics']['domain_x']
        self.domain_t = config['physics']['domain_t']
        self.c0 = config['physics'].get('c0', 0.0)
        self.n_collocation = config['data']['n_collocation']
        self.n_dirichlet = config['data'].get('n_dirichlet', config['data'].get('n_initial', 100))
        self.n_neumann = config['data'].get('n_neumann', 0)
        self.device = get_device()

        if 'random_seed' in config['data']:
            np.random.seed(config['data']['random_seed'])
            torch.manual_seed(config['data']['random_seed'])

    def get_training_data(self):
        # Latin Hypercube Sampling for collocation points
        lb = np.array([self.domain_x[0], self.domain_t[0]])
        ub = np.array([self.domain_x[1], self.domain_t[1]])
        raw = lb + (ub - lb) * lhs(2, self.n_collocation)
        x_collocation = torch.tensor(raw, dtype=torch.float32, requires_grad=True).to(self.device)

        # Dirichlet BCs: initial condition (t=0) + left boundary (x=0)
        n = self.n_dirichlet // 2

        x_ic = np.random.uniform(self.domain_x[0], self.domain_x[1], (n, 1))
        t_ic = np.zeros((n, 1))
        input_ic = np.hstack((x_ic, t_ic))
        target_ic = np.zeros((n, 1))

        x_left = np.zeros((n, 1))
        t_left = np.random.uniform(self.domain_t[0], self.domain_t[1], (n, 1))
        input_left = np.hstack((x_left, t_left))
        target_left = np.full((n, 1), self.c0)

        x_dirichlet = torch.tensor(np.vstack((input_ic, input_left)),
                                   dtype=torch.float32, requires_grad=True).to(self.device)
        y_dirichlet = torch.tensor(np.vstack((target_ic, target_left)),
                                   dtype=torch.float32).to(self.device)

        # Neumann BC: right boundary (x=1), zero flux dc/dx=0
        t_right = np.random.uniform(self.domain_t[0], self.domain_t[1], (self.n_neumann, 1))
        x_right = np.full((self.n_neumann, 1), self.domain_x[1])
        x_neumann = torch.tensor(np.hstack((x_right, t_right)),
                                 dtype=torch.float32, requires_grad=True).to(self.device)

        return x_collocation, x_dirichlet, y_dirichlet, x_neumann
