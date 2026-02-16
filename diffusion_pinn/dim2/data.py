"""
Training data generation for the 2D diffusion problem.

Samples collocation points in (x, y, t) via Latin Hypercube Sampling. Initial
condition is sin(pi*x)*sin(pi*y). Dirichlet BCs enforce u=0 on all four edges.
"""

import torch
import numpy as np
from pyDOE import lhs
from ..utils import get_device


class DiffusionData:
    def __init__(self, config):
        self.domain_x = config['physics']['domain_x']
        self.domain_y = config['physics'].get('domain_y', [0.0, 1.0])
        self.domain_t = config['physics']['domain_t']
        self.n_collocation = config['data']['n_collocation']
        self.n_dirichlet = config['data'].get('n_dirichlet', config['data'].get('n_initial', 100))
        self.device = get_device()

        if 'random_seed' in config['data']:
            np.random.seed(config['data']['random_seed'])
            torch.manual_seed(config['data']['random_seed'])

    def get_training_data(self):
        # Latin Hypercube Sampling for interior collocation points (x, y, t)
        lb = np.array([self.domain_x[0], self.domain_y[0], self.domain_t[0]])
        ub = np.array([self.domain_x[1], self.domain_y[1], self.domain_t[1]])
        raw = lb + (ub - lb) * lhs(3, self.n_collocation)
        x_collocation = torch.tensor(raw, dtype=torch.float32, requires_grad=True).to(self.device)

        n_init = self.n_dirichlet

        # initial condition: u(x,y,0) = sin(pi*x)*sin(pi*y)
        x_init = np.random.uniform(self.domain_x[0], self.domain_x[1], (n_init, 1))
        y_init = np.random.uniform(self.domain_y[0], self.domain_y[1], (n_init, 1))
        t_init = np.zeros((n_init, 1))
        init_pts = np.hstack((x_init, y_init, t_init))
        u_init = np.sin(np.pi * x_init) * np.sin(np.pi * y_init)

        # Dirichlet BCs: u=0 on all 4 edges
        n_bc = n_init // 4

        y_l = np.random.uniform(self.domain_y[0], self.domain_y[1], (n_bc, 1))
        t_l = np.random.uniform(self.domain_t[0], self.domain_t[1], (n_bc, 1))
        pts_left = np.hstack((np.zeros((n_bc, 1)), y_l, t_l))

        y_r = np.random.uniform(self.domain_y[0], self.domain_y[1], (n_bc, 1))
        t_r = np.random.uniform(self.domain_t[0], self.domain_t[1], (n_bc, 1))
        pts_right = np.hstack((np.ones((n_bc, 1)), y_r, t_r))

        x_b = np.random.uniform(self.domain_x[0], self.domain_x[1], (n_bc, 1))
        t_b = np.random.uniform(self.domain_t[0], self.domain_t[1], (n_bc, 1))
        pts_bottom = np.hstack((x_b, np.zeros((n_bc, 1)), t_b))

        x_t = np.random.uniform(self.domain_x[0], self.domain_x[1], (n_bc, 1))
        t_t = np.random.uniform(self.domain_t[0], self.domain_t[1], (n_bc, 1))
        pts_top = np.hstack((x_t, np.ones((n_bc, 1)), t_t))

        bc_pts = np.vstack((pts_left, pts_right, pts_bottom, pts_top))
        u_bc = np.zeros((bc_pts.shape[0], 1))

        x_boundary = torch.tensor(np.vstack((init_pts, bc_pts)),
                                  dtype=torch.float32, requires_grad=True).to(self.device)
        y_boundary = torch.tensor(np.vstack((u_init, u_bc)),
                                  dtype=torch.float32).to(self.device)

        return x_collocation, x_boundary, y_boundary
