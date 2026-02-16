"""
Shared utility functions used across the PINN codebase.

get_device() picks the best available hardware (CUDA > MPS > CPU).
gradients() wraps torch.autograd.grad and keeps the computation graph
alive so we can compute higher-order derivatives like u_xx.
"""

import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def gradients(outputs, inputs):
    """Autograd wrapper, keeps the graph alive for higher-order derivatives."""
    return torch.autograd.grad(
        outputs, inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True
    )[0]
