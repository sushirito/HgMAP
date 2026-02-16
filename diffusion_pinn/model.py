"""
Neural network architecture for the PINN.

Standard fully-connected MLP with configurable layer sizes and Xavier/Glorot
weight initialization. tanh is the default activation since it's infinitely
differentiable, which helps when the PDE loss needs second derivatives like u_xx.
"""

import torch
import torch.nn as nn


class PINN_MLP(nn.Module):
    """Standard MLP with Xavier init for PINNs."""

    def __init__(self, layer_sizes, activation_name="tanh", init_gain=1.0):
        super().__init__()

        # pick activation
        if activation_name.lower() == "tanh":
            activation = nn.Tanh()
        elif activation_name.lower() == "relu":
            activation = nn.ReLU()
        elif activation_name.lower() == "sigmoid":
            activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation_name}")

        layers = []
        input_size = layer_sizes[0]

        for i in range(1, len(layer_sizes) - 1):
            linear = nn.Linear(input_size, layer_sizes[i])
            nn.init.xavier_normal_(linear.weight, gain=init_gain)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(activation)
            input_size = layer_sizes[i]

        # output layer (no activation)
        output = nn.Linear(input_size, layer_sizes[-1])
        nn.init.xavier_normal_(output.weight, gain=init_gain)
        nn.init.zeros_(output.bias)
        layers.append(output)

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
