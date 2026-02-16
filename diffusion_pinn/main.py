"""
Main entry point for training the diffusion PINN.

Loads a YAML config, builds the network, and trains using Adam with a combined
PDE + boundary condition loss. After training it runs a FDM comparison and
generates plots. Use --evaluate to skip training and just plot a saved model.

Usage:
    python -m diffusion_pinn.main --config configs/1d.yaml
    python -m diffusion_pinn.main --config configs/2d.yaml --evaluate
"""

import argparse
import yaml
import torch
import torch.optim as optim
import os
import time

from .model import PINN_MLP
from .utils import get_device


def train():
    parser = argparse.ArgumentParser(description="Train PINN for 1D/2D Diffusion")
    parser.add_argument("--config", type=str, default="configs/1d.yaml")
    parser.add_argument("--evaluate", action="store_true", help="skip training, just plot")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    results_dir = "results"
    if config['experiment_name'] != "1D_Diffusion_Feb2026":
        results_dir = f"results_{config['experiment_name']}"
    os.makedirs(results_dir, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    problem_type = config.get('problem_type', '1d')
    print(f"Problem Type: {problem_type}")

    # load the right dimension-specific modules
    if problem_type == '2d':
        from .dim2 import data as data_pkg
        from .dim2 import physics as physics_pkg
        from .dim2 import solvers as solvers_pkg
        from .dim2 import visualize as viz_pkg
    else:
        from .dim1 import data as data_pkg
        from .dim1 import physics as physics_pkg
        from .dim1 import solvers as solvers_pkg
        from .dim1 import visualize as viz_pkg

    data_module = data_pkg.DiffusionData(config)
    physics_module = physics_pkg.DiffusionPhysics(config)
    training_data = data_module.get_training_data()

    model = PINN_MLP(
        config['model']['layer_sizes'],
        config['model']['activation'],
        config['model']['init_gain']
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    losses_history = []

    if args.evaluate:
        model_path = os.path.join(results_dir, 'model.pth')
        print(f"Loading model from {model_path}...")
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
        else:
            print("Model file not found, can't evaluate.")
            return
    else:
        start = time.time()
        max_iter = config['training']['max_iter']
        print(f"Training for {max_iter} iterations...")

        for i in range(max_iter + 1):
            optimizer.zero_grad()

            if problem_type == '2d':
                x_colloc, x_bc, u_bc = training_data
                loss_pde = physics_module.loss_pde(model, x_colloc)
                loss_bc = physics_module.loss_bc(model, x_bc, u_bc)
                loss = loss_pde + loss_bc
                loss_dir = loss_bc
                loss_neu = torch.tensor(0.0)
            else:
                x_colloc, x_dir, y_dir, x_neu = training_data
                loss_pde = physics_module.loss_pde(model, x_colloc)
                loss_dir = physics_module.loss_dirichlet(model, x_dir, y_dir)
                loss_neu = physics_module.loss_neumann(model, x_neu)
                loss = loss_pde + loss_dir + loss_neu

            loss.backward()
            optimizer.step()

            losses_history.append([i, loss.item(), loss_dir.item(), loss_neu.item(), loss_pde.item()])

            if i % config['training']['log_interval'] == 0:
                print(f"Iter {i}: Total={loss.item():.4e}, PDE={loss_pde.item():.4e}, "
                      f"Dir={loss_dir.item():.4e}, Neu={loss_neu.item():.4e}")

        torch.save(model.state_dict(), os.path.join(results_dir, "model.pth"))
        print(f"Done in {time.time() - start:.2f}s")

    # FDM comparison + plots
    print("Running FDM...")
    fdm_results = solvers_pkg.fdm_simulation(config)

    print("Plotting...")
    viz_pkg.plot_all(model, device, results_dir, config, losses_history, fdm_results)

    print(f"Results saved to {results_dir}")


if __name__ == "__main__":
    train()
