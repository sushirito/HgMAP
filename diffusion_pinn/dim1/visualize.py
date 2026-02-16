"""
Visualization for the 1D diffusion PINN results.

Generates plots comparing PINN vs analytical vs FDM: convergence curves,
3D surfaces, error snapshots, heatmaps, temporal evolution, and
concentration profiles at various time steps.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import torch
import os
from .solvers import analytical_solution


def build_mesh(N, t_val):
    x_vals = np.linspace(0, 1, N)
    m = np.stack(np.meshgrid(x_vals, [t_val]), -1).reshape(-1, 2)
    return x_vals, t_val, m


def eval_model(model, m, device):
    model.eval()
    with torch.no_grad():
        t = torch.tensor(m, dtype=torch.float32).to(device)
        return model(t).cpu().numpy()


def plot_all(model, device, save_dir, config, loss_hist, fdm_data):
    x_fdm, t_fdm, c_fdm = fdm_data
    D = config['physics']['diffusion_coeff']
    c0 = config['physics']['c0']
    os.makedirs(save_dir, exist_ok=True)

    plot_convergence_metrics(loss_hist, model, device, x_fdm, t_fdm, D, c0, save_dir)
    plot_3d_surfaces(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir)
    plot_error_snapshots(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir)
    plot_error_heatmaps(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir)
    plot_temporal_evolution(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir)
    plot_concentration_snapshots(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir)


def plot_convergence_metrics(loss_hist, model, device, x, t, D, c0, save_dir):
    loss_hist = np.array(loss_hist)
    fig, ax1 = plt.subplots(figsize=(12, 6))

    if len(loss_hist) > 0:
        ax1.semilogy(loss_hist[:, 0], loss_hist[:, 1], 'b-', label='Training Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss (log scale)', color='b')
    else:
        ax1.text(0.5, 0.5, "No Loss History Provided")

    # relative L2 error vs analytical solution over time
    X, T = np.meshgrid(x, t)
    full_mesh = np.hstack([X.flatten()[:, None], T.flatten()[:, None]])
    pinn_full = eval_model(model, full_mesh, device).reshape(X.shape)

    analytic_full = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            analytic_full[i, j] = analytical_solution(X[i, j], max(T[i, j], 1e-6), D, c0)

    l2_errors = []
    for i in range(1, len(t)):
        num = np.linalg.norm(pinn_full[:i] - analytic_full[:i])
        den = np.linalg.norm(analytic_full[:i]) + 1e-12
        l2_errors.append(num / den)

    ax2 = ax1.twinx()
    ax2.plot(range(1, len(t)), l2_errors, 'r--', label='Relative L2 Error')
    ax2.set_ylabel('L2 Error', color='r')
    plt.title('Convergence Metrics')
    fig.tight_layout()
    plt.savefig(os.path.join(save_dir, 'Convergence_Dashboard.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_3d_surfaces(model, device, x, t, c_fdm, D, c0, save_dir):
    X, T = np.meshgrid(x, t)
    full_mesh = np.hstack([X.flatten()[:, None], T.flatten()[:, None]])
    pinn_pred = eval_model(model, full_mesh, device).reshape(X.shape)

    analytic = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            analytic[i, j] = analytical_solution(X[i, j], T[i, j], D, c0)

    fig = plt.figure(figsize=(18, 5))
    titles = ['PINN Solution', 'FDM Solution', 'Analytical Solution']
    data = [pinn_pred, c_fdm, analytic]

    for i in range(3):
        ax = fig.add_subplot(1, 3, i+1, projection='3d')
        surf = ax.plot_surface(X, T, data[i], cmap='rainbow', rstride=1, cstride=1, antialiased=False)
        ax.view_init(30, 135)
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('t', fontsize=12)
        ax.set_zlabel('c(x,t)', fontsize=12)
        ax.set_title(titles[i], fontweight='bold')
        fig.colorbar(surf, ax=ax, shrink=0.5)

    plt.savefig(os.path.join(save_dir, '3D_Surface_Comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_error_snapshots(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir):
    times = [0.25, 0.5, 0.75, 1.0]
    fig, axs = plt.subplots(4, 1, figsize=(10, 16))

    for idx, t_val in enumerate(times):
        x_vals = np.linspace(0, 1, 100)
        mesh = np.stack([x_vals, np.full_like(x_vals, t_val)], axis=1)
        pinn = eval_model(model, mesh, device).squeeze()

        fdm_t_idx = min(int(np.round(t_val * (len(t_fdm) - 1))), len(t_fdm) - 1)
        fdm_interp = np.interp(x_vals, x_fdm, c_fdm[fdm_t_idx, :])
        analytic = analytical_solution(x_vals, t_val, D, c0)

        axs[idx].plot(x_vals, analytic, 'b-', label='Analytical')
        axs[idx].plot(x_vals, pinn, 'r--', linewidth=2, label='PINN')
        axs[idx].plot(x_vals, fdm_interp, 'g:', linewidth=2, label='FDM')

        pinn_err = np.abs(pinn - analytic)
        fdm_err = np.abs(fdm_interp - analytic)
        axs[idx].fill_between(x_vals, analytic - pinn_err, analytic + pinn_err, color='r', alpha=0.1)
        axs[idx].fill_between(x_vals, analytic - fdm_err, analytic + fdm_err, color='g', alpha=0.1)

        axs[idx].set_title(f't = {t_val:.2f}', fontsize=12)
        axs[idx].grid(True, alpha=0.3)
        if idx == 0:
            axs[idx].legend(loc='upper right')

    plt.savefig(os.path.join(save_dir, 'Multi_Time_Error_Snapshots.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_error_heatmaps(model, device, x, t, c_fdm, D, c0, save_dir):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    X, T = np.meshgrid(x, t)
    full_mesh = np.hstack([X.flatten()[:, None], T.flatten()[:, None]])
    pinn_full = eval_model(model, full_mesh, device).reshape(X.shape)

    analytic_full = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            analytic_full[i, j] = analytical_solution(X[i, j], T[i, j], D, c0)

    pinn_err = np.abs(pinn_full - analytic_full)
    fdm_err = np.abs(c_fdm - analytic_full)

    for ax, data, title in zip([ax1, ax2], [pinn_err, fdm_err], ['PINN Error', 'FDM Error']):
        im = ax.pcolormesh(X, T, data, norm=mpl.colors.LogNorm(vmin=1e-4, vmax=1),
                           cmap='viridis', shading='auto')
        fig.colorbar(im, ax=ax)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('x')
        ax.set_ylabel('t')

    plt.savefig(os.path.join(save_dir, 'Error_Heatmaps.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_temporal_evolution(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir):
    x_points = [0.25, 0.5, 0.75]
    fig, axs = plt.subplots(len(x_points), 1, figsize=(10, 12))

    for idx, x_val in enumerate(x_points):
        t_vals = np.linspace(0, 1, 50)
        mesh = np.stack([np.full_like(t_vals, x_val), t_vals], axis=1)
        pinn_t = eval_model(model, mesh, device).squeeze()

        analytic_t = []
        fdm_t = []
        for ti in t_vals:
            analytic_t.append(analytical_solution(x_val, max(ti, 1e-6), D, c0))
            fdm_idx_t = min(int(np.round(ti * (len(t_fdm) - 1))), len(t_fdm) - 1)
            fdm_idx_x = np.argmin(np.abs(x_fdm - x_val))
            fdm_t.append(c_fdm[fdm_idx_t, fdm_idx_x])

        axs[idx].plot(t_vals, analytic_t, 'b-', label='Analytical')
        axs[idx].plot(t_vals, pinn_t, 'r--', label='PINN')
        axs[idx].plot(t_vals, fdm_t, 'g:', label='FDM')
        axs[idx].set_title(f'x = {x_val:.2f}', fontsize=12)
        axs[idx].grid(True, alpha=0.3)
        axs[idx].set_ylabel('c(x,t)')
        if idx == 0:
            axs[idx].legend()

    axs[-1].set_xlabel('t')
    plt.savefig(os.path.join(save_dir, 'Temporal_Evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_concentration_snapshots(model, device, x_fdm, t_fdm, c_fdm, D, c0, save_dir):
    """PINN vs FDM vs analytical at 4 time steps."""
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Concentration Solutions at Different Time Steps', fontsize=16)

    for i, t_val in enumerate([0, 0.25, 0.5, 1]):
        ax = axs[i // 2, i % 2]
        x_vals = np.linspace(0, 1, 20)
        mesh = np.stack([x_vals, np.full_like(x_vals, t_val)], axis=1)

        pinn = eval_model(model, mesh, device).squeeze()
        idx_t = min(int(np.round(t_val * (len(t_fdm) - 1))), len(t_fdm) - 1)
        fdm_slice = c_fdm[idx_t, :]
        analytic = analytical_solution(x_vals, t_val, D, c0)

        ax.plot(x_vals, pinn, ms=15, marker='X', color='r', linestyle='None', label="NN solution")
        ax.plot(x_vals, fdm_slice, ms=8, marker='s', color='g', linestyle='None', label="FDM solution")
        ax.plot(x_vals, analytic, 'b-', linewidth=2, label="Analytical solution")
        ax.set_title(f't = {t_val:.3f}')
        ax.set_xlabel('x')
        ax.set_ylabel('Concentration c(x,t)')
        ax.grid(True)
        ax.legend(loc='best', frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'Concentration_Snapshots.png'), dpi=300, bbox_inches='tight')
    plt.close()
