"""
Visualization for the 2D diffusion PINN results.

Generates plots for the 2D problem: 3D surfaces at multiple time steps,
error heatmaps, cross-sections, temporal tracking, contour comparisons,
boundary verification, and convergence curves.
"""

import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import torch
from .solvers import analytical_solution


def eval_model(model, m, device):
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(m, dtype=torch.float32).to(device)
        return model(inputs).cpu().numpy()


def plot_all(model, device, save_dir, config, loss_hist, fdm_data):
    x_fdm, y_fdm, t_fdm, u_fdm = fdm_data
    D = config['physics']['diffusion_coeff']
    os.makedirs(save_dir, exist_ok=True)

    plot_unified_3d(model, device, x_fdm, y_fdm, t_fdm, u_fdm, D, save_dir)
    plot_error_composite(model, device, x_fdm, y_fdm, D, save_dir)
    plot_cross_sections(model, device, save_dir)
    plot_temporal_tracking(model, device, D, save_dir)
    plot_contours(model, device, x_fdm, y_fdm, t_fdm, u_fdm, D, save_dir)
    plot_boundary_check(model, device, save_dir)
    plot_convergence(loss_hist, save_dir)


def plot_unified_3d(model, device, x, y, t, u_fdm, D, save_dir):
    times = [0, 0.25, 0.5, 0.75, 1]
    fig = plt.figure(figsize=(20, 15))
    plot_x = np.linspace(0, 1, 30)
    plot_y = np.linspace(0, 1, 30)
    X, Y = np.meshgrid(plot_x, plot_y)

    for idx, t_val in enumerate(times):
        ax = fig.add_subplot(2, 3, idx+1, projection='3d')
        m = np.stack([X.flatten(), Y.flatten(), np.full_like(X.flatten(), t_val)], axis=1)
        pinn = eval_model(model, m, device).reshape(X.shape)
        analytic = analytical_solution(X, Y, t_val, D)

        fdm_idx = min(int(np.round(t_val * (len(t) - 1))), len(t) - 1)
        ax.plot_surface(X, Y, pinn, cmap='viridis', alpha=0.8)
        ax.contour(X, Y, analytic, zdir='z', offset=0, cmap='hot')

        X_fdm, Y_fdm = np.meshgrid(x, y, indexing='ij')
        ax.scatter(X_fdm, Y_fdm, u_fdm[fdm_idx], c='r', s=10)

        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('u')
        ax.set_title(f't = {t_val:.2f}')
        ax.set_zlim(0, 1)

    plt.suptitle('Evolution: PINN vs Analytical vs FDM', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '3D_Unified_Comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_error_composite(model, device, x, y, D, save_dir):
    times = [0.25, 0.5, 0.75, 1]
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    plot_x = np.linspace(0, 1, 50)
    plot_y = np.linspace(0, 1, 50)
    X, Y = np.meshgrid(plot_x, plot_y)

    for idx, t_val in enumerate(times):
        ax = axes[idx // 2, idx % 2]
        m = np.stack([X.flatten(), Y.flatten(), np.full_like(X.flatten(), t_val)], axis=1)
        pinn = eval_model(model, m, device).reshape(X.shape)
        analytic = analytical_solution(X, Y, t_val, D)
        error = np.abs(pinn - analytic)

        im = ax.imshow(error, origin='lower', extent=[0, 1, 0, 1],
                       norm=mpl.colors.LogNorm(vmin=1e-5, vmax=1e-1), cmap='viridis')
        ax.set_title(f'Error at t = {t_val:.2f}')
        plt.colorbar(im, ax=ax)

    plt.suptitle('Spatial Distribution of PINN Error', fontsize=16)
    plt.savefig(os.path.join(save_dir, 'Error_Composite.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_cross_sections(model, device, save_dir):
    fig = plt.figure(figsize=(20, 8))
    t_vals = np.linspace(0, 1, 50)
    var = np.linspace(0, 1, 50)
    T, VAR = np.meshgrid(t_vals, var)

    # fix x=0.5, vary y and t
    ax1 = fig.add_subplot(121, projection='3d')
    m_x = np.stack([np.full_like(VAR.flatten(), 0.5), VAR.flatten(), T.flatten()], axis=1)
    pinn_x = eval_model(model, m_x, device).reshape(T.shape)
    ax1.plot_surface(T, VAR, pinn_x, cmap='viridis')
    ax1.set_xlabel('Time')
    ax1.set_ylabel('y')
    ax1.set_title('Solution at x=0.5')

    # fix y=0.5, vary x and t
    ax2 = fig.add_subplot(122, projection='3d')
    m_y = np.stack([VAR.flatten(), np.full_like(VAR.flatten(), 0.5), T.flatten()], axis=1)
    pinn_y = eval_model(model, m_y, device).reshape(T.shape)
    ax2.plot_surface(T, VAR, pinn_y, cmap='viridis')
    ax2.set_xlabel('Time')
    ax2.set_ylabel('x')
    ax2.set_title('Solution at y=0.5')

    plt.savefig(os.path.join(save_dir, 'Cross_Sections.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_temporal_tracking(model, device, D, save_dir):
    points = [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)]
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    t_vals = np.linspace(0, 1, 50)

    for idx, (x_val, y_val) in enumerate(points):
        m = np.stack([np.full(50, x_val), np.full(50, y_val), t_vals], axis=1)
        pinn = eval_model(model, m, device).flatten()
        analytic = analytical_solution(x_val, y_val, t_vals, D)

        axes[idx].plot(t_vals, analytic, 'b-', label='Analytical')
        axes[idx].plot(t_vals, pinn, 'r--', label='PINN')
        axes[idx].set_title(f'Point ({x_val}, {y_val})')
        axes[idx].grid(True)
        if idx == 0: axes[idx].legend()

    plt.savefig(os.path.join(save_dir, 'Temporal_Tracking.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_contours(model, device, x_fdm, y_fdm, t_fdm, u_fdm, D, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    t_val = 0.5
    plot_x = np.linspace(0, 1, 50)
    plot_y = np.linspace(0, 1, 50)
    X, Y = np.meshgrid(plot_x, plot_y)

    m = np.stack([X.flatten(), Y.flatten(), np.full_like(X.flatten(), t_val)], axis=1)
    pinn = eval_model(model, m, device).reshape(X.shape)
    analytic = analytical_solution(X, Y, t_val, D)

    fdm_idx = int(t_val * (len(t_fdm) - 1))
    X_fdm, Y_fdm = np.meshgrid(x_fdm, y_fdm, indexing='ij')
    u_fdm_slice = u_fdm[fdm_idx]

    axes[0].contourf(X, Y, pinn, levels=50, cmap='viridis')
    axes[0].set_title('PINN')
    axes[1].contourf(X, Y, analytic, levels=50, cmap='viridis')
    axes[1].set_title('Analytical')
    axes[2].contourf(X_fdm, Y_fdm, u_fdm_slice, levels=50, cmap='viridis')
    axes[2].set_title('FDM')

    plt.savefig(os.path.join(save_dir, 'Enhanced_Contours.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_boundary_check(model, device, save_dir):
    t_vals = [0, 0.25, 0.5, 0.75, 1.0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    x_bound = np.linspace(0, 1, 100)

    for idx, t_val in enumerate(t_vals):
        m_bottom = np.stack([x_bound, np.zeros_like(x_bound), np.full_like(x_bound, t_val)], axis=1)
        u_bottom = eval_model(model, m_bottom, device).flatten()

        m_top = np.stack([x_bound, np.ones_like(x_bound), np.full_like(x_bound, t_val)], axis=1)
        u_top = eval_model(model, m_top, device).flatten()

        axes[idx].plot(x_bound, u_bottom, 'b-', label='Bottom (y=0)')
        axes[idx].plot(x_bound, u_top, 'r--', label='Top (y=1)')
        axes[idx].set_title(f't={t_val}')
        axes[idx].set_ylim(-0.1, 0.1)
        axes[idx].legend()

    plt.savefig(os.path.join(save_dir, 'Boundary_Verification.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_convergence(loss_hist, save_dir):
    loss_hist = np.array(loss_hist)
    if len(loss_hist) == 0: return

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(loss_hist[:, 0], loss_hist[:, 1], 'b-', linewidth=2)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Training Convergence')
    plt.savefig(os.path.join(save_dir, 'Convergence_2D.png'), dpi=300, bbox_inches='tight')
    plt.close()
