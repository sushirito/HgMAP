# HgMAP: Mercury Detection via LSPR Colorimetric Analysis

## Overview

HgMAP is a system for detecting mercury (Hg2+) concentration in water. It combines three things:

1. **Physics-Informed Neural Networks (PINNs)** that solve the diffusion equation governing how mercury spreads through the sensor's gold nanoparticle layer. We train these in both 1D and 2D and compare against finite difference methods (FDM) and analytical solutions to validate accuracy.

2. **FDTD electromagnetic simulations** (via MEEP) that model how gold nanoparticles' LSPR absorption peak shifts when mercury binds to their cysteine thiol coating. This gives us the calibration curve, or how many nanometers the peak shifts per nM of mercury.

3. **A web application** that lets users upload before/after photos of a sensor strip, extract the dominant color, convert it to a wavelength, and use the calibration data to estimate mercury concentration. It also flags whether the reading exceeds EPA drinking water limits.

---

## Directory Structure

```
HgMAP_PINNs/
├── README.md
├── requirements.txt
├── configs/
│   ├── 1d.yaml                 ← 1D diffusion PINN config
│   ├── 1d_test.yaml            ← Quick 1D test config
│   ├── 2d.yaml                 ← 2D diffusion PINN config
│   └── 2d_test.yaml            ← Quick 2D test config
├── diffusion_pinn/             ← PINN training + visualization
│   ├── main.py                 ← ** ENTRY POINT **
│   ├── model.py                ← MLP architecture
│   ├── utils.py                ← Device detection + autograd helpers
│   ├── dim1/                   ← 1D-specific code
│   │   ├── data.py             ← Training data (LHS + BCs)
│   │   ├── physics.py          ← PDE residual loss
│   │   ├── solvers.py          ← Analytical + FDM solvers
│   │   └── visualize.py        ← Plots
│   └── dim2/                   ← 2D-specific code
│       ├── data.py             ← Training data (3D LHS + BCs)
│       ├── physics.py          ← PDE residual loss
│       ├── solvers.py          ← Analytical + FDM solvers
│       └── visualize.py        ← Plots
├── lspr_calibration/           ← MEEP FDTD simulations
│   ├── simulation.py           ← Core FDTD sim
│   └── run_calibration.py      ← ** ENTRY POINT **
└── app/                        ← Web app
    ├── index.html              ← ** ENTRY POINT (open in browser) **
    ├── style.css               ← Styling
    └── js/
        ├── main.js             ← App logic
        ├── color.js            ← Wavelength <-> RGB (Bruton)
        ├── calibration.js      ← Calibration data + regression
        └── crop.js             ← Image crop tool
```

---

## What Each File Does

### `diffusion_pinn/`

| File | Description |
|------|-------------|
| `main.py` | Entry point. Loads config, builds network, trains with Adam (PDE + BC losses), runs FDM comparison, generates plots. Use `--evaluate` to skip training. |
| `model.py` | `PINN_MLP`: fully-connected network with Xavier init and configurable activation (tanh by default). |
| `utils.py` | `get_device()` picks CUDA > MPS > CPU. `gradients()` wraps autograd for higher-order derivatives. |

### `diffusion_pinn/dim1/`

| File | Description |
|------|-------------|
| `data.py` | LHS collocation points + Dirichlet/Neumann boundary conditions for 1D diffusion. |
| `physics.py` | PDE residual loss (u_t - D*u_xx = 0) and BC losses via autograd. |
| `solvers.py` | Analytical solution via erfc (Crank, 1975) and explicit FDM for comparison. |
| `visualize.py` | Convergence plots, 3D surfaces, error heatmaps, temporal evolution, snapshots. |

### `diffusion_pinn/dim2/`

| File | Description |
|------|-------------|
| `data.py` | 3D LHS collocation points + Dirichlet BCs on all four edges for 2D diffusion. |
| `physics.py` | PDE residual loss (u_t - D*(u_xx + u_yy) = 0) and BC loss via autograd. |
| `solvers.py` | Analytical eigenfunction solution and explicit 2D FDM for comparison. |
| `visualize.py` | 3D surfaces, error heatmaps, cross-sections, contour comparisons, convergence. |

### `lspr_calibration/`

| File | Description |
|------|-------------|
| `simulation.py` | MEEP FDTD simulation of a gold core-shell nanoparticle. Drude model for gold, Maxwell-Garnett for mercury-loaded thiol shell. Computes extinction spectra. |
| `run_calibration.py` | Runs simulations at multiple Hg2+ concentrations, fits linear regression, reports R^2, sensitivity, RMSE, and LOD (ICH Q2(R1)). |

### `app/`

| File | Description |
|------|-------------|
| `index.html` | Single-page app with before/after upload cards, crop canvases, results display, and calibration chart. |
| `style.css` | Dark theme, glassmorphism, responsive grid, CSS custom properties. |
| `js/main.js` | Handles uploads, crop tools, color extraction, analysis pipeline, and chart drawing. |
| `js/color.js` | Dan Bruton's wavelength-to-RGB approximation + brute-force reverse lookup. |
| `js/calibration.js` | Hardcoded calibration data from MEEP sims, linear regression, EPA risk tiers. |
| `js/crop.js` | Canvas-based interactive crop tool using pointer events. |

### `configs/`

| File | Description |
|------|-------------|
| `1d.yaml` | Full 1D config: 10 hidden layers of 32 neurons, 10k collocation points, 1000 iterations. |
| `1d_test.yaml` | Lightweight 1D config for quick test runs. |
| `2d.yaml` | Full 2D config: 13 hidden layers of 50 neurons, 10k collocation points, 35k iterations. |
| `2d_test.yaml` | Lightweight 2D config for quick test runs. |

---

## How to Run

```bash
# Install Python dependencies
pip install -r requirements.txt

# Train a 1D PINN
python -m diffusion_pinn.main --config configs/1d.yaml

# Train a 2D PINN
python -m diffusion_pinn.main --config configs/2d.yaml

# Evaluate only (skip training, just plot from saved model)
python -m diffusion_pinn.main --config configs/1d.yaml --evaluate

# Run LSPR calibration simulations (requires MEEP)
python -m lspr_calibration.run_calibration

# Open the web app (or just open app/index.html in a browser)
python -m http.server 8000 --directory app
```

---

## Attributions & References

### Code Acquired or Adapted

1. **Dan Bruton's Wavelength-to-RGB Algorithm**
   - Used in: `app/js/color.js`
   - Source: [http://www.midnightkite.com/color.html](http://www.midnightkite.com/color.html)
   - Author: Dan Bruton, Stephen F. Austin State University.

2. **PINN Methodology (Raissi et al., 2019)**
   - Used in: `diffusion_pinn/` (entire package)
   - M. Raissi, P. Perdikaris, G.E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," *Journal of Computational Physics*, Vol. 378, pp. 686-707, 2019.

3. **Xavier/Glorot Initialization**
   - Used in: `diffusion_pinn/model.py`
   - X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," *Proceedings of AISTATS*, 2010.

4. **MEEP (MIT Electromagnetic Equation Propagation)**
   - Used in: `lspr_calibration/simulation.py`
   - Open-source FDTD software. License: GNU GPL v2+
   - [https://meep.readthedocs.io](https://meep.readthedocs.io)

5. **Drude Model Parameters for Gold**
   - Used in: `lspr_calibration/simulation.py`
   - A.D. Rakic, A.B. Djurisic, J.M. Elazar, M.L. Majewski, "Optical properties of metallic films for vertical-cavity optoelectronic devices," *Applied Optics*, Vol. 37, No. 22, pp. 5271-5283, 1998.

6. **ICH Q2(R1) LOD Formula**
   - Used in: `lspr_calibration/run_calibration.py`
   - ICH Harmonised Tripartite Guideline, "Validation of Analytical Procedures: Text and Methodology," Q2(R1), 2005.

7. **Analytical Diffusion Solutions**
   - Used in: `diffusion_pinn/dim1/solvers.py`, `diffusion_pinn/dim2/solvers.py`
   - J. Crank, "The Mathematics of Diffusion," 2nd ed., Oxford University Press, 1975.

### Libraries

**Python:**
| Library | Purpose |
|---------|---------|
| PyTorch | Neural network training and autograd |
| NumPy | Numerical computation |
| Matplotlib | Plotting |
| SciPy | Error function for analytical solutions |
| pyDOE | Latin Hypercube Sampling |
| scikit-learn | Linear regression |
| MEEP | FDTD electromagnetic simulation |
| h5py | HDF5 I/O (used by MEEP) |
| PyYAML | Config file parsing |

**JavaScript:** No external libraries. Vanilla JS only.

**Fonts:** Inter and JetBrains Mono (Google Fonts).
