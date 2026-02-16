"""
FDTD electromagnetic simulation of LSPR response to mercury binding.

Uses MEEP to simulate a gold nanoparticle's absorption spectrum at different
mercury concentrations. The particle is modeled as a core-shell structure
(10nm gold core + 88nm cysteine thiol shell) in water. Gold uses a single-pole
Drude model with parameters consistent with Rakic et al. 1998.

Mercury binding increases the shell's dielectric constant via Maxwell-Garnett
effective medium theory. We run background and sample simulations for each
concentration and compute extinction from the transmission ratio.
"""


import meep as mp
import numpy as np

# --- sim parameters ---
CONCENTRATIONS = [0, 2, 4, 6, 8]  # nM
PLOT_COLORS = ['b', 'g', 'r', 'c', 'm']

PEAK_WL_MIN = 500   # nm, peak detection window
PEAK_WL_MAX = 540

RESOLUTION = 100     # grid points per µm
PML_THICKNESS = 1.0  # µm
CELL_XY = 4.0        # µm (before PML)
SIM_TIME = 200

# source centered at 520nm
SOURCE_WL = 0.52
SOURCE_FWIDTH = 0.1 / 0.52
SOURCE_Y = -1.5
SOURCE_X_SIZE = 3.0

# flux monitor
FLUX_Y = 1.5
FLUX_X_SIZE = 3.0
FLUX_CENTER = 1 / 0.52
FLUX_WIDTH = 0.2 / 0.52
FLUX_NFREQ = 200


def setup_materials(concentration):
    """Drude model for gold + Maxwell-Garnett effective medium for the thiol-Hg layer."""
    eV_um_scale = 8065.54429  # conversion: 1 eV in 1/µm

    # gold: Drude model
    gold = mp.Medium(
        epsilon=1.0,
        E_susceptibilities=[
            mp.DrudeSusceptibility(
                frequency=9.03 * eV_um_scale,
                gamma=0.026 * eV_um_scale,
                sigma=1.0
            )
        ]
    )

    # mercury binding fraction: linear up to saturation at 8nM
    binding = min(concentration / 8, 1.0)
    delta_eps = 0.5 * binding + 0.25 * binding**2

    # cysteine shell: epsilon increases with mercury binding
    thiol = mp.Medium(epsilon=1.62**2 + delta_eps)

    water = mp.Medium(epsilon=1.33**2)

    return gold, thiol, water


def make_nanoparticle(gold, thiol):
    """Core-shell geometry: 10nm gold core + 88nm cysteine shell."""
    return [
        mp.Cylinder(radius=0.010, material=gold),
        mp.Cylinder(radius=0.098, material=thiol)
    ]


def run_simulation(concentration):
    """Run background + sample FDTD sims, return extinction spectrum."""
    dpml = PML_THICKNESS
    cell = mp.Vector3(CELL_XY + 2*dpml, CELL_XY + 2*dpml, 0)

    gold, thiol, water = setup_materials(concentration)
    geometry = make_nanoparticle(gold, thiol)

    sources = [mp.Source(
        mp.GaussianSource(FLUX_CENTER, fwidth=SOURCE_FWIDTH),
        component=mp.Ez,
        center=mp.Vector3(0, SOURCE_Y),
        size=mp.Vector3(SOURCE_X_SIZE, 0)
    )]

    flux_region = mp.FluxRegion(
        center=mp.Vector3(0, FLUX_Y),
        size=mp.Vector3(FLUX_X_SIZE, 0)
    )

    # background sim (no nanoparticle)
    sim_bg = mp.Simulation(
        cell_size=cell,
        boundary_layers=[mp.PML(dpml)],
        geometry=[],
        sources=sources,
        resolution=RESOLUTION,
        default_material=water
    )
    flux_bg = sim_bg.add_flux(FLUX_CENTER, FLUX_WIDTH, FLUX_NFREQ, flux_region)
    sim_bg.run(until=SIM_TIME)
    empty_flux = mp.get_fluxes(flux_bg)

    # sample sim (with nanoparticle)
    sim_sample = mp.Simulation(
        cell_size=cell,
        boundary_layers=[mp.PML(dpml)],
        geometry=geometry,
        sources=sources,
        resolution=RESOLUTION,
        default_material=water
    )
    flux_sample = sim_sample.add_flux(FLUX_CENTER, FLUX_WIDTH, FLUX_NFREQ, flux_region)
    sim_sample.run(until=SIM_TIME)
    transmitted = mp.get_fluxes(flux_sample)

    # Beer-Lambert extinction
    transmission = np.clip(np.array(transmitted) / np.array(empty_flux), 1e-20, None)
    extinction = -np.log10(transmission)

    wavelengths = 1000 / np.array(mp.get_flux_freqs(flux_sample))
    order = np.argsort(wavelengths)
    return wavelengths[order], extinction[order]
