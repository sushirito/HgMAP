"""
Runs the full LSPR calibration pipeline.

Simulates several Hg2+ concentrations via FDTD, finds the LSPR peak for each,
and fits a linear regression to build the calibration curve. Reports R^2,
sensitivity, RMSE, and LOD (using the ICH Q2(R1) formula). The resulting data
points get used in the web app's calibration.js.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

from .simulation import run_simulation, CONCENTRATIONS, PLOT_COLORS, PEAK_WL_MIN, PEAK_WL_MAX


def find_peak(wavelengths, extinction):
    """Find the LSPR peak wavelength in the expected range."""
    mask = (wavelengths > PEAK_WL_MIN) & (wavelengths < PEAK_WL_MAX)
    if not np.any(mask):
        return None
    return wavelengths[mask][np.argmax(extinction[mask])]


def analyze_performance(concentrations, peaks):
    """OLS linear regression on concentration vs peak wavelength."""
    X = np.array(concentrations).reshape(-1, 1)
    y = np.array(peaks)

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    residuals = y - y_pred
    lod = 3.3 * np.std(residuals) / model.coef_[0] if model.coef_[0] != 0 else np.nan

    print(f"Sensor Performance")
    print(f"R^2: {r2:.4f}")
    print(f"Sensitivity: {model.coef_[0]:.4f} nm/nM")
    print(f"RMSE: {rmse:.2f} nm")
    print(f"Theoretical LOD: {lod:.2f} nM\n")

    return model


def plot_all():
    """Run sims for each concentration and plot extinction spectra."""
    peak_wavelengths = []
    plt.figure(figsize=(12, 6))

    for conc, color in zip(CONCENTRATIONS, PLOT_COLORS):
        print(f"Simulating {conc} nM Hg2+...")
        wavelengths, extinction = run_simulation(conc)

        peak = find_peak(wavelengths, extinction)
        if peak is not None:
            peak_wavelengths.append(peak)
            plt.plot(wavelengths, extinction, color + '-', linewidth=6,
                     label=f'{conc} nM (Peak: {peak:.1f} nm)')

    analyze_performance(CONCENTRATIONS, peak_wavelengths)

    plt.xlabel('Wavelength (nm)', fontsize=18)
    plt.ylabel('Extinction (-log10(T))', fontsize=18)
    plt.title('LSPR Response to Mercury Concentration', fontsize=24)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_all()
