/*
 * LSPR calibration data and mercury concentration estimation.
 *
 * Contains calibration data from our MEEP FDTD simulations (peak wavelengths
 * at known Hg2+ concentrations). Fits a linear regression at load time.
 * Concentration is estimated using the LSPR shift (~2.1nm per 2nM Hg2+).
 * EPA risk tiers: Safe (<1 nM), Caution (1-5 nM), Danger (>5 nM).
 */

const CALIBRATION_DATA = [
  { concentration: 0, peakWavelength: 521.3 },
  { concentration: 2, peakWavelength: 523.4 },
  { concentration: 4, peakWavelength: 525.5 },
  { concentration: 6, peakWavelength: 528.2 },
  { concentration: 8, peakWavelength: 531.5 },
];

const BASELINE_WAVELENGTH = CALIBRATION_DATA[0].peakWavelength;
const EPA_THRESHOLD_NM = 5.0; // nM

// OLS linear regression fit (computed once at load)
function fitLinearRegression(data) {
  const n = data.length;
  let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;

  for (const pt of data) {
    sumX += pt.concentration;
    sumY += pt.peakWavelength;
    sumXY += pt.concentration * pt.peakWavelength;
    sumX2 += pt.concentration * pt.concentration;
  }

  const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  const intercept = (sumY - slope * sumX) / n;

  const meanY = sumY / n;
  let ssTot = 0, ssRes = 0;
  for (const pt of data) {
    const predicted = slope * pt.concentration + intercept;
    ssTot += (pt.peakWavelength - meanY) ** 2;
    ssRes += (pt.peakWavelength - predicted) ** 2;
  }

  return { slope, intercept, r2: 1 - ssRes / ssTot };
}

const FIT = fitLinearRegression(CALIBRATION_DATA);

// LSPR relationship: ~2.1nm red shift per 2nM Hg increase
function wavelengthShiftToConcentration(deltaLambda) {
  return Math.max(0, (deltaLambda / 2.1) * 2);
}

function concentrationToWavelength(concentration) {
  return FIT.slope * concentration + FIT.intercept;
}

function getEPARiskLevel(concentration) {
  if (concentration < 1.0) {
    return {
      level: 'safe',
      label: 'Safe',
      color: '#22c55e',
      description: 'Below limit of detection. Negligible mercury detected.',
    };
  } else if (concentration <= EPA_THRESHOLD_NM) {
    return {
      level: 'caution',
      label: 'Caution',
      color: '#f59e0b',
      description: `Mercury detected (${concentration.toFixed(2)} nM). Approaching EPA limit of ${EPA_THRESHOLD_NM} nM.`,
    };
  } else {
    return {
      level: 'danger',
      label: 'Danger',
      color: '#ef4444',
      description: `Mercury level (${concentration.toFixed(2)} nM) exceeds EPA drinking water threshold of ${EPA_THRESHOLD_NM} nM.`,
    };
  }
}

export {
  CALIBRATION_DATA,
  BASELINE_WAVELENGTH,
  EPA_THRESHOLD_NM,
  FIT,
  wavelengthShiftToConcentration,
  concentrationToWavelength,
  getEPARiskLevel,
};
