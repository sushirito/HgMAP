/*
 * Main application logic for the HgMAP web app.
 *
 * Handles image uploads, crop tool initialization, color extraction (RGB to
 * wavelength via Bruton's algorithm), and the analysis pipeline that computes
 * wavelength shift -> Hg2+ concentration -> EPA risk classification. Also
 * draws the calibration chart on canvas.
 */

import { CropTool } from './crop.js';
import { extractAverageRGB, rgbToDominantWavelength, wavelengthToCSS } from './color.js';
import {
    CALIBRATION_DATA,
    BASELINE_WAVELENGTH,
    FIT,
    wavelengthShiftToConcentration,
    concentrationToWavelength,
    getEPARiskLevel,
} from './calibration.js';

let beforeData = null;
let afterData = null;

const beforeInput = document.getElementById('before-input');
const afterInput = document.getElementById('after-input');
const beforeCanvas = document.getElementById('before-canvas');
const afterCanvas = document.getElementById('after-canvas');
const beforeConfirmBtn = document.getElementById('before-confirm');
const afterConfirmBtn = document.getElementById('after-confirm');
const beforePlaceholder = document.getElementById('before-placeholder');
const afterPlaceholder = document.getElementById('after-placeholder');
const resultsSection = document.getElementById('results-section');
const analyzeBtn = document.getElementById('analyze-btn');

// crop tools with callbacks
const beforeCrop = new CropTool(beforeCanvas, beforeConfirmBtn, (imageData) => {
    const avgRGB = extractAverageRGB(imageData);
    const { wavelength, distance } = rgbToDominantWavelength(avgRGB.r, avgRGB.g, avgRGB.b);
    beforeData = { imageData, avgRGB, wavelength, distance };
    updateColorPreview('before', avgRGB, wavelength);
    checkReady();
});

const afterCrop = new CropTool(afterCanvas, afterConfirmBtn, (imageData) => {
    const avgRGB = extractAverageRGB(imageData);
    const { wavelength, distance } = rgbToDominantWavelength(avgRGB.r, avgRGB.g, avgRGB.b);
    afterData = { imageData, avgRGB, wavelength, distance };
    updateColorPreview('after', avgRGB, wavelength);
    checkReady();
});

// file upload handlers
beforeInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    beforePlaceholder.style.display = 'none';
    beforeCanvas.style.display = 'block';
    beforeConfirmBtn.style.display = 'inline-flex';
    beforeData = null;
    await beforeCrop.loadFile(file);
    checkReady();
});

afterInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    afterPlaceholder.style.display = 'none';
    afterCanvas.style.display = 'block';
    afterConfirmBtn.style.display = 'inline-flex';
    afterData = null;
    await afterCrop.loadFile(file);
    checkReady();
});

analyzeBtn.addEventListener('click', () => runAnalysis());

// click on upload area triggers file picker
document.getElementById('before-upload-area').addEventListener('click', (e) => {
    if (e.target === beforeInput || e.target.closest('.crop-confirm-btn')) return;
    beforeInput.click();
});

document.getElementById('after-upload-area').addEventListener('click', (e) => {
    if (e.target === afterInput || e.target.closest('.crop-confirm-btn')) return;
    afterInput.click();
});

function updateColorPreview(which, avgRGB, wavelength) {
    const preview = document.getElementById(`${which}-color-preview`);
    preview.style.display = 'flex';
    preview.querySelector('.color-swatch').style.backgroundColor =
        `rgb(${avgRGB.r}, ${avgRGB.g}, ${avgRGB.b})`;
    preview.querySelector('.color-info').innerHTML = `
    <span class="rgb-value">RGB(${avgRGB.r}, ${avgRGB.g}, ${avgRGB.b})</span>
    <span class="wavelength-value">${wavelength} nm</span>
  `;
}

function checkReady() {
    if (beforeData && afterData) {
        analyzeBtn.disabled = false;
        analyzeBtn.classList.add('ready');
    } else {
        analyzeBtn.disabled = true;
        analyzeBtn.classList.remove('ready');
    }
}

function runAnalysis() {
    const beforeWL = beforeData.wavelength;
    const afterWL = afterData.wavelength;
    const deltaLambda = afterWL - beforeWL;
    const concentration = wavelengthShiftToConcentration(deltaLambda);
    const risk = getEPARiskLevel(concentration);

    resultsSection.style.display = 'block';
    resultsSection.classList.add('visible');

    document.getElementById('before-wl').textContent = `${beforeWL} nm`;
    document.getElementById('after-wl').textContent = `${afterWL} nm`;
    document.getElementById('delta-wl').textContent = `${deltaLambda >= 0 ? '+' : ''}${deltaLambda.toFixed(1)} nm`;

    const concEl = document.getElementById('concentration-value');
    concEl.textContent = concentration.toFixed(2);
    concEl.style.color = risk.color;

    const riskBadge = document.getElementById('risk-badge');
    riskBadge.textContent = risk.label;
    riskBadge.className = `risk-badge risk-${risk.level}`;

    document.getElementById('risk-description').textContent = risk.description;

    document.getElementById('result-before-swatch').style.backgroundColor =
        `rgb(${beforeData.avgRGB.r}, ${beforeData.avgRGB.g}, ${beforeData.avgRGB.b})`;
    document.getElementById('result-after-swatch').style.backgroundColor =
        `rgb(${afterData.avgRGB.r}, ${afterData.avgRGB.g}, ${afterData.avgRGB.b})`;

    drawCalibrationChart(concentration, deltaLambda);
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function drawCalibrationChart(measuredConc, measuredDelta) {
    const canvas = document.getElementById('cal-chart');
    const ctx = canvas.getContext('2d');

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = 250 * dpr;
    canvas.style.width = rect.width + 'px';
    canvas.style.height = '250px';
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = 250;
    const pad = { top: 30, right: 30, bottom: 45, left: 60 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.clearRect(0, 0, W, H);

    const xMin = 0, xMax = 10;
    const yMin = 520, yMax = 534;
    function toX(conc) { return pad.left + (conc - xMin) / (xMax - xMin) * plotW; }
    function toY(wl) { return pad.top + plotH - (wl - yMin) / (yMax - yMin) * plotH; }

    // grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    for (let c = 0; c <= 10; c += 2) {
        ctx.beginPath(); ctx.moveTo(toX(c), pad.top); ctx.lineTo(toX(c), pad.top + plotH); ctx.stroke();
    }
    for (let w = 520; w <= 534; w += 2) {
        ctx.beginPath(); ctx.moveTo(pad.left, toY(w)); ctx.lineTo(pad.left + plotW, toY(w)); ctx.stroke();
    }

    // axes
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    // axis labels
    ctx.fillStyle = 'rgba(255, 255, 255, 0.6)';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    for (let c = 0; c <= 10; c += 2) ctx.fillText(`${c}`, toX(c), pad.top + plotH + 18);
    ctx.fillText('Concentration (nM)', W / 2, H - 5);

    ctx.textAlign = 'right';
    for (let w = 520; w <= 534; w += 2) ctx.fillText(`${w}`, pad.left - 8, toY(w) + 4);
    ctx.save();
    ctx.translate(14, H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('Peak λ (nm)', 0, 0);
    ctx.restore();

    // linear fit line
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.5)';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(xMin), toY(concentrationToWavelength(xMin)));
    ctx.lineTo(toX(xMax), toY(concentrationToWavelength(xMax)));
    ctx.stroke();
    ctx.setLineDash([]);

    // calibration data points
    ctx.fillStyle = '#f59e0b';
    for (const pt of CALIBRATION_DATA) {
        ctx.beginPath();
        ctx.arc(toX(pt.concentration), toY(pt.peakWavelength), 5, 0, Math.PI * 2);
        ctx.fill();
    }

    // EPA threshold line
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.6)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    const epaX = toX(5);
    ctx.beginPath(); ctx.moveTo(epaX, pad.top); ctx.lineTo(epaX, pad.top + plotH); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(239, 68, 68, 0.7)';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('EPA limit', epaX + 4, pad.top + 12);

    // measured point
    if (measuredConc >= xMin && measuredConc <= xMax) {
        const mx = toX(measuredConc);
        const my = toY(BASELINE_WAVELENGTH + measuredDelta);

        // glow effect
        const gradient = ctx.createRadialGradient(mx, my, 0, mx, my, 16);
        gradient.addColorStop(0, 'rgba(34, 197, 94, 0.4)');
        gradient.addColorStop(1, 'rgba(34, 197, 94, 0)');
        ctx.fillStyle = gradient;
        ctx.beginPath(); ctx.arc(mx, my, 16, 0, Math.PI * 2); ctx.fill();

        ctx.fillStyle = '#22c55e';
        ctx.beginPath(); ctx.arc(mx, my, 6, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = '#22c55e';
        ctx.font = 'bold 11px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`Your reading`, mx, my - 14);
    }
}

// resize handling
let resizeTimeout;
window.addEventListener('resize', () => {
    clearTimeout(resizeTimeout);
    resizeTimeout = setTimeout(() => {
        if (beforeData || beforeCrop.image) beforeCrop._fitImage(), beforeCrop._draw();
        if (afterData || afterCrop.image) afterCrop._fitImage(), afterCrop._draw();
    }, 200);
});
