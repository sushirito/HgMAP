/*
 * Color processing: wavelength <-> RGB conversion for visible light.
 *
 * Implements Dan Bruton's piecewise linear wavelength-to-RGB approximation
 * (380-780nm) with gamma correction.
 * Source: http://www.midnightkite.com/color.html
 *
 * Also has a brute-force reverse lookup (rgbToDominantWavelength) that scans
 * wavelengths in 0.1nm steps to find the closest RGB match, and
 * extractAverageRGB for computing mean color from an ImageData.
 */


function wavelengthToRGB(wl) {
    let r = 0, g = 0, b = 0;

    // piecewise linear RGB mapping across visible spectrum
    if (wl >= 380 && wl < 440) {
        r = -(wl - 440) / (440 - 380);
        b = 1;
    } else if (wl >= 440 && wl < 490) {
        g = (wl - 440) / (490 - 440);
        b = 1;
    } else if (wl >= 490 && wl < 510) {
        g = 1;
        b = -(wl - 510) / (510 - 490);
    } else if (wl >= 510 && wl < 580) {
        r = (wl - 510) / (580 - 510);
        g = 1;
    } else if (wl >= 580 && wl < 645) {
        r = 1;
        g = -(wl - 645) / (645 - 580);
    } else if (wl >= 645 && wl <= 780) {
        r = 1;
    }

    // intensity falloff at edges of visible spectrum
    let factor = 0;
    if (wl >= 380 && wl < 420) {
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380);
    } else if (wl >= 420 && wl < 701) {
        factor = 1;
    } else if (wl >= 701 && wl <= 780) {
        factor = 0.3 + 0.7 * (780 - wl) / (780 - 700);
    }

    const gamma = 0.8;
    return {
        r: Math.round(255 * Math.pow(Math.max(0, r * factor), gamma)),
        g: Math.round(255 * Math.pow(Math.max(0, g * factor), gamma)),
        b: Math.round(255 * Math.pow(Math.max(0, b * factor), gamma)),
    };
}

// returns [R, G, B] array for chart code compatibility
function wavelengthToRGBArray(wl) {
    const c = wavelengthToRGB(wl);
    return [c.r, c.g, c.b];
}


// core functions

function extractAverageRGB(imageData) {
    const data = imageData.data;
    let rSum = 0, gSum = 0, bSum = 0, count = 0;

    for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] === 0) continue; // skip transparent
        rSum += data[i];
        gSum += data[i + 1];
        bSum += data[i + 2];
        count++;
    }

    if (count === 0) return { r: 0, g: 0, b: 0 };
    return {
        r: Math.round(rSum / count),
        g: Math.round(gSum / count),
        b: Math.round(bSum / count),
    };
}

// brute-force search: find wavelength whose Bruton RGB is closest to measured color
function rgbToDominantWavelength(r, g, b) {
    let bestWL = 550;
    let bestDist = Infinity;

    // 0.1nm steps across visible range
    for (let wl = 400; wl <= 700; wl += 0.1) {
        const ref = wavelengthToRGB(wl);
        const dist = Math.sqrt(
            (r - ref.r) ** 2 +
            (g - ref.g) ** 2 +
            (b - ref.b) ** 2
        );
        if (dist < bestDist) {
            bestDist = dist;
            bestWL = wl;
        }
    }

    return {
        wavelength: Math.round(bestWL * 10) / 10,
        distance: bestDist,
    };
}

function wavelengthToCSS(wavelength) {
    const c = wavelengthToRGB(wavelength);
    return `rgb(${c.r}, ${c.g}, ${c.b})`;
}

export {
    extractAverageRGB,
    rgbToDominantWavelength,
    wavelengthToRGBArray as wavelengthToRGB,
    wavelengthToCSS,
};
