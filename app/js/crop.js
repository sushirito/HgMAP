/*
 * Interactive image cropping tool built on HTML5 Canvas.
 *
 * Lets the user drag a rectangle over an uploaded image to select a region of
 * interest (the sensor strip area). Uses pointer events for cross-device support
 * (mouse + touch). When the user confirms their selection, we extract the pixel
 * data from the original full-resolution image (not the scaled canvas display)
 * using an offscreen canvas, then pass the ImageData to a callback.
 *
 * Visual feedback includes a darkened overlay outside the selection, a dashed
 * border (turns solid green once confirmed), and corner handles for clarity.
 */

export class CropTool {
    constructor(canvas, confirmBtn, onConfirm) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d', { willReadFrequently: true });
        this.confirmBtn = confirmBtn;
        this.onConfirm = onConfirm;

        this.image = null;
        this.scale = 1;
        this.offsetX = 0;
        this.offsetY = 0;

        this.selection = null;
        this.isDragging = false;
        this.startX = 0;
        this.startY = 0;
        this.confirmed = false;

        this._bindEvents();
    }

    loadFile(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = (e) => {
                const img = new Image();
                img.onload = () => {
                    this.image = img;
                    this.confirmed = false;
                    this.selection = null;
                    this.confirmBtn.disabled = true;
                    this.confirmBtn.classList.remove('confirmed');
                    this._fitImage();
                    this._draw();
                    resolve();
                };
                img.onerror = reject;
                img.src = e.target.result;
            };
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });
    }

    _fitImage() {
        if (!this.image) return;
        const containerWidth = this.canvas.parentElement.clientWidth;
        const maxH = 400;
        const imgAspect = this.image.width / this.image.height;
        let drawW = containerWidth;
        let drawH = drawW / imgAspect;

        if (drawH > maxH) {
            drawH = maxH;
            drawW = drawH * imgAspect;
        }

        this.canvas.width = drawW;
        this.canvas.height = drawH;
        this.scale = drawW / this.image.width;
        this.offsetX = 0;
        this.offsetY = 0;
    }

    _bindEvents() {
        this.canvas.addEventListener('pointerdown', (e) => this._onPointerDown(e));
        this.canvas.addEventListener('pointermove', (e) => this._onPointerMove(e));
        this.canvas.addEventListener('pointerup', (e) => this._onPointerUp(e));
        this.canvas.addEventListener('pointerleave', (e) => this._onPointerUp(e));
        this.confirmBtn.addEventListener('click', () => this._onConfirm());
    }

    _getCanvasCoords(e) {
        const rect = this.canvas.getBoundingClientRect();
        return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    }

    _onPointerDown(e) {
        if (this.confirmed || !this.image) return;
        e.preventDefault();
        this.canvas.setPointerCapture(e.pointerId);
        const { x, y } = this._getCanvasCoords(e);
        this.isDragging = true;
        this.startX = x;
        this.startY = y;
        this.selection = null;
    }

    _onPointerMove(e) {
        if (!this.isDragging) return;
        e.preventDefault();
        const { x, y } = this._getCanvasCoords(e);
        this.selection = {
            x: Math.min(this.startX, x),
            y: Math.min(this.startY, y),
            w: Math.abs(x - this.startX),
            h: Math.abs(y - this.startY),
        };
        this._draw();
    }

    _onPointerUp(e) {
        if (!this.isDragging) return;
        this.isDragging = false;
        if (this.selection && this.selection.w > 5 && this.selection.h > 5) {
            this.confirmBtn.disabled = false;
        } else {
            this.selection = null;
            this.confirmBtn.disabled = true;
        }
        this._draw();
    }

    _onConfirm() {
        if (!this.selection || !this.image) return;
        this.confirmed = true;
        this.confirmBtn.classList.add('confirmed');
        this.confirmBtn.textContent = '✓ Selected';
        this.confirmBtn.disabled = true;

        // extract pixels from the original image at selection region
        const sel = this.selection;
        const imgX = Math.round(sel.x / this.scale);
        const imgY = Math.round(sel.y / this.scale);
        const imgW = Math.round(sel.w / this.scale);
        const imgH = Math.round(sel.h / this.scale);

        const offscreen = document.createElement('canvas');
        offscreen.width = imgW;
        offscreen.height = imgH;
        const offCtx = offscreen.getContext('2d', { willReadFrequently: true });
        offCtx.drawImage(this.image, imgX, imgY, imgW, imgH, 0, 0, imgW, imgH);
        const imageData = offCtx.getImageData(0, 0, imgW, imgH);

        this._draw();
        if (this.onConfirm) this.onConfirm(imageData);
    }

    _draw() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        if (!this.image) {
            ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
            ctx.fillRect(0, 0, w, h);
            ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
            ctx.font = '16px Inter, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('Upload an image to begin', w / 2, h / 2);
            return;
        }

        ctx.drawImage(this.image, 0, 0, w, h);

        if (this.selection) {
            const sel = this.selection;

            // darken outside selection
            ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
            ctx.fillRect(0, 0, w, sel.y);
            ctx.fillRect(0, sel.y + sel.h, w, h - sel.y - sel.h);
            ctx.fillRect(0, sel.y, sel.x, sel.h);
            ctx.fillRect(sel.x + sel.w, sel.y, w - sel.x - sel.w, sel.h);

            // selection border
            ctx.strokeStyle = this.confirmed ? '#22c55e' : '#f59e0b';
            ctx.lineWidth = 2;
            ctx.setLineDash(this.confirmed ? [] : [6, 3]);
            ctx.strokeRect(sel.x, sel.y, sel.w, sel.h);
            ctx.setLineDash([]);

            // corner handles
            if (!this.confirmed) {
                const hs = 8;
                ctx.fillStyle = '#f59e0b';
                for (const [cx, cy] of [
                    [sel.x, sel.y], [sel.x + sel.w, sel.y],
                    [sel.x, sel.y + sel.h], [sel.x + sel.w, sel.y + sel.h],
                ]) {
                    ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
                }
            }
        }
    }

    reset() {
        this.confirmed = false;
        this.selection = null;
        this.confirmBtn.disabled = true;
        this.confirmBtn.classList.remove('confirmed');
        this.confirmBtn.textContent = 'Confirm Selection';
        this._draw();
    }

    isConfirmed() {
        return this.confirmed;
    }
}
