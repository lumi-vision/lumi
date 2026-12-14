import { columns, rows } from "./live-detector.js";

const cells = columns * rows;
const encode = y => 255 * (y <= 0.0031308 ? 12.92 * y : 1.055 * y ** (1 / 2.4) - 0.055);

// Use local luminance, never previous image pixels, as the contrast reference.
// Repeated patterned flashes need a stable low-frequency field as well as peak reduction.
export class AdaptiveMask {
  mean = new Float32Array(cells);
  previous = new Float32Array(cells);
  center = new Float32Array(cells);
  blend = new Float32Array(cells);
  last = -Infinity;

  apply(flash, pattern, pixels, time) {
    const elapsed = time - this.last;
    const reset = elapsed > 250 || elapsed <= 0;
    this.last = time;
    for (let i = 0; i < cells; i++) {
      const x = i % columns, y = Math.floor(i / columns);
      let sum = 0, count = 0;
      for (let row = Math.max(0, y - 2); row <= Math.min(rows - 1, y + 2); row++) {
        for (let col = Math.max(0, x - 2); col <= Math.min(columns - 1, x + 2); col++) {
          sum += pattern.energy[row * columns + col];
          count++;
        }
      }
      this.mean[i] = sum / count;
    }

    // Smooth longer for fine, flickering textures. Follow scene changes faster
    // elsewhere so a bright scene does not leave a bright field on a dark cut.
    const follow = Math.min(0.40, 1 - Math.exp(-Math.max(0, elapsed) / 125));
    let active = false;
    for (let i = 0; i < cells; i++) {
      const risk = flash.risk?.[i] || 0;
      const dim = flash.opacity[i];
      const level = this.mean[i];
      const previous = reset ? level : this.previous[i];
      this.previous[i] = level;
      if (reset) this.blend[i] = 0;
      const repeated = dim > 0 && (flash.burst ?? flash.events >= 3);
      const red = flash.redAmount > 0 || flash.redFlash;
      const textured = pattern.contrast[i] >= 20 && pattern.previous[i]?.score >= 0.22;
      // A black overlay on an already darkening high-contrast pattern would
      // amplify the first downward step before the next reversal arrives.
      const falling = flash.events === 1 && !reset && dim > 0 && previous - level > 0.2 && pattern.mask[i];
      const compress = (repeated && (risk > 0.22 || red)) || (falling && textured);
      if (compress) {
        const middle = (level + previous) / 2;
        const weight = this.blend[i] ? (textured && !red ? Math.min(0.15, elapsed / 550) : follow) : 1;
        this.center[i] += weight * (middle - this.center[i]);
        this.blend[i] = Math.min(1, dim / 0.22);
      } else if (dim === 0) {
        this.blend[i] = 0;
      } else if (!repeated || !flash.lightFlash) {
        this.blend[i] = Math.max(0, this.blend[i] - elapsed / 400);
      }
      const mix = this.blend[i];
      const target = Math.min(1, this.center[i]);
      const detail = Math.min(0.45, (0.100 - 0.018 * risk) / (0.55 + 1.15 * Math.sqrt(target)));
      // Leave the original brightness alone for color-only transitions.
      const local = repeated && (!red || flash.lightEvents) ? dim : 0;
      const alpha = local * (1 - mix) + (1 - detail) * mix;
      const patternAlpha = pattern.opacity[i];
      const finalAlpha = Math.max(alpha, patternAlpha);
      const grey = alpha >= patternAlpha
        ? encode(mix * target + (1 - mix) * level)
        : encode(level);
      const k = i * 4;
      pixels[k] = pixels[k + 1] = pixels[k + 2] = Math.round(grey);
      pixels[k + 3] = Math.round(255 * finalAlpha);
      active ||= finalAlpha > 0;
    }
    return active;
  }
}
