import { linear } from "./live-detector.js";

// R2's red_chroma correction. Mix saturated red toward its own luminance in
// linear RGB, so changing saturation alone does not lower the brightness.
const encode = Uint8Array.from({ length: 4096 }, (_, i) => {
  const y = i / 4095;
  return Math.round(255 * (y <= 0.0031308 ? 12.92 * y : 1.055 * y ** (1 / 2.4) - 0.055));
});

export function reduceRed(pixels, amount, strong) {
  const low = strong ? 0.48 : 0.58;
  const high = strong ? 0.70 : 0.76;
  for (let i = 0; i < pixels.length; i += 4) {
    const r = linear[pixels[i]], g = linear[pixels[i + 1]], b = linear[pixels[i + 2]];
    const total = r + g + b;
    if (r <= low * total) continue;
    const mix = amount * Math.min(1, (r / total - low) / (high - low));
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    pixels[i] = encode[Math.round((r + mix * (y - r)) * 4095)];
    pixels[i + 1] = encode[Math.round((g + mix * (y - g)) * 4095)];
    pixels[i + 2] = encode[Math.round((b + mix * (y - b)) * 4095)];
  }
}
