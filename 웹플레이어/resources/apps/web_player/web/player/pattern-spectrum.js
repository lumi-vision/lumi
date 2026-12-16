// Local 2-D STFT for the R2 live detector. Two sampling pitches share one radix-2 plan.
const size = 32;
const length = size * size;
const tau = 2 * Math.PI;
const hann = Float32Array.from({ length: size }, (_, i) => (1 - Math.cos(tau * i / (size - 1))) / 2);
const norm = length * hann.reduce((s, v) => s + v * v, 0) ** 2;
const cos = Float32Array.from(hann, (_, i) => Math.cos(tau * i / size));
const sin = Float32Array.from(hann, (_, i) => -Math.sin(tau * i / size));
const reverse = Uint8Array.from(hann, (_, i) => {
  let v = 0;
  for (let bit = 1; bit < size; bit *= 2) {
    v = 2 * v + (i & 1);
    i >>= 1;
  }
  return v;
});

// Window coefficients do not depend on the tile or the frame.
const energyWindow = Float64Array.from({ length }, (_, i) =>
  (hann[Math.floor(i / size)] * hann[i % size]) ** 2);

function transform(real, imag, start, step) {
  // The input is already in bit-reversed order along both axes.
  // The first two stages only need additions and a quarter turn (-i).
  // Keep the intermediate rounding of the Float32 working buffers.
  for (let block = 0; block < size; block += 4) {
    const a = start + block * step, b = a + step, c = b + step, d = c + step;
    const ar = Math.fround(real[a] + real[b]), ai = Math.fround(imag[a] + imag[b]);
    const br = Math.fround(real[a] - real[b]), bi = Math.fround(imag[a] - imag[b]);
    const cr = Math.fround(real[c] + real[d]), ci = Math.fround(imag[c] + imag[d]);
    const dr = Math.fround(real[c] - real[d]), di = Math.fround(imag[c] - imag[d]);
    real[a] = ar + cr; imag[a] = ai + ci;
    real[b] = br + di; imag[b] = bi - dr;
    real[c] = ar - cr; imag[c] = ai - ci;
    real[d] = br - di; imag[d] = bi + dr;
  }
  for (let half = 4; half < size; half *= 2) {
    const stride = size / (2 * half);
    for (let block = 0; block < size; block += half * 2) {
      for (let j = 0; j < half; j++) {
        const a = start + (block + j) * step, b = a + half * step;
        const c = cos[j * stride], s = sin[j * stride];
        const r = c * real[b] - s * imag[b], i = c * imag[b] + s * real[b];
        real[b] = real[a] - r;
        imag[b] = imag[a] - i;
        real[a] += r;
        imag[a] += i;
      }
    }
  }
}

function contrast(low, high) {
  return low < 160 ? high - low >= 20 : 17 * (high - low) > high + low;
}

// R2 laptop profile, 15.6 inches at 56 cm. Frequencies are cycles per visual degree.
export class PatternSpectrum {
  real = new Float32Array(length);
  imag = new Float32Array(length);
  power = new Float32Array(length);
  frequency = new Float32Array(length);
  inBand = new Uint8Array(length);

  constructor(width, height, aspect, coarse) {
    const diagonal = 15.6 * 2.54;
    const fov = (part) => 360 / Math.PI * Math.atan(part * diagonal / (112 * Math.hypot(aspect, 1)));
    const ppd = (width / fov(aspect) + width / aspect / fov(1)) / 2;
    const patch = coarse ? Math.min(96, Math.max(48, Math.round(4.5 * ppd) & ~1)) : 32;
    this.coarse = coarse;
    // Sample a 4.5-degree window at the coarse scale, preserving its angular size.
    this.width = Math.round(width * size / patch);
    this.height = coarse ? Math.max(size, Math.min(height, Math.round(this.width / aspect))) : height;
    this.fx = this.width / fov(aspect) / size;
    this.fy = this.height / fov(1) / size;
    const step = (this.fx + this.fy) / 2;
    this.tolerance = 0.35 * step;
    this.regions = new Map();
    for (let i = 1; i < length; i++) {
      const x = i % size, y = Math.floor(i / size);
      const f = Math.hypot(Math.min(x, size - x) * this.fx, Math.min(y, size - y) * this.fy);
      this.frequency[i] = f;
      this.inBand[i] = f >= (coarse ? 1 : 2.8) - this.tolerance && f <= (coarse ? 4.4 : 10) + this.tolerance;
    }
  }

  // Cache R2's peak neighbourhoods. Include harmonics and perpendicular grid peaks.
  region(index) {
    if (this.regions.has(index)) return this.regions.get(index);
    const px = index % size, py = Math.round((index - px) / size) > 16 ? (index - px) / size - size : (index - px) / size;
    const u = px * this.fx, v = py * this.fy;
    const f = this.frequency[index], step = (this.fx + this.fy) / 2;
    const signal = [], twin = [], sub = [], fundamental = [];
    for (let i = 1; i < length; i++) {
      const x = ((i % size + 16) % size - 16) * this.fx;
      const y = ((Math.floor(i / size) + 16) % size - 16) * this.fy;
      const dot = Math.abs(x * u + y * v);
      const d = this.frequency[i];
      const main = d * d + f * f - 2 * dot <= (1.65 * step) ** 2;
      if (!main && d >= 0.35 * f && d <= 0.72 * f && dot >= 0.927 * d * f) sub.push(i);
      if (main) fundamental.push(i);
      const n = Math.max(2, Math.min(5, Math.round(dot / (f * f))));
      if (main || d * d + n * n * f * f - 2 * n * dot <= (1.85 * step) ** 2) signal.push(i);
      else if (this.inBand[i] && d * d + f * f - 2 * Math.abs(x * v - y * u) <= (2 * step) ** 2) twin.push(i);
    }
    const region = { px, py, signal, twin, sub, fundamental };
    this.regions.set(index, region);
    return region;
  }

  inspect(lum, offset, width) {
    const { real, imag, power, inBand, frequency } = this;
    let low = Infinity, high = 0, sum = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const l = lum[offset + y * width + x];
        low = Math.min(low, l);
        high = Math.max(high, l);
        sum += l * energyWindow[y * size + x];
      }
    }
    this.contrastOK = contrast(low, high);
    if (!this.contrastOK) return null;
    const mean = sum * length / norm;
    this.high = high;
    this.low = low;
    this.mean = mean;
    imag.fill(0);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        real[reverse[y] * size + reverse[x]] = (lum[offset + y * width + x] - mean) * hann[y] * hann[x];
      }
    }
    for (let i = 0; i < size; i++) transform(real, imag, i * size, 1);
    // Real input has conjugate symmetry. Only nonnegative horizontal
    // frequencies can be peaks, but both halves contribute to the energy.
    for (let i = 0; i <= size / 2; i++) transform(real, imag, i, size);

    let peak = 0, index = 0, total = 0, band = 0, edge = 0;
    for (let y = 0; y < size; y++) {
      const row = y * size;
      const mirror = ((size - y) % size) * size;
      for (let x = y === 0 ? 1 : 0; x <= size / 2; x++) {
        const i = row + x;
        const e = power[i] = (real[i] ** 2 + imag[i] ** 2) / norm;
        if (x && x !== size / 2) power[mirror + size - x] = e;
        if (inBand[i] && e > peak) {
          peak = e;
          index = i;
        }
        if (this.coarse && frequency[i] >= 0.35 && frequency[i] < 1 - this.tolerance && e > power[edge]) edge = i;
      }
    }
    for (let i = 1; i < length; i++) {
      total += power[i];
      if (frequency[i] >= 1 - this.tolerance && frequency[i] <= 10 + this.tolerance) band += power[i];
    }
    // Wide spokes cannot displace a valid core peak.
    return this.score(index, total, band, false) || (edge ? this.score(edge, total, total, true) : null);
  }

  score(index, total, band, wedge) {
    const { power, real, imag } = this;
    const peak = power[index];
    if (peak < 1e-4 || peak < 0.008 * total) return null;
    const { px, py, signal, twin, sub, fundamental } = this.region(index);
    let sum = 0, max = 0;
    for (const i of sub) {
      sum += power[i];
      max = Math.max(max, power[i]);
    }
    if (peak * sub.length < 1.6 * sum || peak < 0.85 * max) return null;
    let energy = 0, inRange = 0, fund = 0;
    for (const i of fundamental) fund += power[i];
    for (const i of signal) {
      energy += power[i];
      if (wedge || (this.frequency[i] >= 1 - this.tolerance && this.frequency[i] <= 10 + this.tolerance)) inRange += power[i];
    }
    if (twin.some(i => power[i] >= 0.35 * peak)) {
      for (const i of twin) {
        energy += power[i];
        inRange += power[i];
      }
    }
    if (energy < (wedge ? 0.32 : 0.22) * total || inRange < (wedge ? 0.38 : 0.30) * band) return null;
    const amp = Math.min(Math.sqrt(Math.max(2 * fund, energy)), (this.high - this.low) / 2);
    if (!contrast(Math.max(this.low, this.mean - amp), Math.min(this.high, this.mean + amp))) return null;
    return { px, py, wedge, angle: Math.atan2(py * this.fy, px * this.fx), phase: Math.atan2(imag[index], real[index]),
      score: energy / total, range: this.high - this.low };
  }
}
