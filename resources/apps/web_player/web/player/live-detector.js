// Streaming subset of lumi_r2/vdcoreps/{photometry,config,temporal}. Canvas pixels are sRGB.
// Measure on a small grid, then scale the opacity mask back over the same captured frame.
export const columns = 20, rows = 12;
const tile = 8;
export const width = columns * tile, height = rows * tile;
const count = width * height;
export const linear = Float32Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

class Channel {
  events = [];
  direction = 0;
  last = -Infinity;

  update(time, positive, negative) {
    while (this.events.length && time - this.events[0] > 1000.05) this.events.shift();
    if (!this.events.length) this.direction = 0;
    const up = positive > count * 0.25 && this.direction !== 1;
    const down = negative > count * 0.25 && this.direction !== -1;
    if (!up && !down) return false;
    this.direction = up && (!down || positive >= negative) ? 1 : -1;
    this.events.push(time);
    this.last = time;
    return true;
  }
}

function sample() {
  return { time: -Infinity, y: new Float32Array(count), u: new Float32Array(count),
    v: new Float32Array(count), red: new Uint8Array(count) };
}

export class LiveDetector {
  light = new Channel();
  red = new Channel();
  frames = [sample(), sample(), sample()];
  changes = new Uint8Array(columns * rows);
  magnitude = new Float32Array(columns * rows);
  risk = new Float32Array(columns * rows);
  opacity = new Float32Array(columns * rows);
  holdUntil = new Float64Array(columns * rows);
  lastTime = -Infinity;

  analyze(rgba, time) {
    const current = this.frames.pop();
    const previous = this.frames[0];
    const older = this.frames[1];
    // At 30 Hz, the second reference also catches two-frame ramps.
    const elapsed = time - this.lastTime;
    if (elapsed > 1000 || elapsed < 0) {
      this.red = new Channel();
      this.light = new Channel();
      this.holdUntil.fill(0);
      this.opacity.fill(0);
      this.risk.fill(0);
      older.time = previous.time = -Infinity;
    }
    const ramp = time - older.time <= 66.8;
    this.changes.fill(0);
    this.magnitude.fill(0);
    let up = 0, down = 0, toRed = 0, fromRed = 0;
    for (let p = 0; p < count; p++) {
      const r = linear[rgba[4 * p]], g = linear[rgba[4 * p + 1]], b = linear[rgba[4 * p + 2]];
      const y = current.y[p] = 200 * (0.2126 * r + 0.7152 * g + 0.0722 * b);
      const x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
      const xyzY = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
      const z = 0.0193339 * r + 0.119192 * g + 0.9503041 * b;
      const d = x + 15 * xyzY + 3 * z;
      const u = current.u[p] = d > 1e-4 ? 4 * x / d : 0.1978;
      const v = current.v[p] = d > 1e-4 ? 9 * xyzY / d : 0.4683;
      const red = current.red[p] = r >= 0.8 * (r + g + b) && r - g - b >= 0.0625;
      if (previous.time === -Infinity) continue;
      const lumRef = ramp && older.time >= this.light.last &&
        Math.abs(y - older.y[p]) > Math.abs(y - previous.y[p]) ? older : previous;
      const base = lumRef.y[p], delta = Math.abs(y - base);
      const changed = Math.min(y, base) < 160 ? delta >= 20 : delta * 17 > y + base;
      const colorRef = ramp && older.time >= this.red.last &&
        Math.abs(u - older.u[p]) > Math.abs(u - previous.u[p]) ? older : previous;
      const du = u - colorRef.u[p], dv = v - colorRef.v[p];
      const chromatic = (red || colorRef.red[p]) && du * du + dv * dv > 0.04;
      if (changed) y > base ? up++ : down++;
      if (chromatic) du > 0 ? toRed++ : fromRed++;
      if (changed || chromatic) {
        const index = Math.floor(p / (width * tile)) * columns + Math.floor((p % width) / tile);
        this.changes[index]++;
        this.magnitude[index] += Math.min(1, Math.max(delta / 200, chromatic ? Math.hypot(du, dv) / 0.45 : 0));
      }
    }
    current.time = this.lastTime = time;
    this.frames.unshift(current);
    const lightChange = this.light.update(time, up, down);
    const redChange = this.red.update(time, toRed, fromRed);
    const lightFlash = this.light.events.length >= 7;
    const redFlash = this.red.events.length >= 7;
    const impact = Math.min(1, Math.max(up, down, toRed, fromRed) / (0.65 * count));
    const events = Math.max(this.light.events.length, this.red.events.length);
    const frequency = Math.min(1, events / 7);
    let active = false;
    for (let i = 0; i < this.opacity.length; i++) {
      if ((lightChange || redChange) && this.changes[i] >= tile * tile / 8) {
        const amplitude = this.magnitude[i] / this.changes[i];
        const risk = 0.50 * amplitude + 0.30 * frequency + 0.20 * impact;
        // Limit large swings in linear light, then convert to an sRGB overlay.
        // A single cut gets a milder response than repeated reversals.
        const keep = Math.min(1, 0.085 / Math.max(0.1, amplitude));
        const limit = 1 - (1.055 * keep ** (1 / 2.4) - 0.055);
        const attack = events === 1 ? 0.45 : events === 2 ? 0.82 : 1;
        const strength = Math.min(0.82, (Math.max(limit, redChange ? 0.68 : 0) + 0.065 * risk) * attack);
        this.opacity[i] = Math.max(this.opacity[i], strength);
        this.risk[i] = Math.max(this.risk[i], risk);
        this.holdUntil[i] = time + 100 + 300 * frequency;
      } else if (time > this.holdUntil[i]) {
        const release = Math.max(0, Math.min(elapsed, 66)) / 600;
        this.opacity[i] = Math.max(0, this.opacity[i] - release);
        this.risk[i] = this.opacity[i] ? Math.max(0, this.risk[i] - release) : 0;
      }
      if (this.opacity[i] > 0) active = true;
    }
    // Act on the first large chromatic transition, even before confirmation.
    const redAmount = Math.max(0, Math.min(1, (650 - (time - this.red.last)) / 300));
    // Two isolated cuts are common. Start contrast compression on a rapid train
    // of reversals or a confirmed flash, independently of chroma reduction.
    const burst = lightFlash || (time - this.light.last <= 220 &&
      this.light.last - this.light.events.at(-3) <= 360);
    return { active, burst, lightFlash, redFlash, redAmount, lightEvents: this.light.events.length, opacity: this.opacity, risk: this.risk, events };
  }
}
