import { columns, rows, linear } from "./live-detector.js";
import { PatternSpectrum } from "./pattern-spectrum.js";

import { wideStripes } from "./wide-stripes.js";

const tile = 32;
export const patternWidth = columns * tile;
export const patternHeight = rows * tile;
const cells = columns * rows;
const minPairs = 6;
const persistence = 500;
const motionGap = 140;

function hasMotion(now, before, elapsed) {
  if (!before || !now || elapsed <= 0 || before.pitch !== now.pitch) return false;
  const da = Math.abs(now.angle - before.angle);
  const rotation = Math.min(da, Math.PI - da) * 180 / Math.PI;
  if (rotation * 1000 >= 15 * elapsed) return true;
  if (now.px !== before.px || now.py !== before.py) return false;
  const dp = Math.abs(now.phase - before.phase);
  return Math.min(dp, 2 * Math.PI - dp) * 1000 >= Math.PI * elapsed; // 0.5 Hz
}

// Count pairs within each connected region, not across disconnected patches.
function validRegions(hits) {
  const visited = new Uint8Array(cells);
  const mask = new Uint8Array(cells);
  for (let start = 0; start < cells; start++) {
    if (!hits[start] || visited[start]) continue;
    const queue = [start];
    visited[start] = 1;
    let left = columns, right = 0, top = rows, bottom = 0;
    const pairs = [];
    for (const i of queue) {
      const x = i % columns, y = Math.floor(i / columns);
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
      for (const j of [i - columns - 1, i - columns, i - columns + 1, i + columns - 1, i + columns, i + columns + 1, i - 1, i + 1]) {
        if (!hits[j] || visited[j] || Math.abs(x - j % columns) > 1) continue;
        visited[j] = 1;
        queue.push(j);
      }
    }
    // Wider outer spokes only count when attached to a multi-directional core.
    let seeds = 0, cos2 = 0, sin2 = 0;
    for (const i of queue) {
      const hit = hits[i];
      if (!hit.wedge) seeds++;
      cos2 += Math.cos(2 * hit.angle);
      sin2 += Math.sin(2 * hit.angle);
    }
    if (!seeds) continue;
    const coherence = Math.hypot(cos2, sin2) / queue.length;
    // R2 expands a small core through connected, differently oriented spokes.
    // Require direction diversity to keep wide parallel bands out.
    // At the smaller live sampling scale a single central tile can span several
    // R2 seeds. Only accept sparse cores with broad, multi-directional support.
    const sparse = queue.length > 0.35 * cells && coherence < 0.45;
    const radial = sparse || (seeds >= 4 && ((seeds >= 12 && coherence < 0.92)
      || (queue.length - seeds >= 12 && coherence < 0.72)));
    for (const i of queue) {
      if (hits[i].wedge && !radial) continue;
      const { px, py, pitch } = hits[i];
      pairs.push((Math.abs(px) * (right - left + 1) + Math.abs(py) * (bottom - top + 1)) / pitch);
    }
    pairs.sort((a, b) => a - b);
    if (pairs[Math.floor(pairs.length / 2)] >= minPairs) {
      for (const i of queue) if (radial || !hits[i].wedge) mask[i] = 1;
    }
  }
  return mask;
}

export class LivePatternDetector {
  luminance = new Float32Array(patternWidth * patternHeight);

  opacity = new Float32Array(cells);
  energy = new Float32Array(cells);
  contrast = new Float32Array(cells);
  last = -Infinity;
  since = null;
  lastMotion = -Infinity;
  broad = new Uint8Array(cells);
  broadSince = null;
  previous = [];
  mask = new Uint8Array(cells);
  label = "";
  active = false;

  constructor(aspect) {
    this.coarse = new PatternSpectrum(patternWidth, patternHeight, aspect, true);
    this.reduced = new Float32Array(this.coarse.width * this.coarse.height);
    this.fine = new PatternSpectrum(patternWidth, patternHeight, aspect, false);
  }

  // At a 30 fps capture rate, skipping every second frame aliases alternating patterns.
  due(time) {
    return time < this.last || time - this.last >= 23;
  }

  analyze(rgba, time) {
    const elapsed = time - this.last;
    this.last = time;
    const { luminance } = this;
    this.energy.fill(0);
    const change = new Uint16Array(cells);
    let unchanged = this.previous.length !== 0;
    for (let i = 0; i < luminance.length; i++) {
      const previous = luminance[i];
      luminance[i] = 200 * (0.2126 * linear[rgba[4 * i]] + 0.7152 * linear[rgba[4 * i + 1]]
        + 0.0722 * linear[rgba[4 * i + 2]]);
      const cell = Math.floor(i / (patternWidth * tile)) * columns + Math.floor(i % patternWidth / tile);
      this.energy[cell] += luminance[i] / (200 * tile * tile);
      if (Math.abs(previous - luminance[i]) >= 8) change[cell]++;
      if (previous !== luminance[i]) unchanged = false;
    }
    if ((elapsed > 250 && !unchanged) || elapsed <= 0) {
      this.previous = [];
      unchanged = false;
      this.mask.fill(0);
      this.broadSince = null;
      this.since = null;
      this.lastMotion = -Infinity;
      this.opacity.fill(0);
    }
    if (!unchanged) this.broad = wideStripes(luminance, columns, rows, tile);
    const hits = unchanged ? this.previous : this.scan();
    this.update(hits, time, elapsed, change);
  }

  scan() {
    const { luminance, reduced } = this;
    const { width, height } = this.coarse;
    for (let y = 0; y < height; y++) {
      const sy = Math.floor((y + 0.5) * patternHeight / height - 0.5);
      for (let x = 0; x < width; x++) {
        const sx = Math.floor((x + 0.5) * patternWidth / width - 0.5);
        const p = sy * patternWidth + sx;
        const q = Math.min(sy + 1, patternHeight - 1) * patternWidth + sx;
        reduced[y * width + x] = (luminance[p] + luminance[p + 1] + luminance[q] + luminance[q + 1]) / 4;
      }
    }
    const hits = new Array(cells);
    for (let y = 0; y < rows; y++) {
      const top = Math.max(0, Math.min(height - tile, Math.round((y + 0.5) * height / rows - tile / 2)));
      for (let x = 0; x < columns; x++) {
        const left = Math.max(0, Math.min(width - tile, Math.round((x + 0.5) * width / columns - tile / 2)));
        // A coarse response is only accepted where the fine tile has contrast.
        const fine = this.fine.inspect(luminance, tile * (y * patternWidth + x), patternWidth);
        if (!this.fine.contrastOK) continue;
        if (fine) fine.pitch = 1;
        const coarse = this.coarse.inspect(reduced, top * width + left, width);
        if (coarse) coarse.pitch = patternWidth / width;
        const i = y * columns + x;
        if (fine && (!coarse || coarse.wedge || fine.score > coarse.score)) hits[i] = fine;
        else if (coarse) hits[i] = coarse;
      }
    }
    return hits;
  }

  update(hits, time, elapsed, change) {
    const mask = validRegions(hits);
    let spokes = 0, movingSpokes = 0;
    let area = 0, moved = 0, changedPixels = 0, intersection = 0, union = 0;
    for (let i = 0; i < cells; i++) {
      area += mask[i];
      if (mask[i]) changedPixels += change[i];
      this.contrast[i] = hits[i]?.range ?? 0;
      intersection += mask[i] & this.mask[i];
      union += mask[i] | this.mask[i];
      if (mask[i]) {
        if (hits[i].wedge) spokes++;
        if (hasMotion(hits[i], this.previous[i], elapsed)) {
          moved++;
          if (hits[i].wedge) movingSpokes++;
        }
      }
    }
    const changed = this.mask.some(Boolean) && intersection < union * 0.9;
    const luminanceMotion = this.previous.length && changedPixels > 0.5 * area * tile * tile;
    // Expanding spokes can move in just one sector while the core stays still.
    const sectorMotion = spokes > 0.25 * cells && movingSpokes > 0.10 * spokes;
    const moving = area > 0.25 * cells && (changed || sectorMotion || moved > 0.5 * area || luminanceMotion);
    if (moving) this.lastMotion = time;
    if (area <= 0.25 * cells) this.lastMotion = -Infinity;
    const dynamic = time - this.lastMotion <= motionGap;
    if (area > 0.40 * cells || dynamic) this.since ??= time;
    else this.since = null;
    const duration = this.since === null ? 0 : time - this.since;
    const confirmed = duration >= persistence;
    // A file detector counts the duration of the last frame too. Ramp in
    // before confirmation so 15 frames at 29.97 fps cannot escape untreated.
    const ramp = Math.min(1, Math.max(0, (duration - 350) / 70));
    // The supplementary mask has its own persistence clock. Never promote it to an R2 verdict.
    let covered = 0;
    for (const value of this.broad) if (value) covered++;
    if (covered > 0.40 * cells) this.broadSince ??= time;
    else this.broadSince = null;
    const age = this.broadSince === null ? 0 : time - this.broadSince;
    const broadRamp = Math.min(1, Math.max(0, (age - persistence) / 180));
    this.label = confirmed ? "공간 패턴" : broadRamp ? "넓은 반복 무늬" : "";
    this.active = false;
    for (let i = 0; i < cells; i++) {
      const swing = this.contrast[i] / 200;
      // The canvas blends sRGB values. Allow for the higher linear-light slope
      // near a bright reference and for quantization after encoding.
      const margin = (dynamic ? 0.067 : 0.075) - 0.01 * area / cells;
      const slope = Math.max(1, 2.4 / 1.055 * this.energy[i] ** (1 - 1 / 2.4));
      const reduction = 1 - Math.min(1, margin / (slope * Math.max(0.1, swing)));
      const supplemental = broadRamp * this.broad[i] * 0.0035;
      const target = Math.max(mask[i] ? ramp * reduction : 0, supplemental);
      this.opacity[i] = Math.max(target, this.opacity[i] - Math.max(0, elapsed) / 450);
      if (this.opacity[i]) this.active = true;
    }
    this.mask = mask;
    this.previous = hits;
  }
}
