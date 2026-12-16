// Only for the live preview. This does not change either file model's frequency limits.
// A line crossing a set of broad stripes must span at least six complete periods.
// Confirm adjacent parallel scan lines before treating the area as a repeated texture.
const minStripe = 10;
const maxStripe = 32;
const minSwing = 40; // cd/m², measured on the live detector's 0–200 scale
const minPeriods = 6;

function scanLine(image, start, step, length, mark) {
  let low = Infinity, high = 0;
  for (let x = 0; x < length; x += 3) {
    const v = image[start + x * step];
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  const swing = high - low;
  if (swing < minSwing) return;
  const dark = low + 0.35 * swing, light = high - 0.35 * swing;
  let bright = image[start] >= (dark + light) / 2;
  let first = 0, last = 0, widths = 0;
  function finish(end) {
    if (widths >= 2 * minPeriods) mark(first, end, (end - first) / widths, swing);
  }
  for (let x = 1; x <= length; x++) {
    if (x < length) {
      const value = image[start + x * step];
      if (bright ? value > dark : value < light) continue;
    }
    const width = x - last;
    const typical = widths ? (last - first) / widths : width;
    if (width < minStripe || width > maxStripe || Math.abs(width - typical) > typical * 0.22) {
      finish(last);
      first = last;
      widths = 0;
    }
    if (width >= minStripe && width <= maxStripe) widths++;
    else first = x;
    last = x;
    bright = !bright;
  }
  finish(length);
}

export function wideStripes(image, columns, rows, tile) {
  const width = columns * tile;
  const mask = new Uint8Array(columns * rows);
  for (const horizontal of [false, true]) {
    const bands = horizontal ? columns : rows;
    const span = horizontal ? rows : columns;
    const stride = horizontal ? width : 1;
    const offset = horizontal ? 1 : width;
    const votes = new Uint8Array(span);
    const pitch = new Float32Array(span);
    const strength = new Float32Array(span);
    for (let band = 0; band < bands; band++) {
      votes.fill(0);
      for (const fraction of [0.25, 0.5, 0.75]) {
        const start = (band + fraction) * tile * offset;
        scanLine(image, start, stride, span * tile, (from, to, period, swing) => {
          const end = Math.floor((to - tile / 2) / tile);
          for (let x = Math.ceil((from - tile / 2) / tile); x <= end; x++) {
            if (votes[x] && Math.abs(pitch[x] - period) > 0.15 * period) continue;
            votes[x]++;
            pitch[x] = period;
            strength[x] = Math.min(100, Math.round(swing / 2));
          }
        });
      }
      for (let x = 0; x < span; x++) {
        if (votes[x] < 2) continue;
        const i = horizontal ? x * columns + band : band * columns + x;
        mask[i] = Math.max(mask[i], strength[x]);
      }
    }
  }
  return mask;
}
