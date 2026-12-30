// Shrinks an image exactly like Pillow's bicubic resize, which prepared all our training images.
// The browser's own canvas scaling looks similar but changes LemonFM's features noticeably.

const PRECISION = 22;  // Pillow's fixed-point weights for 8-bit images

const cubic = x => {
  x = Math.abs(x);
  return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
};

const cache = new Map();
function weights(from, to) {
  const key = `${from}:${to}`;
  if (cache.has(key)) return cache.get(key);
  const scale = from / to, stretch = Math.max(scale, 1), reach = 2 * stretch, taps = Math.ceil(reach) * 2 + 1;
  const first = new Int32Array(to), count = new Int32Array(to), w = new Float64Array(to * taps);
  for (let i = 0; i < to; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(center - reach + 0.5)), hi = Math.min(from, Math.trunc(center + reach + 0.5));
    let sum = 0;
    for (let j = lo; j < hi; j++) sum += w[i * taps + j - lo] = cubic((j + 0.5 - center) / stretch);
    for (let j = 0; j < hi - lo; j++) w[i * taps + j] = Math.round(w[i * taps + j] / sum * 2 ** PRECISION);
    first[i] = lo; count[i] = hi - lo;
  }
  const result = {first, count, w, taps};
  cache.set(key, result);
  return result;
}

// rgba: width x height x 4 bytes. Returns size x size x 3 bytes.
export function resizeBicubic(rgba, width, height, size) {
  const h = weights(width, size), v = weights(height, size), half = 2 ** (PRECISION - 1), one = 2 ** PRECISION;
  const rows = new Uint8ClampedArray(size * height * 3), out = new Uint8ClampedArray(size * size * 3);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < size; x++) {
      let r = half, g = half, b = half, p = (y * width + h.first[x]) * 4, k = x * h.taps;
      for (let n = h.count[x]; n > 0; n--, p += 4, k++) { const w = h.w[k]; r += rgba[p] * w; g += rgba[p + 1] * w; b += rgba[p + 2] * w; }
      const o = (y * size + x) * 3;
      rows[o] = Math.floor(r / one); rows[o + 1] = Math.floor(g / one); rows[o + 2] = Math.floor(b / one);
    }
  const line = size * 3, sums = new Float64Array(line);
  for (let y = 0; y < size; y++) {
    sums.fill(half);
    for (let n = 0; n < v.count[y]; n++) {
      const w = v.w[y * v.taps + n], p = (v.first[y] + n) * line;
      for (let x = 0; x < line; x++) sums[x] += rows[p + x] * w;
    }
    for (let x = 0; x < line; x++) out[y * line + x] = Math.floor(sums[x] / one);
  }
  return out;
}
