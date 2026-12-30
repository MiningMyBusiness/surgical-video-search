/**
 * Vision preprocessing matching Python training & evaluation bit-for-bit:
 * - Pillow 22-bit fixed-point bicubic resize (whole frame squashed, no center crop)
 * - PIL ITU-R 601-2 luma black-frame filter (drop if max(L) <= 8)
 * - ImageNet CHW float32 normalization
 */

const PRECISION = 22; // Pillow's fixed-point weights for 8-bit images

interface WeightTable {
  first: Int32Array;
  count: Int32Array;
  w: Float64Array;
  taps: number;
}

const cubic = (x: number): number => {
  const a = Math.abs(x);
  return a < 1
    ? (1.5 * a - 2.5) * a * a + 1
    : a < 2
      ? ((-0.5 * a + 2.5) * a - 4) * a + 2
      : 0;
};

const weightCache = new Map<string, WeightTable>();

function weights(from: number, to: number): WeightTable {
  const key = `${from}:${to}`;
  const cached = weightCache.get(key);
  if (cached) return cached;

  const scale = from / to;
  const stretch = Math.max(scale, 1);
  const reach = 2 * stretch;
  const taps = Math.ceil(reach) * 2 + 1;
  const first = new Int32Array(to);
  const count = new Int32Array(to);
  const w = new Float64Array(to * taps);

  for (let i = 0; i < to; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(center - reach + 0.5));
    const hi = Math.min(from, Math.trunc(center + reach + 0.5));
    let sum = 0;
    for (let j = lo; j < hi; j++) {
      const val = cubic((j + 0.5 - center) / stretch);
      w[i * taps + j - lo] = val;
      sum += val;
    }
    const factor = 2 ** PRECISION;
    for (let j = 0; j < hi - lo; j++) {
      w[i * taps + j] = Math.round((w[i * taps + j] / sum) * factor);
    }
    first[i] = lo;
    count[i] = hi - lo;
  }

  const result: WeightTable = { first, count, w, taps };
  weightCache.set(key, result);
  return result;
}

/**
 * Resize an RGBA image (width x height x 4) directly to size x size x 3 RGB uint8
 * using Pillow's exact 22-bit fixed-point bicubic kernel.
 */
export function resizeBicubic(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  size: number,
): Uint8ClampedArray {
  const h = weights(width, size);
  const v = weights(height, size);
  const half = 2 ** (PRECISION - 1);
  const one = 2 ** PRECISION;
  const rows = new Uint8ClampedArray(size * height * 3);
  const out = new Uint8ClampedArray(size * size * 3);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < size; x++) {
      let r = half;
      let g = half;
      let b = half;
      let p = (y * width + h.first[x]) * 4;
      let k = x * h.taps;
      for (let n = h.count[x]; n > 0; n--, p += 4, k++) {
        const w = h.w[k];
        r += rgba[p] * w;
        g += rgba[p + 1] * w;
        b += rgba[p + 2] * w;
      }
      const o = (y * size + x) * 3;
      rows[o] = Math.floor(r / one);
      rows[o + 1] = Math.floor(g / one);
      rows[o + 2] = Math.floor(b / one);
    }
  }

  const line = size * 3;
  const sums = new Float64Array(line);
  for (let y = 0; y < size; y++) {
    sums.fill(half);
    for (let n = 0; n < v.count[y]; n++) {
      const w = v.w[y * v.taps + n];
      const p = (v.first[y] + n) * line;
      for (let x = 0; x < line; x++) {
        sums[x] += rows[p + x] * w;
      }
    }
    for (let x = 0; x < line; x++) {
      out[y * line + x] = Math.floor(sums[x] / one);
    }
  }
  return out;
}

/**
 * Compute PIL ITU-R 601-2 grayscale luma and check if max luminance <= blackMaxPixel (default 8).
 * Matches PIL `image.convert("L")`: L = (R * 19595 + G * 38470 + B * 7471 + 32768) >> 16.
 * Early-exits as soon as any pixel exceeds `blackMaxPixel`.
 */
export function isBlackFrame(
  rgba: Uint8ClampedArray | Uint8Array | number[],
  blackMaxPixel = 8,
): boolean {
  for (let i = 0; i < rgba.length; i += 4) {
    const luma =
      (rgba[i] * 19595 + rgba[i + 1] * 38470 + rgba[i + 2] * 7471 + 32768) >> 16;
    if (luma > blackMaxPixel) {
      return false;
    }
  }
  return true;
}

/**
 * Normalize an HWC uint8 RGB buffer (size * size * 3) into a CHW float32 tensor
 * written at `out[offset .. offset + 3 * size * size - 1]`.
 */
export function normalizeRgbToChw(
  rgb: Uint8ClampedArray | Uint8Array,
  size: number,
  mean: readonly [number, number, number],
  std: readonly [number, number, number],
  out: Float32Array,
  offset = 0,
): void {
  const n = size * size;
  for (let c = 0; c < 3; c++) {
    const m = mean[c];
    const s = std[c];
    const chOffset = offset + c * n;
    for (let i = 0; i < n; i++) {
      out[chOffset + i] = (rgb[3 * i + c] / 255 - m) / s;
    }
  }
}

/**
 * Deterministic GPU self-test tensor matching `chestCheckExpected`:
 * `Float32Array.from({ length: 3 * 224 * 224 }, (_, i) => Math.sin(i / 50))`
 */
export function makeChestCheckTensor(size = 224): Float32Array {
  return Float32Array.from({ length: 3 * size * size }, (_, i) => Math.sin(i / 50));
}
