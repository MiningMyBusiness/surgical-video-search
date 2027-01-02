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
  w: Int32Array;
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
let scratchRowsHeight = 0;
let scratchRowsSize = 0;
let scratchRows: Uint8ClampedArray | null = null;
let scratchSumsSize = 0;
let scratchSums: Int32Array | null = null;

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
  const wFloat = new Float64Array(to * taps);
  const w = new Int32Array(to * taps);

  const factor = 1 << PRECISION;
  for (let i = 0; i < to; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(center - reach + 0.5));
    const hi = Math.min(from, Math.trunc(center + reach + 0.5));
    let sum = 0;
    for (let j = lo; j < hi; j++) {
      const val = cubic((j + 0.5 - center) / stretch);
      wFloat[i * taps + j - lo] = val;
      sum += val;
    }
    for (let j = 0; j < hi - lo; j++) {
      w[i * taps + j] = Math.round((wFloat[i * taps + j] / sum) * factor);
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
 * Reuses internal scratch buffers across frames and accepts an optional preallocated `outBuf`.
 */
export function resizeBicubic(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  size: number,
  outBuf?: Uint8ClampedArray,
): Uint8ClampedArray {
  const h = weights(width, size);
  const v = weights(height, size);
  const half = 1 << (PRECISION - 1);
  const line = size * 3;

  if (!scratchRows || scratchRowsHeight !== height || scratchRowsSize !== size) {
    scratchRows = new Uint8ClampedArray(line * height);
    scratchRowsHeight = height;
    scratchRowsSize = size;
  }
  if (!scratchSums || scratchSumsSize !== size) {
    scratchSums = new Int32Array(line);
    scratchSumsSize = size;
  }

  const rows = scratchRows;
  const sums = scratchSums;
  const out =
    outBuf && outBuf.length === size * line
      ? outBuf
      : new Uint8ClampedArray(size * line);

  const hFirst = h.first;
  const hCount = h.count;
  const hW = h.w;
  const hTaps = h.taps;

  for (let y = 0; y < height; y++) {
    const rowSrcBase = y * width;
    const rowDstBase = y * line;
    for (let x = 0; x < size; x++) {
      let r = half;
      let g = half;
      let b = half;
      let p = (rowSrcBase + hFirst[x]) << 2;
      let k = x * hTaps;
      for (let n = hCount[x]; n > 0; n--, p += 4, k++) {
        const weight = hW[k];
        r += rgba[p] * weight;
        g += rgba[p + 1] * weight;
        b += rgba[p + 2] * weight;
      }
      const o = rowDstBase + x * 3;
      rows[o] = r >> PRECISION;
      rows[o + 1] = g >> PRECISION;
      rows[o + 2] = b >> PRECISION;
    }
  }

  const vFirst = v.first;
  const vCount = v.count;
  const vW = v.w;
  const vTaps = v.taps;

  for (let y = 0; y < size; y++) {
    sums.fill(half);
    const cnt = vCount[y];
    const firstY = vFirst[y];
    const wBase = y * vTaps;
    for (let n = 0; n < cnt; n++) {
      const weight = vW[wBase + n];
      const p = (firstY + n) * line;
      for (let x = 0; x < line; x++) {
        sums[x] += rows[p + x] * weight;
      }
    }
    const outBase = y * line;
    for (let x = 0; x < line; x++) {
      out[outBase + x] = sums[x] >> PRECISION;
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

const normLutCache = new Map<
  string,
  readonly [Float32Array, Float32Array, Float32Array]
>();

function getNormLuts(
  mean: readonly [number, number, number],
  std: readonly [number, number, number],
): readonly [Float32Array, Float32Array, Float32Array] {
  const key = `${mean[0]},${mean[1]},${mean[2]}:${std[0]},${std[1]},${std[2]}`;
  const cached = normLutCache.get(key);
  if (cached) return cached;

  const luts: [Float32Array, Float32Array, Float32Array] = [
    new Float32Array(256),
    new Float32Array(256),
    new Float32Array(256),
  ];
  for (let c = 0; c < 3; c++) {
    const m = mean[c];
    const s = std[c];
    const lut = luts[c];
    for (let v = 0; v < 256; v++) {
      lut[v] = (v / 255 - m) / s;
    }
  }
  normLutCache.set(key, luts);
  return luts;
}

/**
 * Normalize an HWC uint8 RGB buffer (size * size * 3) into a CHW float32 tensor
 * written at `out[offset .. offset + 3 * size * size - 1]`.
 * Uses bit-exact precomputed 256-entry per-channel float32 LUTs.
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
  const [lutR, lutG, lutB] = getNormLuts(mean, std);
  const rBase = offset;
  const gBase = offset + n;
  const bBase = offset + n * 2;
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    out[rBase + i] = lutR[rgb[p]];
    out[gBase + i] = lutG[rgb[p + 1]];
    out[bBase + i] = lutB[rgb[p + 2]];
  }
}

/**
 * Deterministic GPU self-test tensor matching `chestCheckExpected`:
 * `Float32Array.from({ length: 3 * 224 * 224 }, (_, i) => Math.sin(i / 50))`
 */
export function makeChestCheckTensor(size = 224): Float32Array {
  return Float32Array.from({ length: 3 * size * size }, (_, i) => Math.sin(i / 50));
}
