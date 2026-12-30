/**
 * Centered temporal feature pooling (`pool_over_time`).
 * Matches `evaluation.pool_over_time(vision, frames, seconds=9)`:
 *
 * Runs independently per `(videoId, segmentId)` on raw 1536-d `chest` features
 * BEFORE `adapter_vision.onnx`.
 *
 * For each frame `i`, averages raw vision features over all frames `j` in the same
 * `(videoId, segmentId)` satisfying `times[i] - half <= times[j] <= times[i] + half`
 * (inclusive on both endpoints, where `half = Math.floor(poolSeconds / 2)`).
 */

export function poolOverTime(
  rawVision: Float32Array,
  videoIds: readonly string[],
  segmentIds: ArrayLike<number>,
  timestampsSec: ArrayLike<number>,
  poolSeconds = 9,
  dim = 1536,
): Float32Array {
  const n = videoIds.length;
  if (n === 0) return new Float32Array(0);
  if (rawVision.length !== n * dim) {
    throw new Error(
      `poolOverTime: rawVision length ${rawVision.length} does not match n=${n} * dim=${dim}`,
    );
  }

  const out = new Float32Array(n * dim);
  const half = Math.floor(poolSeconds / 2);

  // Group frame indices by (videoId, segmentId) preserving sorted timestamp order
  const groups = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const key = `${videoIds[i]}\0${segmentIds[i]}`;
    let list = groups.get(key);
    if (!list) {
      list = [];
      groups.set(key, list);
    }
    list.push(i);
  }

  const acc = new Float64Array(dim);

  for (const idxs of groups.values()) {
    const m = idxs.length;
    // Ensure indices within each group are ordered by timestamp (no-op if already sorted)
    let sorted = true;
    for (let k = 1; k < m; k++) {
      if (timestampsSec[idxs[k]] < timestampsSec[idxs[k - 1]]) {
        sorted = false;
        break;
      }
    }
    if (!sorted) {
      idxs.sort((a, b) => timestampsSec[a] - timestampsSec[b]);
    }

    // Two-pointer inclusive sliding window [lo, hi)
    // Window covers all k in [lo, hi-1] with t[i] - half <= t[k] <= t[i] + half
    let lo = 0;
    let hi = 0;
    acc.fill(0);

    for (let k = 0; k < m; k++) {
      const t = timestampsSec[idxs[k]];
      const minT = t - half;
      const maxT = t + half;

      while (hi < m && timestampsSec[idxs[hi]] <= maxT) {
        const srcBase = idxs[hi] * dim;
        for (let d = 0; d < dim; d++) {
          acc[d] += rawVision[srcBase + d];
        }
        hi++;
      }

      while (lo < hi && timestampsSec[idxs[lo]] < minT) {
        const srcBase = idxs[lo] * dim;
        for (let d = 0; d < dim; d++) {
          acc[d] -= rawVision[srcBase + d];
        }
        lo++;
      }

      const count = hi - lo;
      const dstBase = idxs[k] * dim;
      const invCount = 1 / count;
      for (let d = 0; d < dim; d++) {
        out[dstBase + d] = acc[d] * invCount;
      }
    }
  }

  return out;
}
