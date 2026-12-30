import type { SeedCalibration } from "./types.ts";

/** Split a query on `;`, trimming whitespace and discarding empty parts. */
export function parseQueryWordings(rawQuery: string): string[] {
  return rawQuery
    .split(";")
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
}

/**
 * Multi-wording query weights matching `6_search_app.py`:
 * - M === 1 -> [1.0]
 * - M > 1   -> [primaryWeight, (1 - primaryWeight) / (M - 1), ...]
 */
export function wordingWeights(count: number, primaryWeight = 0.7): number[] {
  if (count <= 0) return [];
  if (count === 1) return [1.0];
  const rest = (1 - primaryWeight) / (count - 1);
  return [primaryWeight, ...new Array<number>(count - 1).fill(rest)];
}

/**
 * Combine M projected text vectors `[M * dim]` with `weights[0..M-1]` via weighted sum.
 * Intentionally does NOT re-normalize (dot-product linearity matches weighted score averaging).
 */
export function combineQueryVectors(
  textProj: Float32Array | readonly number[],
  weights: readonly number[],
  dim = 1536,
): Float32Array {
  const m = weights.length;
  const out = new Float32Array(dim);
  for (let i = 0; i < m; i++) {
    const w = weights[i];
    const base = i * dim;
    for (let d = 0; d < dim; d++) {
      out[d] += w * textProj[base + d];
    }
  }
  return out;
}

/** Cosine similarity between two equal-length vectors. */
export function cosineSimilarity(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  const denom = Math.sqrt(aa * bb);
  return denom === 0 ? 0 : ab / denom;
}

/**
 * Compute per-frame ensemble cosine ranking score and calibrated sigmoid confidence
 * across all seeds (default 3 seeds x 512-d = 1536-d).
 */
export function scoreFrames(
  visionProj: Float32Array,
  queryVector: ArrayLike<number>,
  seeds: readonly SeedCalibration[],
  embedDimPerSeed = 512,
): { scores: Float32Array; confidences: Float32Array } {
  const numSeeds = seeds.length;
  const totalDim = numSeeds * embedDimPerSeed;
  const n = visionProj.length / totalDim;

  if (!Number.isInteger(n)) {
    throw new Error(
      `scoreFrames: visionProj length ${visionProj.length} is not divisible by ${totalDim}`,
    );
  }
  if (queryVector.length !== totalDim) {
    throw new Error(
      `scoreFrames: queryVector length ${queryVector.length} !== ${totalDim}`,
    );
  }

  const scores = new Float32Array(n);
  const confidences = new Float32Array(n);
  const temps = seeds.map((s) => Math.exp(s.logTemp));
  const biases = seeds.map((s) => s.bias);
  const invSeeds = 1 / numSeeds;

  for (let i = 0; i < n; i++) {
    const rowBase = i * totalDim;
    let sumCos = 0;
    let sumProb = 0;

    for (let s = 0; s < numSeeds; s++) {
      const sliceOffset = s * embedDimPerSeed;
      const vBase = rowBase + sliceOffset;
      let dot = 0;
      for (let d = 0; d < embedDimPerSeed; d++) {
        dot += visionProj[vBase + d] * queryVector[sliceOffset + d];
      }
      sumCos += dot;
      const logit = dot * temps[s] + biases[s];
      sumProb += 1 / (1 + Math.exp(-logit));
    }

    scores[i] = sumCos * invSeeds;
    confidences[i] = sumProb * invSeeds;
  }

  return { scores, confidences };
}

/**
 * Non-maximum suppression / hit merging matching `evaluation.merged_hits`.
 * Accepts frame `i` in descending score order iff for all previously accepted hits `h`:
 *   videoId[i] !== videoId[h] || segmentId[i] !== segmentId[h] || |t[i] - t[h]| > hitWindowSeconds
 * (strict `> hitWindowSeconds`, so `|Δt| <= 5` is merged into the higher-scoring hit).
 */
export function mergedHits(
  scores: ArrayLike<number>,
  videoIds: readonly string[],
  segmentIds: ArrayLike<number>,
  timestampsSec: ArrayLike<number>,
  topK: number,
  hitWindowSeconds = 5,
): number[] {
  const n = scores.length;
  if (n === 0 || topK <= 0) return [];

  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  // Deterministic descending sort (ties broken by ascending row index)
  order.sort((a, b) => {
    const diff = scores[b] - scores[a];
    return diff !== 0 ? diff : a - b;
  });

  const hits: number[] = [];
  for (let k = 0; k < n && hits.length < topK; k++) {
    const idx = order[k];
    const vid = videoIds[idx];
    const seg = segmentIds[idx];
    const ts = timestampsSec[idx];

    let suppressed = false;
    for (let h = 0; h < hits.length; h++) {
      const hIdx = hits[h];
      if (
        videoIds[hIdx] === vid &&
        segmentIds[hIdx] === seg &&
        Math.abs(ts - timestampsSec[hIdx]) <= hitWindowSeconds
      ) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      hits.push(idx);
    }
  }

  return hits;
}

/**
 * Find the closest available frame rows within the same `(videoId, segmentId)`
 * for each offset in `offsets` (default `[-2, 0, +2]`), deduplicating while preserving order.
 * Matches `Search.around` in `6_search_app.py`.
 */
export function stripAroundHit(
  hitIdx: number,
  videoIds: readonly string[],
  segmentIds: ArrayLike<number>,
  timestampsSec: ArrayLike<number>,
  offsets: readonly number[] = [-2, 0, 2],
): number[] {
  const vid = videoIds[hitIdx];
  const seg = segmentIds[hitIdx];
  const baseTs = timestampsSec[hitIdx];

  // Collect candidate indices in the same (videoId, segmentId)
  const candidates: number[] = [];
  for (let i = 0; i < videoIds.length; i++) {
    if (videoIds[i] === vid && segmentIds[i] === seg) {
      candidates.push(i);
    }
  }

  const result: number[] = [];
  for (const offset of offsets) {
    const target = baseTs + offset;
    let bestIdx = hitIdx;
    let bestDist = Infinity;
    for (let c = 0; c < candidates.length; c++) {
      const idx = candidates[c];
      const dist = Math.abs(timestampsSec[idx] - target);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
    }
    if (!result.includes(bestIdx)) {
      result.push(bestIdx);
    }
  }

  return result;
}
