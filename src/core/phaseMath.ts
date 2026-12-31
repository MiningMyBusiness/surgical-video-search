import type {
  Binned3sSegment,
  PhaseChapter,
  PhaseClassMeta,
  ProcedureClassifierMeta,
  ProcedureDetectionResult,
  ViterbiConfig,
} from "./phaseTypes.ts";

/**
 * Canonical 3-second segment binning matching `phase_parity_fixtures.json -> binningCase`.
 *
 * 1. Splits 1 fps frames into contiguous segments whenever `segmentIds[i] !== segmentIds[i-1]`
 *    or `timestampsSec[i] - timestampsSec[i-1] > maxSegmentGapSeconds` (default 12 s).
 * 2. Within each segment starting at `t0 = timestampsSec[0]`, assigns frame `i` to bin
 *    `k = Math.floor((timestampsSec[i] - t0) / binSeconds + 1e-9)`.
 * 3. Averages raw `dim`-d features of all frames in bin `k` (`validMask[k] = 1`).
 * 4. Linearly interpolates any interior empty bin `k` (`validMask[k] = 0`) between its
 *    nearest valid neighbors `lo < k < hi`.
 */
export function binFeatures3s(
  features: Float32Array,
  timestampsSec: ArrayLike<number>,
  segmentIds: ArrayLike<number>,
  options: {
    dim?: number;
    binSeconds?: number;
    maxSegmentGapSeconds?: number;
  } = {},
): Binned3sSegment[] {
  const dim = options.dim ?? 1536;
  const binSeconds = options.binSeconds ?? 3;
  const maxGap = options.maxSegmentGapSeconds ?? 12;
  const n = timestampsSec.length;
  if (n === 0) return [];
  if (features.length !== n * dim) {
    throw new Error(
      `binFeatures3s: features length ${features.length} !== n(${n}) * dim(${dim})`,
    );
  }

  // Split into contiguous index ranges
  const ranges: Array<[number, number]> = [];
  let segStart = 0;
  for (let i = 1; i < n; i++) {
    const segChanged = segmentIds[i] !== segmentIds[i - 1];
    const gapExceeded = timestampsSec[i] - timestampsSec[i - 1] > maxGap;
    if (segChanged || gapExceeded) {
      ranges.push([segStart, i]);
      segStart = i;
    }
  }
  ranges.push([segStart, n]);

  const segments: Binned3sSegment[] = [];

  for (const [startIdx, endIdx] of ranges) {
    const segId = segmentIds[startIdx];
    const t0 = timestampsSec[startIdx];
    const lastBin = Math.floor(
      (timestampsSec[endIdx - 1] - t0) / binSeconds + 1e-9,
    );
    const T = lastBin + 1;

    const binSums = new Float64Array(T * dim);
    const binCounts = new Int32Array(T);
    const binTimestamps = new Int32Array(T);
    const validMask = new Uint8Array(T);

    for (let k = 0; k < T; k++) {
      binTimestamps[k] = t0 + k * binSeconds;
    }

    for (let i = startIdx; i < endIdx; i++) {
      const k = Math.floor((timestampsSec[i] - t0) / binSeconds + 1e-9);
      binCounts[k]++;
      const srcBase = i * dim;
      const dstBase = k * dim;
      for (let d = 0; d < dim; d++) {
        binSums[dstBase + d] += features[srcBase + d];
      }
    }

    const binFeatures = new Float32Array(T * dim);
    for (let k = 0; k < T; k++) {
      const c = binCounts[k];
      if (c > 0) {
        validMask[k] = 1;
        const inv = 1 / c;
        const base = k * dim;
        for (let d = 0; d < dim; d++) {
          binFeatures[base + d] = binSums[base + d] * inv;
        }
      }
    }

    // Linearly interpolate interior empty bins between nearest valid neighbors
    for (let k = 0; k < T; k++) {
      if (validMask[k] === 1) continue;
      let lo = k - 1;
      while (lo >= 0 && validMask[lo] === 0) lo--;
      let hi = k + 1;
      while (hi < T && validMask[hi] === 0) hi++;

      if (lo >= 0 && hi < T) {
        const alpha = (k - lo) / (hi - lo);
        const oneMinus = 1 - alpha;
        const loBase = lo * dim;
        const hiBase = hi * dim;
        const kBase = k * dim;
        for (let d = 0; d < dim; d++) {
          binFeatures[kBase + d] =
            oneMinus * binFeatures[loBase + d] + alpha * binFeatures[hiBase + d];
        }
      } else if (lo >= 0) {
        binFeatures.set(
          binFeatures.subarray(lo * dim, (lo + 1) * dim),
          k * dim,
        );
      } else if (hi < T) {
        binFeatures.set(
          binFeatures.subarray(hi * dim, (hi + 1) * dim),
          k * dim,
        );
      }
    }

    segments.push({
      segmentId: segId,
      t0Sec: t0,
      timestampsSec: binTimestamps,
      validMask,
      features: binFeatures,
      T,
    });
  }

  return segments;
}

/** Concatenate all valid (`validMask[k] === 1`) 3-second bins across segments for `procedure_cls.onnx`. */
export function concatValidBins(
  segments: readonly Binned3sSegment[],
  dim = 1536,
): { features: Float32Array; validCount: number } {
  let validCount = 0;
  for (const seg of segments) {
    for (let k = 0; k < seg.T; k++) {
      if (seg.validMask[k] === 1) validCount++;
    }
  }
  const features = new Float32Array(validCount * dim);
  let outRow = 0;
  for (const seg of segments) {
    for (let k = 0; k < seg.T; k++) {
      if (seg.validMask[k] !== 1) continue;
      features.set(seg.features.subarray(k * dim, (k + 1) * dim), outRow * dim);
      outRow++;
    }
  }
  return { features, validCount };
}

/**
 * Calibrated OOD procedure classification verdict from `procedure_cls.onnx` 7-class probs.
 * Indices 0..5 are supported procedures; index 6 (`otherClassIndex`) is `"other"`.
 */
export function classifyProcedureFromProbs(
  probsArr: ArrayLike<number>,
  classifierMeta: ProcedureClassifierMeta,
): ProcedureDetectionResult {
  const { labels, otherClassIndex, oodThreshold } = classifierMeta;
  const probs: Record<string, number> = {};
  let bestAllIdx = 0;
  let bestAllProb = -Infinity;
  let bestSupIdx = 0;
  let maxSupProb = -Infinity;

  for (let i = 0; i < labels.length; i++) {
    const p = probsArr[i] ?? 0;
    probs[labels[i]] = p;
    if (p > bestAllProb) {
      bestAllProb = p;
      bestAllIdx = i;
    }
    if (i !== otherClassIndex && p > maxSupProb) {
      maxSupProb = p;
      bestSupIdx = i;
    }
  }

  const isOod = bestAllIdx === otherClassIndex || maxSupProb < oodThreshold;
  return {
    detectedProcedure: isOod ? labels[otherClassIndex] : labels[bestSupIdx],
    isSupported: !isOod,
    confidence: Math.max(0, maxSupProb),
    probs,
  };
}

interface Run {
  label: number;
  start: number;
  end: number; // exclusive
}

function rleEncode(preds: ArrayLike<number>): Run[] {
  const n = preds.length;
  if (n === 0) return [];
  const runs: Run[] = [];
  let label = preds[0];
  let start = 0;
  for (let i = 1; i < n; i++) {
    if (preds[i] !== label) {
      runs.push({ label, start, end: i });
      label = preds[i];
      start = i;
    }
  }
  runs.push({ label, start, end: n });
  return runs;
}

function mergeAdjacentRuns(runs: Run[]): Run[] {
  if (runs.length <= 1) return runs;
  const merged: Run[] = [{ ...runs[0] }];
  for (let i = 1; i < runs.length; i++) {
    const last = merged[merged.length - 1];
    if (runs[i].label === last.label) {
      last.end = runs[i].end;
    } else {
      merged.push({ ...runs[i] });
    }
  }
  return merged;
}

/**
 * Partial-clip-safe hysteresis post-processing (`minSegmentBins = 3` = 9 s).
 * Iteratively absorbs the shortest run `< minSegmentBins` into whichever adjacent
 * neighbor has higher mean probability over `[start, end)`.
 */
export function decodeHysteresis(
  probs: Float32Array,
  T: number,
  numClasses: number,
  minSegmentBins = 3,
): Int32Array {
  const preds = new Int32Array(T);
  if (T === 0) return preds;

  for (let t = 0; t < T; t++) {
    let bestC = 0;
    let bestP = -Infinity;
    const base = t * numClasses;
    for (let c = 0; c < numClasses; c++) {
      const p = probs[base + c];
      if (p > bestP) {
        bestP = p;
        bestC = c;
      }
    }
    preds[t] = bestC;
  }

  let runs = rleEncode(preds);

  while (runs.length > 1) {
    let shortestIdx = -1;
    let shortestLen = Infinity;
    for (let r = 0; r < runs.length; r++) {
      const len = runs[r].end - runs[r].start;
      if (len < minSegmentBins && len < shortestLen) {
        shortestLen = len;
        shortestIdx = r;
      }
    }
    if (shortestIdx === -1) break;

    const run = runs[shortestIdx];
    const hasLeft = shortestIdx > 0;
    const hasRight = shortestIdx < runs.length - 1;
    let newLabel: number;

    if (hasLeft && hasRight) {
      const leftLabel = runs[shortestIdx - 1].label;
      const rightLabel = runs[shortestIdx + 1].label;
      let leftSum = 0;
      let rightSum = 0;
      for (let t = run.start; t < run.end; t++) {
        leftSum += probs[t * numClasses + leftLabel];
        rightSum += probs[t * numClasses + rightLabel];
      }
      newLabel = leftSum >= rightSum ? leftLabel : rightLabel;
    } else if (hasLeft) {
      newLabel = runs[shortestIdx - 1].label;
    } else {
      newLabel = runs[shortestIdx + 1].label;
    }

    run.label = newLabel;
    runs = mergeAdjacentRuns(runs);
  }

  for (const run of runs) {
    for (let t = run.start; t < run.end; t++) {
      preds[t] = run.label;
    }
  }
  return preds;
}

/**
 * Optional "Complete Surgery Mode" Soft-Viterbi DP decoder.
 * Operates in log-probability space with `weight * logTrans`, `weight * logStart`,
 * and `weight * logEnd` over clamped `Math.log(Math.max(prob, 1e-7))`.
 */
export function decodeSoftViterbi(
  probs: Float32Array,
  T: number,
  numClasses: number,
  viterbi: ViterbiConfig,
): Int32Array {
  const preds = new Int32Array(T);
  if (T === 0) return preds;

  const { weight, logTrans, logStart, logEnd } = viterbi;
  const backptr = new Int32Array(T * numClasses);
  let prevDp = new Float64Array(numClasses);
  let currDp = new Float64Array(numClasses);

  // t = 0
  for (let c = 0; c < numClasses; c++) {
    prevDp[c] = Math.log(Math.max(probs[c], 1e-7)) + weight * logStart[c];
  }

  // t = 1 .. T - 1
  for (let t = 1; t < T; t++) {
    const pBase = t * numClasses;
    const bBase = t * numClasses;
    for (let c = 0; c < numClasses; c++) {
      const emit = Math.log(Math.max(probs[pBase + c], 1e-7));
      let bestPrev = 0;
      let bestVal = -Infinity;
      for (let p = 0; p < numClasses; p++) {
        const val = prevDp[p] + weight * logTrans[p][c];
        if (val > bestVal) {
          bestVal = val;
          bestPrev = p;
        }
      }
      currDp[c] = emit + bestVal;
      backptr[bBase + c] = bestPrev;
    }
    const tmp = prevDp;
    prevDp = currDp;
    currDp = tmp;
  }

  // Terminal step with logEnd
  let bestLast = 0;
  let bestLastVal = -Infinity;
  for (let c = 0; c < numClasses; c++) {
    const val = prevDp[c] + weight * logEnd[c];
    if (val > bestLastVal) {
      bestLastVal = val;
      bestLast = c;
    }
  }

  preds[T - 1] = bestLast;
  for (let t = T - 1; t > 0; t--) {
    preds[t - 1] = backptr[t * numClasses + preds[t]];
  }
  return preds;
}

/**
 * Convert per-bin predicted class IDs and probabilities into contiguous PhaseChapters.
 * Matches `expectedHysteresisChapters` / `expectedViterbiChapters` in `phase_parity_fixtures.json`.
 */
export function predsToChapters(
  preds: ArrayLike<number>,
  probs: Float32Array,
  timestampsSec: ArrayLike<number>,
  phases: readonly PhaseClassMeta[],
  binSeconds = 3,
): PhaseChapter[] {
  const numClasses = phases.length;
  const runs = rleEncode(preds);
  return runs.map((run) => {
    const meta = phases[run.label];
    let confSum = 0;
    for (let t = run.start; t < run.end; t++) {
      confSum += probs[t * numClasses + run.label];
    }
    const meanConf = confSum / Math.max(1, run.end - run.start);
    return {
      phaseId: meta.id,
      phaseKey: meta.key,
      phaseLabel: meta.label,
      color: meta.color,
      startSec: timestampsSec[run.start],
      endSec: timestampsSec[run.end - 1] + binSeconds,
      confidence: Number(meanConf.toFixed(4)),
    };
  });
}

/** Find the phase chapter covering `timestampSec` (if any). */
export function findChapterAtTimestamp(
  chapters: readonly PhaseChapter[],
  timestampSec: number,
): PhaseChapter | null {
  for (let i = 0; i < chapters.length; i++) {
    const ch = chapters[i];
    if (timestampSec >= ch.startSec && timestampSec < ch.endSec) {
      return ch;
    }
  }
  return null;
}

/** Attach hex colors from `ProcedurePhaseMeta` onto precomputed demo chapters (which omit `color`). */
export function hydrateChapterColors(
  chapters: readonly PhaseChapter[],
  phases: readonly PhaseClassMeta[],
): PhaseChapter[] {
  const colorById = new Map(phases.map((p) => [p.id, p.color]));
  return chapters.map((ch) => ({
    ...ch,
    color: ch.color ?? colorById.get(ch.phaseId) ?? "#0090d0",
  }));
}
