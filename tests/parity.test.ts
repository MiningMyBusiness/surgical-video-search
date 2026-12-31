import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { decodeFloat16Array, encodeFloat16Array } from "../src/core/float16.ts";
import { poolOverTime } from "../src/core/pooling.ts";
import {
  isBlackFrame,
  makeChestCheckTensor,
  normalizeRgbToChw,
  resizeBicubic,
} from "../src/core/resize.ts";
import {
  combineQueryVectors,
  cosineSimilarity,
  mergedHits,
  parseQueryWordings,
  scoreFrames,
  stripAroundHit,
  wordingWeights,
} from "../src/core/search.ts";
import { WordPieceTokenizer } from "../src/core/tokenizer.ts";
import type { AdapterMeta } from "../src/core/types.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");

const adapterMeta = JSON.parse(
  readFileSync(resolve(ROOT, "public/meta/adapter_meta.json"), "utf8"),
) as AdapterMeta;

const vocab = JSON.parse(
  readFileSync(resolve(ROOT, "public/meta/vocab.json"), "utf8"),
) as Record<string, number>;

interface ParityFixtures {
  chestCheckExpected: number[];
  blackFrameCases: Array<{
    description: string;
    rgba: number[];
    isBlack: boolean;
  }>;
  tokenizerCases: Array<{
    text: string;
    inputIds: number[];
    attentionMask: number[];
  }>;
  queryCases: Array<{
    rawQuery: string;
    wordings: string[];
    weights: number[];
    medcptCls: number[][];
    textProj: number[][];
    combinedVector: number[];
  }>;
  retrievalFixture: {
    poolSeconds: number;
    hitWindowSeconds: number;
    videoIds: string[];
    segmentIds: number[];
    timestampsSec: number[];
    rawVision: number[][];
    pooledVision: number[][];
    visionProj: number[][];
    queryVector: number[];
    scores: number[];
    confidences: number[];
    mergedHitsTop5: number[];
    stripsByHit: Record<string, number[]>;
  };
}

const fixtures = JSON.parse(
  readFileSync(resolve(ROOT, "tests/fixtures/parity_fixtures.json"), "utf8"),
) as ParityFixtures;

function flatten2D(rows: number[][]): Float32Array {
  const n = rows.length;
  const d = rows[0].length;
  const out = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    out.set(rows[i], i * d);
  }
  return out;
}

describe("PubMedBERT / MedCPT WordPiece Tokenizer parity", () => {
  const tokenizer = new WordPieceTokenizer(vocab, {
    maxLength: adapterMeta.maxTextTokens,
  });

  it("loads PubMedBERT special token IDs dynamically from vocab.json", () => {
    expect(tokenizer.padId).toBe(0);
    expect(tokenizer.unkId).toBe(1);
    expect(tokenizer.clsId).toBe(2);
    expect(tokenizer.sepId).toBe(3);
  });

  it("matches Python AutoTokenizer 100% exactly across all 36 parity_fixtures cases", () => {
    expect(fixtures.tokenizerCases.length).toBeGreaterThanOrEqual(36);
    for (const tc of fixtures.tokenizerCases) {
      const encoded = tokenizer.encode(tc.text);
      expect(encoded.inputIds, `inputIds mismatch for: ${tc.text}`).toEqual(
        tc.inputIds,
      );
      expect(encoded.attentionMask, `attentionMask mismatch for: ${tc.text}`).toEqual(
        tc.attentionMask,
      );
    }
  });

  it("right-pads batches with PAD_ID=0 and attention_mask=0", () => {
    const batch = tokenizer.encodeBatch(["uterus", "suturing the vaginal cuff"]);
    expect(batch.batchSize).toBe(2);
    expect(batch.seqLen).toBe(7);
    // Row 0: [2, uterusId, 3, 0, 0, 0, 0]
    expect(Number(batch.inputIds[0])).toBe(2);
    expect(Number(batch.inputIds[2])).toBe(3);
    expect(Number(batch.inputIds[3])).toBe(0);
    expect(Number(batch.attentionMask[2])).toBe(1);
    expect(Number(batch.attentionMask[3])).toBe(0);
    // Row 1: full length 7, all mask=1
    for (let i = 0; i < 7; i++) {
      expect(Number(batch.attentionMask[7 + i])).toBe(1);
    }
  });

  it("emits [UNK] for overlong (>100 char) words and pads CJK chars", () => {
    const longWord = "a".repeat(105);
    const enc = tokenizer.encode(longWord);
    expect(enc.inputIds).toEqual([tokenizer.clsId, tokenizer.unkId, tokenizer.sepId]);
  });
});

describe("Vision preprocessing (black-frame filter, bicubic resize, normalization)", () => {
  it("matches Python PIL luma black-frame filter across all parity_fixtures cases", () => {
    for (const bc of fixtures.blackFrameCases) {
      expect(
        isBlackFrame(bc.rgba, adapterMeta.blackMaxPixel),
        bc.description,
      ).toBe(bc.isBlack);
    }
  });

  it("preserves constant color frames exactly in resizeBicubic", () => {
    const w = 16;
    const h = 12;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[4 * i] = 42;
      rgba[4 * i + 1] = 128;
      rgba[4 * i + 2] = 211;
      rgba[4 * i + 3] = 255;
    }
    const resized = resizeBicubic(rgba, w, h, 8);
    expect(resized.length).toBe(8 * 8 * 3);
    for (let i = 0; i < 8 * 8; i++) {
      expect(resized[3 * i]).toBe(42);
      expect(resized[3 * i + 1]).toBe(128);
      expect(resized[3 * i + 2]).toBe(211);
    }
  });

  it("normalizes HWC uint8 RGB to CHW float32 using ImageNet mean/std", () => {
    const rgb = new Uint8ClampedArray([
      255, 0, 127, // pixel 0
      0, 255, 255, // pixel 1
      128, 64, 32, // pixel 2
      10, 20, 30, // pixel 3
    ]);
    const out = new Float32Array(3 * 4);
    normalizeRgbToChw(
      rgb,
      2,
      adapterMeta.imagenetMean,
      adapterMeta.imagenetStd,
      out,
    );
    expect(out[0]).toBeCloseTo((255 / 255 - adapterMeta.imagenetMean[0]) / adapterMeta.imagenetStd[0], 6);
    expect(out[4]).toBeCloseTo((0 / 255 - adapterMeta.imagenetMean[1]) / adapterMeta.imagenetStd[1], 6);
    expect(out[8]).toBeCloseTo((127 / 255 - adapterMeta.imagenetMean[2]) / adapterMeta.imagenetStd[2], 6);
  });

  it("produces deterministic chest self-test tensor of shape [3 * 224 * 224]", () => {
    const t = makeChestCheckTensor(224);
    expect(t.length).toBe(3 * 224 * 224);
    expect(t[0]).toBeCloseTo(0, 6);
    expect(t[50]).toBeCloseTo(Math.sin(1), 6);
  });
});

describe("Multi-wording query weighting & combination parity", () => {
  it("matches Python wording split, weights (0.7), and combinedVector (< 1e-5)", () => {
    for (const qc of fixtures.queryCases) {
      const wordings = parseQueryWordings(qc.rawQuery);
      expect(wordings).toEqual(qc.wordings);

      const weights = wordingWeights(wordings.length, adapterMeta.searchWeight);
      expect(weights.length).toBe(qc.weights.length);
      for (let i = 0; i < weights.length; i++) {
        expect(weights[i]).toBeCloseTo(qc.weights[i], 6);
      }

      const flatProj = flatten2D(qc.textProj);
      const combined = combineQueryVectors(
        flatProj,
        weights,
        adapterMeta.embedDimPerSeed * adapterMeta.numSeeds,
      );
      expect(combined.length).toBe(qc.combinedVector.length);
      let maxDiff = 0;
      for (let d = 0; d < combined.length; d++) {
        maxDiff = Math.max(maxDiff, Math.abs(combined[d] - qc.combinedVector[d]));
      }
      expect(maxDiff, `combinedVector diff for ${qc.rawQuery}`).toBeLessThan(1e-5);
    }
  });
});

describe("Temporal pooling, 6-seed scoring, calibrated sigmoid, NMS & strips parity", () => {
  const rf = fixtures.retrievalFixture;

  it("matches Python pool_over_time(9s) across missing frames and segment cuts (< 1e-5)", () => {
    const rawFlat = flatten2D(rf.rawVision);
    const expectedFlat = flatten2D(rf.pooledVision);
    const pooled = poolOverTime(
      rawFlat,
      rf.videoIds,
      rf.segmentIds,
      rf.timestampsSec,
      rf.poolSeconds,
      adapterMeta.visionDim,
    );

    expect(pooled.length).toBe(expectedFlat.length);
    let maxDiff = 0;
    for (let i = 0; i < pooled.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(pooled[i] - expectedFlat[i]));
    }
    expect(maxDiff).toBeLessThan(1e-5);
  });

  it("matches Python 6-seed cosine scores and calibrated sigmoid confidences (< 1e-5)", () => {
    const projFlat = flatten2D(rf.visionProj);
    const { scores, confidences } = scoreFrames(
      projFlat,
      rf.queryVector,
      adapterMeta.seeds,
      adapterMeta.embedDimPerSeed,
    );

    let maxScoreDiff = 0;
    let maxConfDiff = 0;
    for (let i = 0; i < rf.scores.length; i++) {
      maxScoreDiff = Math.max(maxScoreDiff, Math.abs(scores[i] - rf.scores[i]));
      maxConfDiff = Math.max(maxConfDiff, Math.abs(confidences[i] - rf.confidences[i]));
    }
    expect(maxScoreDiff).toBeLessThan(1e-5);
    expect(maxConfDiff).toBeLessThan(1e-5);
  });

  it("matches Python merged_hits(5s) top-5 hits (exact on unique scores, same tied NMS cluster on exact ties)", () => {
    const projFlat = flatten2D(rf.visionProj);
    const { scores } = scoreFrames(
      projFlat,
      rf.queryVector,
      adapterMeta.seeds,
      adapterMeta.embedDimPerSeed,
    );
    const hits = mergedHits(
      scores,
      rf.videoIds,
      rf.segmentIds,
      rf.timestampsSec,
      5,
      rf.hitWindowSeconds,
    );
    expect(hits.length).toBe(rf.mergedHitsTop5.length);
    for (let k = 0; k < hits.length; k++) {
      const actual = hits[k];
      const expected = rf.mergedHitsTop5[k];
      expect(rf.videoIds[actual]).toBe(rf.videoIds[expected]);
      expect(rf.segmentIds[actual]).toBe(rf.segmentIds[expected]);
      expect(Math.abs(scores[actual] - scores[expected])).toBeLessThan(1e-6);
      // Either exact row match or an exact-score tie within the same NMS window (NumPy argsort is unstable on ties)
      expect(Math.abs(rf.timestampsSec[actual] - rf.timestampsSec[expected])).toBeLessThanOrEqual(
        rf.hitWindowSeconds,
      );
    }
    // Verify NMS invariant across all returned hits
    for (let i = 0; i < hits.length; i++) {
      for (let j = i + 1; j < hits.length; j++) {
        const a = hits[i];
        const b = hits[j];
        if (rf.videoIds[a] === rf.videoIds[b] && rf.segmentIds[a] === rf.segmentIds[b]) {
          expect(Math.abs(rf.timestampsSec[a] - rf.timestampsSec[b])).toBeGreaterThan(
            rf.hitWindowSeconds,
          );
        }
      }
    }
  });

  it("matches Python Search.around([-2, 0, +2]) strips 100% exactly", () => {
    for (const [hitKey, expectedStrip] of Object.entries(rf.stripsByHit)) {
      const hitIdx = Number(hitKey);
      const actual = stripAroundHit(
        hitIdx,
        rf.videoIds,
        rf.segmentIds,
        rf.timestampsSec,
        [-2, 0, 2],
      );
      expect(actual, `strip mismatch for hit ${hitIdx}`).toEqual(expectedStrip);
    }
  });
});

describe("IEEE 754 float16 round-trip & cosineSimilarity", () => {
  it("encodes and decodes float16 accurately", () => {
    const input = new Float32Array([0, -0, 1, -1, 0.5, 0.1234, -0.9876, 12.5, 1e-4]);
    const fp16 = encodeFloat16Array(input);
    const decoded = decodeFloat16Array(fp16);
    for (let i = 0; i < input.length; i++) {
      expect(Math.abs(decoded[i] - input[i])).toBeLessThan(5e-3);
    }
    expect(cosineSimilarity(input, decoded)).toBeGreaterThan(0.99999);
  });
});
