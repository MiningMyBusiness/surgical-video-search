import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  binFeatures3s,
  classifyProcedureFromProbs,
  decodeHysteresis,
  decodeSoftViterbi,
  predsToChapters,
} from "../src/core/phaseMath.ts";
import type { PhaseChapter, PhaseMeta } from "../src/core/phaseTypes.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");

const phaseMeta = JSON.parse(
  readFileSync(resolve(ROOT, "public/meta/phase_meta.json"), "utf8"),
) as PhaseMeta;

interface PhaseParityFixtures {
  version: string;
  maxProbDiff: number;
  binningCase: {
    dim: number;
    binSeconds: number;
    maxSegmentGapSeconds: number;
    inputTimestampsSec: number[];
    inputSegmentIds: number[];
    inputFeatures: number[][];
    expectedSegments: Array<{
      segmentId: number;
      t0Sec: number;
      timestampsSec: number[];
      validMask: boolean[];
      features: number[][];
    }>;
  };
  procedureCases: Array<{
    name: string;
    T: number;
    features: number[][] | null;
    fullFixture: boolean;
    expectedProbs: number[];
    expectedLogits: number[];
    expectedAttn: number[];
    expectedVerdict: string;
    expectedSupportedConfidence: number;
  }>;
  phaseCases: Record<
    string,
    {
      shortClip: {
        T: number;
        features: number[][];
        expectedProbs: number[][];
      };
      postProcessing120: {
        T: number;
        probs: number[][];
        expectedHysteresisPreds: number[];
        expectedHysteresisChapters: PhaseChapter[];
        expectedViterbiPreds: number[];
        expectedViterbiChapters: PhaseChapter[];
      };
    }
  >;
}

const fixtures = JSON.parse(
  readFileSync(resolve(ROOT, "tests/fixtures/phase_parity_fixtures.json"), "utf8"),
) as PhaseParityFixtures;

function flatten2D(rows: number[][]): Float32Array {
  const n = rows.length;
  const d = rows[0].length;
  const out = new Float32Array(n * d);
  for (let i = 0; i < n; i++) out.set(rows[i], i * d);
  return out;
}

describe("3-second segment binning parity (binningCase)", () => {
  it("matches Python segment splits, validMask, timestampsSec, and interpolated features (< 1e-5)", () => {
    const bc = fixtures.binningCase;
    const flatIn = flatten2D(bc.inputFeatures);
    const segs = binFeatures3s(flatIn, bc.inputTimestampsSec, bc.inputSegmentIds, {
      dim: bc.dim,
      binSeconds: bc.binSeconds,
      maxSegmentGapSeconds: bc.maxSegmentGapSeconds,
    });

    expect(segs.length).toBe(bc.expectedSegments.length);
    for (let s = 0; s < segs.length; s++) {
      const actual = segs[s];
      const exp = bc.expectedSegments[s];
      expect(actual.segmentId).toBe(exp.segmentId);
      expect(actual.t0Sec).toBe(exp.t0Sec);
      expect(Array.from(actual.timestampsSec)).toEqual(exp.timestampsSec);
      expect(Array.from(actual.validMask).map((v) => v === 1)).toEqual(exp.validMask);

      const expFlat = flatten2D(exp.features);
      expect(actual.features.length).toBe(expFlat.length);
      let maxDiff = 0;
      for (let i = 0; i < expFlat.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(actual.features[i] - expFlat[i]));
      }
      expect(maxDiff, `segment ${s} feature diff`).toBeLessThan(1e-5);
    }
  });
});

describe("Procedure OOD decision rule parity (procedureCases + demoCases)", () => {
  it("matches expectedVerdict and expectedSupportedConfidence across all procedureCases", () => {
    for (const pc of fixtures.procedureCases) {
      const res = classifyProcedureFromProbs(
        pc.expectedProbs,
        phaseMeta.procedureClassifier,
      );
      expect(res.detectedProcedure, pc.name).toBe(pc.expectedVerdict);
      expect(Math.abs(res.confidence - pc.expectedSupportedConfidence)).toBeLessThan(1e-4);
    }
  });

  it("classifies supported procedure above oodThreshold and rejects below oodThreshold", () => {
    const highHyst = [0.001, 0.991, 0.001, 0.001, 0.001, 0.001, 0.004];
    const resHigh = classifyProcedureFromProbs(highHyst, phaseMeta.procedureClassifier);
    expect(resHigh.detectedProcedure).toBe("hysterectomy");
    expect(resHigh.isSupported).toBe(true);

    const lowHyst = [0.01, 0.92, 0.01, 0.01, 0.01, 0.01, 0.03];
    const resLow = classifyProcedureFromProbs(lowHyst, phaseMeta.procedureClassifier);
    expect(resLow.detectedProcedure).toBe("other");
    expect(resLow.isSupported).toBe(false);
  });
});

describe("Phase post-processing parity across all 6 procedures (Hysteresis & Soft-Viterbi)", () => {
  for (const proc of phaseMeta.procedures) {
    const pCase = fixtures.phaseCases[proc.key];
    const pp = pCase.postProcessing120;
    const flatProbs = flatten2D(pp.probs);
    const numClasses = proc.phases.length;
    const timestamps = Int32Array.from({ length: pp.T }, (_, k) => k * phaseMeta.binSeconds);

    it(`${proc.key}: matches Python hysteresis predictions and chapters 100% exactly`, () => {
      const preds = decodeHysteresis(
        flatProbs,
        pp.T,
        numClasses,
        phaseMeta.minSegmentBins,
      );
      expect(Array.from(preds)).toEqual(pp.expectedHysteresisPreds);

      const chapters = predsToChapters(
        preds,
        flatProbs,
        timestamps,
        proc.phases,
        phaseMeta.binSeconds,
      );
      expect(chapters.length).toBe(pp.expectedHysteresisChapters.length);
      for (let i = 0; i < chapters.length; i++) {
        expect(chapters[i].phaseId).toBe(pp.expectedHysteresisChapters[i].phaseId);
        expect(chapters[i].phaseKey).toBe(pp.expectedHysteresisChapters[i].phaseKey);
        expect(chapters[i].phaseLabel).toBe(pp.expectedHysteresisChapters[i].phaseLabel);
        expect(chapters[i].startSec).toBe(pp.expectedHysteresisChapters[i].startSec);
        expect(chapters[i].endSec).toBe(pp.expectedHysteresisChapters[i].endSec);
        expect(
          Math.abs(chapters[i].confidence - pp.expectedHysteresisChapters[i].confidence),
        ).toBeLessThan(1e-3);
      }
    });

    it(`${proc.key}: matches Python Soft-Viterbi predictions and chapters 100% exactly`, () => {
      const preds = decodeSoftViterbi(flatProbs, pp.T, numClasses, proc.viterbi);
      expect(Array.from(preds)).toEqual(pp.expectedViterbiPreds);

      const chapters = predsToChapters(
        preds,
        flatProbs,
        timestamps,
        proc.phases,
        phaseMeta.binSeconds,
      );
      expect(chapters.length).toBe(pp.expectedViterbiChapters.length);
      for (let i = 0; i < chapters.length; i++) {
        expect(chapters[i].phaseId).toBe(pp.expectedViterbiChapters[i].phaseId);
        expect(chapters[i].phaseKey).toBe(pp.expectedViterbiChapters[i].phaseKey);
        expect(chapters[i].phaseLabel).toBe(pp.expectedViterbiChapters[i].phaseLabel);
        expect(chapters[i].startSec).toBe(pp.expectedViterbiChapters[i].startSec);
        expect(chapters[i].endSec).toBe(pp.expectedViterbiChapters[i].endSec);
        expect(
          Math.abs(chapters[i].confidence - pp.expectedViterbiChapters[i].confidence),
        ).toBeLessThan(1e-3);
      }
    });
  }
});
