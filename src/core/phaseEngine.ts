import { fetchCachedBinary } from "./assets.ts";
import { loadOrt, type OrtInferenceSession } from "./ortLoader.ts";
import {
  classifyProcedureFromProbs,
  concatValidBins,
  decodeHysteresis,
  decodeSoftViterbi,
  predsToChapters,
} from "./phaseMath.ts";
import type {
  Binned3sSegment,
  PhaseChapter,
  PhaseMeta,
  ProcedureDetectionResult,
  ProcedurePhaseMeta,
} from "./phaseTypes.ts";

/**
 * Lazy WASM-only ONNX runner for Procedure Type Detection (`procedure_cls.onnx`, 2.73 MB)
 * and modular per-procedure Surgical Phase Recognition (`phase_<proc>.onnx`, ~3.95 MB each).
 *
 * Uses `executionProviders: ["wasm"]` exclusively (100-180 ms for a 1-hr surgery,
 * zero WebGPU shader compile overhead, works on every browser).
 */
export class PhaseInferenceEngine {
  private procSessionPromise: Promise<OrtInferenceSession> | null = null;
  private phaseSessionPromises = new Map<string, Promise<OrtInferenceSession>>();

  private getProcedureSession(
    meta: PhaseMeta,
    onStatus?: (msg: string) => void,
  ): Promise<OrtInferenceSession> {
    if (!this.procSessionPromise) {
      this.procSessionPromise = (async () => {
        try {
          const cls = meta.procedureClassifier;
          onStatus?.(
            `Loading procedure detector (${(cls.bytes / 1e6).toFixed(1)} MB)...`,
          );
          const [bytes, ort] = await Promise.all([
            fetchCachedBinary(cls.path, cls.bytes, (p) => {
              if (!p.fromCache) {
                onStatus?.(
                  `Downloading procedure detector (${Math.round(p.progress * 100)}%)...`,
                );
              }
            }),
            loadOrt(),
          ]);
          onStatus?.("Initializing procedure detector (WASM)...");
          return await ort.InferenceSession.create(bytes, {
            executionProviders: ["wasm"],
          });
        } catch (err) {
          this.procSessionPromise = null;
          throw err;
        }
      })();
    }
    return this.procSessionPromise;
  }

  private getPhaseSession(
    procMeta: ProcedurePhaseMeta,
    onStatus?: (msg: string) => void,
  ): Promise<OrtInferenceSession> {
    let existing = this.phaseSessionPromises.get(procMeta.key);
    if (!existing) {
      existing = (async () => {
        try {
          const m = procMeta.model;
          onStatus?.(
            `Loading ${procMeta.shortTitle} phase model (${(m.bytes / 1e6).toFixed(1)} MB)...`,
          );
          const [bytes, ort] = await Promise.all([
            fetchCachedBinary(m.path, m.bytes, (p) => {
              if (!p.fromCache) {
                onStatus?.(
                  `Downloading ${procMeta.shortTitle} phase model (${Math.round(p.progress * 100)}%)...`,
                );
              }
            }),
            loadOrt(),
          ]);
          onStatus?.(`Initializing ${procMeta.shortTitle} phase model (WASM)...`);
          return await ort.InferenceSession.create(bytes, {
            executionProviders: ["wasm"],
          });
        } catch (err) {
          this.phaseSessionPromises.delete(procMeta.key);
          throw err;
        }
      })();
      this.phaseSessionPromises.set(procMeta.key, existing);
    }
    return existing;
  }

  /** Detect procedure type (6 supported surgical procedures or OOD `"other"`). */
  async detectProcedure(
    segments: readonly Binned3sSegment[],
    meta: PhaseMeta,
    onStatus?: (msg: string) => void,
  ): Promise<ProcedureDetectionResult> {
    const { features, validCount } = concatValidBins(segments, meta.visionDim);
    if (validCount === 0) {
      return classifyProcedureFromProbs(
        [0, 0, 0, 0, 0, 0, 1],
        meta.procedureClassifier,
      );
    }

    const [session, ort] = await Promise.all([
      this.getProcedureSession(meta, onStatus),
      loadOrt(),
    ]);

    onStatus?.("Detecting procedure type...");
    const inName = session.inputNames[0];
    const outputs = await session.run({
      [inName]: new ort.Tensor("float32", features, [validCount, meta.visionDim]),
    });

    const probsTensor = outputs["probs"] ?? outputs[session.outputNames[0]];
    const probsData = probsTensor.data as Float32Array;
    return classifyProcedureFromProbs(probsData, meta.procedureClassifier);
  }

  /**
   * Run modular per-procedure phase recognition independently on each contiguous 3s segment.
   * Returns BOTH default (hysteresis) and Complete Surgery Mode (Soft-Viterbi) chapters so
   * toggling Complete Surgery Mode is instantaneous with zero re-inference.
   */
  async recognizePhases(
    segments: readonly Binned3sSegment[],
    procMeta: ProcedurePhaseMeta,
    meta: PhaseMeta,
    onStatus?: (msg: string) => void,
  ): Promise<{
    chaptersDefault: PhaseChapter[];
    chaptersCompleteSurgery: PhaseChapter[];
  }> {
    if (segments.length === 0) {
      return { chaptersDefault: [], chaptersCompleteSurgery: [] };
    }

    const [session, ort] = await Promise.all([
      this.getPhaseSession(procMeta, onStatus),
      loadOrt(),
    ]);

    onStatus?.(`Recognizing ${procMeta.shortTitle} surgical phases...`);
    const inName = session.inputNames[0];
    const outName = session.outputNames.includes("phase_probs")
      ? "phase_probs"
      : session.outputNames[0];
    const numClasses = procMeta.phases.length;

    const chaptersDefault: PhaseChapter[] = [];
    const chaptersCompleteSurgery: PhaseChapter[] = [];

    for (const seg of segments) {
      if (seg.T === 0) continue;
      const outputs = await session.run({
        [inName]: new ort.Tensor("float32", seg.features, [seg.T, meta.visionDim]),
      });
      const probs = Float32Array.from(outputs[outName].data as Float32Array);

      const hystPreds = decodeHysteresis(
        probs,
        seg.T,
        numClasses,
        meta.minSegmentBins,
      );
      chaptersDefault.push(
        ...predsToChapters(
          hystPreds,
          probs,
          seg.timestampsSec,
          procMeta.phases,
          meta.binSeconds,
        ),
      );

      const vitPreds = decodeSoftViterbi(probs, seg.T, numClasses, procMeta.viterbi);
      chaptersCompleteSurgery.push(
        ...predsToChapters(
          vitPreds,
          probs,
          seg.timestampsSec,
          procMeta.phases,
          meta.binSeconds,
        ),
      );
    }

    return { chaptersDefault, chaptersCompleteSurgery };
  }
}
