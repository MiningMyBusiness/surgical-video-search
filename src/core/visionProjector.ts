import { fetchCachedBinary } from "./assets.ts";
import { loadOrt, runWasmExclusive, type OrtInferenceSession } from "./ortLoader.ts";
import { poolOverTime } from "./pooling.ts";
import type { AdapterMeta } from "./types.ts";

let adapterVisionSessionPromise: Promise<OrtInferenceSession> | null = null;

async function getAdapterVisionSession(
  meta: AdapterMeta,
  onDownloadProgress?: (progress: number) => void,
): Promise<OrtInferenceSession> {
  if (!adapterVisionSessionPromise) {
    adapterVisionSessionPromise = (async () => {
      try {
        const [bytes, ort] = await Promise.all([
          fetchCachedBinary(
            meta.models.adapterVision.path,
            meta.models.adapterVision.bytes,
            (p) => onDownloadProgress?.(p.progress),
            undefined,
            meta.models.adapterVision.sha256,
          ),
          loadOrt(),
        ]);
        return await runWasmExclusive(() =>
          ort.InferenceSession.create(bytes, {
            executionProviders: ["wasm"],
          }),
        );
      } catch (err) {
        adapterVisionSessionPromise = null;
        throw err;
      }
    })();
  }
  return adapterVisionSessionPromise;
}

/**
 * Apply 9-second centered temporal pooling + `adapter_vision.onnx` projection
 * to raw 1536-d `chest` features for a single video case.
 *
 * Runs in < 25 ms per hour of video on WASM SIMD, allowing local videos persisted
 * as raw 1536-d features to hot-swap adapters without re-running ConvNeXt.
 */
export async function poolAndProjectVision(
  rawVision: Float32Array,
  caseId: string,
  segmentIds: ArrayLike<number>,
  timestampsSec: ArrayLike<number>,
  meta: AdapterMeta,
  onDownloadProgress?: (progress: number) => void,
): Promise<Float32Array> {
  const n = timestampsSec.length;
  if (n === 0) return new Float32Array(0);

  const videoIds = new Array<string>(n).fill(caseId);
  const pooled = poolOverTime(
    rawVision,
    videoIds,
    segmentIds,
    timestampsSec,
    meta.poolSeconds,
    meta.visionDim,
  );

  const [session, ort] = await Promise.all([
    getAdapterVisionSession(meta, onDownloadProgress),
    loadOrt(),
  ]);

  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  const totalDim = meta.embedDimPerSeed * meta.numSeeds;
  const out = new Float32Array(n * totalDim);

  // Run in chunks of 1024 frames to keep peak WASM scratch memory small on multi-hour surgeries
  const CHUNK = 1024;
  for (let start = 0; start < n; start += CHUNK) {
    const end = Math.min(n, start + CHUNK);
    const count = end - start;
    const slice = pooled.subarray(start * meta.visionDim, end * meta.visionDim);
    await runWasmExclusive(async () => {
      const inTensor = new ort.Tensor("float32", slice, [count, meta.visionDim]);
      try {
        const res = await session.run({ [inName]: inTensor });
        try {
          const proj = res[outName].data as Float32Array;
          out.set(proj, start * totalDim);
        } finally {
          for (const t of Object.values(res)) t.dispose?.();
        }
      } finally {
        inTensor.dispose?.();
      }
    });
  }

  return out;
}
