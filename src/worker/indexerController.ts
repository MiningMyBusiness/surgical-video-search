import { recordDeviceBenchmark } from "../core/benchmark.ts";
import { decodeFloat16Buffer, encodeFloat16Array } from "../core/float16.ts";
import { binFeatures3s } from "../core/phaseMath.ts";
import type { Binned3sSegment, StoredBinned3sSegment } from "../core/phaseTypes.ts";
import type { AdapterMeta, IndexingProgress, LocalSpriteChunk, VideoCase } from "../core/types.ts";
import { poolAndProjectVision } from "../core/visionProjector.ts";
import {
  getLocalVideoByFingerprint,
  makeFileFingerprint,
  saveLocalVideo,
  titleFromFilename,
  type StoredLocalVideo,
} from "../storage/libraryStore.ts";
import type { WorkerInMessage, WorkerOutMessage } from "./indexer.worker.ts";

export interface IndexedVideoResult {
  videoCase: VideoCase;
  fromStoredIndex: boolean;
  selfTestCosine?: number;
  gpuName?: string;
}

function serializeBinned3s(segments: readonly Binned3sSegment[]): StoredBinned3sSegment[] {
  return segments.map((seg) => {
    const fp16 = encodeFloat16Array(seg.features);
    return {
      segmentId: seg.segmentId,
      t0Sec: seg.t0Sec,
      timestampsSec: seg.timestampsSec.buffer.slice(
        seg.timestampsSec.byteOffset,
        seg.timestampsSec.byteOffset + seg.timestampsSec.byteLength,
      ) as ArrayBuffer,
      validMask: seg.validMask.buffer.slice(
        seg.validMask.byteOffset,
        seg.validMask.byteOffset + seg.validMask.byteLength,
      ) as ArrayBuffer,
      featuresFp16: fp16.buffer.slice(
        fp16.byteOffset,
        fp16.byteOffset + fp16.byteLength,
      ) as ArrayBuffer,
      T: seg.T,
    };
  });
}

function deserializeBinned3s(stored: readonly StoredBinned3sSegment[]): Binned3sSegment[] {
  return stored.map((seg) => ({
    segmentId: seg.segmentId,
    t0Sec: seg.t0Sec,
    timestampsSec: new Int32Array(seg.timestampsSec.slice(0)),
    validMask: new Uint8Array(seg.validMask.slice(0)),
    features: decodeFloat16Buffer(seg.featuresFp16),
    T: seg.T,
  }));
}

/** Hydrate a StoredLocalVideo from IndexedDB into a searchable VideoCase (runs 9s pooling + adapter_vision.onnx). */
export async function hydrateStoredLocalVideo(
  record: StoredLocalVideo,
  meta: AdapterMeta,
  videoUrl: string | null = null,
  persisted = true,
  predecodedRawFeatures?: Float32Array,
  precomputedBinned3s?: Binned3sSegment[],
): Promise<VideoCase> {
  const rawFeatures =
    predecodedRawFeatures ?? decodeFloat16Buffer(record.rawFeaturesFp16);
  const timestampsSec = new Int32Array(record.timestampsSec.slice(0));
  const segmentIds = new Int32Array(record.segmentIds.slice(0));

  const visionProj = await poolAndProjectVision(
    rawFeatures,
    record.id,
    segmentIds,
    timestampsSec,
    meta,
  );

  const binned3s =
    precomputedBinned3s ??
    (record.binned3s && record.binned3s.length > 0
      ? deserializeBinned3s(record.binned3s)
      : binFeatures3s(rawFeatures, timestampsSec, segmentIds, {
          dim: meta.visionDim,
          binSeconds: 3,
          maxSegmentGapSeconds: 12,
        }));

  const localSprites: LocalSpriteChunk[] = record.spriteChunks.map((chunk) => ({
    objectUrl: URL.createObjectURL(chunk.blob),
    tileWidth: chunk.tileWidth,
    tileHeight: chunk.tileHeight,
    columns: chunk.columns,
    rows: chunk.rows,
    startFrameIdx: chunk.startFrameIdx,
    frameCount: chunk.frameCount,
  }));

  return {
    id: record.id,
    source: "local",
    title: record.title,
    procedure: record.procedure?.trim() || "local_video",
    durationSec: record.durationSec,
    videoUrl,
    requiresRelink: videoUrl === null,
    chapterStartsSec: [],
    frameCount: record.frameCount,
    timestampsSec,
    segmentIds,
    visionProj,
    binned3s,
    localSprites,
    localMeta: {
      fingerprint: record.fingerprint,
      fileName: record.fileName,
      fileSize: record.fileSize,
      lastModified: record.lastModified,
      width: record.width,
      height: record.height,
      codec: record.codec,
      createdAt: record.createdAt,
      droppedBlackFrames: record.droppedBlackFrames,
      persisted,
    },
  };
}

/**
 * Main-thread HTML5 <video> seek frame pump used ONLY if WebCodecs in the worker
 * cannot decode a file's codec. Seeks to `t + 0.001` s and transfers RGBA frames to worker.
 */
async function pumpHtml5Fallback(
  file: File,
  worker: Worker,
  signal: AbortSignal,
  durationLimitSec?: number,
): Promise<void> {
  if (signal.aborted) return;
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;

  const waitEvent = (name: string) =>
    new Promise<void>((resolve, reject) => {
      if (signal.aborted) {
        reject(new DOMException("Indexing cancelled.", "AbortError"));
        return;
      }
      const cleanup = () => {
        clearTimeout(timer);
        video.removeEventListener(name, onOk);
        video.removeEventListener("error", onErr);
        signal.removeEventListener("abort", onAbort);
      };
      const timer = globalThis.setTimeout(() => {
        cleanup();
        reject(new Error(`HTML5 video player timed out waiting for ${name}`));
      }, 20_000);
      const onOk = () => {
        cleanup();
        resolve();
      };
      const onErr = () => {
        cleanup();
        reject(new Error("The browser's HTML5 video player could not decode this file."));
      };
      const onAbort = () => {
        cleanup();
        reject(new DOMException("Indexing cancelled.", "AbortError"));
      };
      video.addEventListener(name, onOk, { once: true });
      video.addEventListener("error", onErr, { once: true });
      signal.addEventListener("abort", onAbort, { once: true });
    });

  try {
    await waitEvent("loadeddata");
    if (!video.videoWidth || !video.videoHeight) {
      throw new Error("The browser's video player reported empty video dimensions.");
    }

    const width = video.videoWidth;
    const height = video.videoHeight;
    const durationSec = durationLimitSec
      ? Math.min(video.duration, durationLimitSec)
      : video.duration;
    const totalSec = Math.max(1, Math.floor(durationSec));

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true, alpha: false });
    if (!ctx) throw new Error("2D canvas context unavailable for video fallback.");

    for (let s = 0; s < totalSec; s++) {
      if (signal.aborted) return;
      const seekDone = waitEvent("seeked");
      video.currentTime = s + 0.001;
      await seekDone;
      if (signal.aborted) return;

      ctx.drawImage(video, 0, 0, width, height);
      const imgData = ctx.getImageData(0, 0, width, height);
      const rgbaBuffer = imgData.data.buffer;

      const ack = new Promise<void>((resolve) => {
        const cleanup = () => {
          worker.removeEventListener("message", handler);
          signal.removeEventListener("abort", onAbort);
        };
        const handler = (ev: MessageEvent<WorkerOutMessage>) => {
          if (
            ev.data.type === "fallback-ready" ||
            ev.data.type === "error" ||
            ev.data.type === "cancelled"
          ) {
            cleanup();
            resolve();
          }
        };
        const onAbort = () => {
          cleanup();
          resolve();
        };
        worker.addEventListener("message", handler);
        signal.addEventListener("abort", onAbort, { once: true });
      });

      const msg: WorkerInMessage = {
        type: "fallback-frame",
        timestampSec: s,
        rgba: rgbaBuffer,
        width,
        height,
        processedSec: s + 1,
        totalSec,
      };
      worker.postMessage(msg, [rgbaBuffer]);
      await ack;
    }

    if (!signal.aborted) {
      worker.postMessage({ type: "fallback-finish" } satisfies WorkerInMessage);
    }
  } catch (err) {
    if (signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
      return;
    }
    worker.postMessage({
      type: "fallback-abort",
      reason: err instanceof Error ? err.message : String(err),
    } satisfies WorkerInMessage);
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

export class LocalVideoIndexer {
  private worker: Worker | null = null;
  private cancelController = new AbortController();

  cancel(): void {
    this.cancelController.abort();
    this.worker?.postMessage({ type: "cancel" } satisfies WorkerInMessage);
  }

  async indexFile(
    file: File,
    meta: AdapterMeta,
    onProgress: (update: IndexingProgress) => void,
    options?: {
      fileHandle?: FileSystemFileHandleLike;
      durationLimitSec?: number;
      persistIndex?: boolean;
      procedure?: string;
      existingSessionCase?: VideoCase;
    },
  ): Promise<IndexedVideoResult> {
    this.cancelController = new AbortController();
    const persistIndex = options?.persistIndex ?? false;
    const chosenProcedure = options?.procedure?.trim() || undefined;
    const fingerprint = makeFileFingerprint(file, meta.models.chest.sha256);

    // 0. Reuse in-memory session index if the same file was already indexed in this tab
    if (
      options?.existingSessionCase &&
      options.existingSessionCase.localMeta?.fingerprint === fingerprint &&
      !persistIndex
    ) {
      const reused = options.existingSessionCase;
      if (chosenProcedure) {
        reused.procedure = chosenProcedure;
      }
      if (!reused.videoUrl) {
        reused.videoUrl = URL.createObjectURL(file);
        reused.requiresRelink = false;
      }
      onProgress({
        stage: "done",
        message: `Reused active session index (${reused.frameCount} frames)`,
        progress: 1,
        validFrames: reused.frameCount,
        droppedBlackFrames: reused.localMeta?.droppedBlackFrames,
      });
      return { videoCase: reused, fromStoredIndex: true };
    }

    // 1. Check IndexedDB cache first (reuse if previously opted-in and saved for this exact file + model)
    try {
      const existing = await getLocalVideoByFingerprint(fingerprint);
      if (existing) {
        onProgress({
          stage: "projecting",
          message: "Found saved on-device index; projecting embeddings...",
          progress: 0.9,
        });
        if (chosenProcedure && chosenProcedure !== existing.procedure) {
          existing.procedure = chosenProcedure;
          await saveLocalVideo(existing).catch(() => {});
        }
        const videoUrl = URL.createObjectURL(file);
        const videoCase = await hydrateStoredLocalVideo(existing, meta, videoUrl, true);
        onProgress({
          stage: "done",
          message: `Loaded saved index (${existing.frameCount} frames)`,
          progress: 1,
          validFrames: existing.frameCount,
          droppedBlackFrames: existing.droppedBlackFrames,
        });
        return { videoCase, fromStoredIndex: true };
      }
    } catch {
      // IndexedDB unavailable — proceed with in-memory indexing
    }

    const decodeWallStart = performance.now();
    let decodeStartMs: number | null = null;
    let lastMeasuredFps: number | null = null;

    // 2. Spawn dedicated module Web Worker for streaming WebGPU indexing
    const worker = new Worker(new URL("./indexer.worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker = worker;

    const workerResult = await new Promise<
      Extract<WorkerOutMessage, { type: "complete" }>
    >((resolve, reject) => {
      worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
        const msg = ev.data;
        if (msg.type === "progress") {
          if (msg.update.stage === "decoding" && decodeStartMs === null) {
            decodeStartMs = performance.now();
          }
          if (typeof msg.update.fps === "number" && msg.update.fps > 0) {
            lastMeasuredFps = msg.update.fps;
          }
          onProgress(msg.update);
        } else if (msg.type === "need-player-fallback") {
          onProgress({
            stage: "decoding",
            message: `WebCodecs skipped (${msg.reason}); switching to HTML5 player fallback...`,
            progress: 0.32,
          });
          void pumpHtml5Fallback(
            file,
            worker,
            this.cancelController.signal,
            options?.durationLimitSec,
          );
        } else if (msg.type === "complete") {
          resolve(msg);
        } else if (msg.type === "cancelled") {
          reject(new Error("Indexing cancelled."));
        } else if (msg.type === "error") {
          reject(new Error(msg.message));
        }
      };
      worker.onerror = (err) => {
        reject(new Error(err.message || "Video indexing worker crashed."));
      };

      const startMsg: WorkerInMessage = {
        type: "start",
        file,
        meta,
        durationLimitSec: options?.durationLimitSec,
      };
      worker.postMessage(startMsg);
    }).finally(() => {
      worker.terminate();
      if (this.worker === worker) this.worker = null;
    });

    // Calibrate this computer's future time estimates using observed indexing throughput
    if (workerResult.durationSec >= 15) {
      const elapsedSec =
        decodeStartMs !== null
          ? (performance.now() - decodeStartMs) / 1000
          : (performance.now() - decodeWallStart) / 1000;
      const observedFps =
        lastMeasuredFps ?? (elapsedSec > 0.2 ? workerResult.durationSec / elapsedSec : null);
      if (observedFps && observedFps > 0.5) {
        recordDeviceBenchmark(observedFps, workerResult.gpuName);
      }
    }

    // Compute compact 3-second binned chest features (~3.7 MB FP16/hr) for instant opt-in phase/procedure detection
    const rawFeaturesF32 = decodeFloat16Buffer(workerResult.rawFeaturesFp16);
    const tsInt32 = new Int32Array(workerResult.timestampsSec);
    const segInt32 = new Int32Array(workerResult.segmentIds);
    const binned3sSegments = binFeatures3s(rawFeaturesF32, tsInt32, segInt32, {
      dim: meta.visionDim,
      binSeconds: 3,
      maxSegmentGapSeconds: 12,
    });

    // 3. Build record and persist to IndexedDB ONLY if user explicitly opted in
    const id =
      options?.existingSessionCase?.localMeta?.fingerprint === fingerprint
        ? options.existingSessionCase.id
        : `local_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
    const record: StoredLocalVideo = {
      id,
      fingerprint,
      title: titleFromFilename(file.name),
      procedure: chosenProcedure,
      fileName: file.name,
      fileSize: file.size,
      lastModified: file.lastModified,
      chestSha256: meta.models.chest.sha256,
      durationSec: workerResult.durationSec,
      width: workerResult.width,
      height: workerResult.height,
      codec: workerResult.codec,
      frameCount: workerResult.frameCount,
      droppedBlackFrames: workerResult.droppedBlackFrames,
      timestampsSec: workerResult.timestampsSec,
      segmentIds: workerResult.segmentIds,
      rawFeaturesFp16: workerResult.rawFeaturesFp16,
      binned3s: serializeBinned3s(binned3sSegments),
      spriteChunks: workerResult.spriteChunks,
      fileHandle: persistIndex ? options?.fileHandle : undefined,
      createdAt: Date.now(),
    };

    let actuallyPersisted = false;
    if (persistIndex) {
      onProgress({
        stage: "saving",
        message: "Saving compact FP16 index to browser storage...",
        progress: 0.95,
        validFrames: workerResult.frameCount,
        droppedBlackFrames: workerResult.droppedBlackFrames,
        gpuName: workerResult.gpuName,
        selfTestCosine: workerResult.selfTestCosine,
      });
      await saveLocalVideo(record);
      actuallyPersisted = true;
    }

    // 4. Temporal pooling (9s) + adapter_vision.onnx projection (< 25 ms/hr)
    onProgress({
      stage: "projecting",
      message: "Applying 9 s temporal pooling & adapter projection...",
      progress: 0.98,
      validFrames: workerResult.frameCount,
      droppedBlackFrames: workerResult.droppedBlackFrames,
      gpuName: workerResult.gpuName,
      selfTestCosine: workerResult.selfTestCosine,
    });

    const videoUrl = URL.createObjectURL(file);
    const videoCase = await hydrateStoredLocalVideo(
      record,
      meta,
      videoUrl,
      actuallyPersisted,
      rawFeaturesF32,
      binned3sSegments,
    );

    onProgress({
      stage: "done",
      message: `Indexed ${workerResult.frameCount} frames (${workerResult.droppedBlackFrames} black frames filtered)`,
      progress: 1,
      validFrames: workerResult.frameCount,
      droppedBlackFrames: workerResult.droppedBlackFrames,
      gpuName: workerResult.gpuName,
      selfTestCosine: workerResult.selfTestCosine,
    });

    return {
      videoCase,
      fromStoredIndex: false,
      selfTestCosine: workerResult.selfTestCosine,
      gpuName: workerResult.gpuName,
    };
  }
}
