/// <reference lib="webworker" />

/**
 * Low-memory streaming WebGPU video indexing worker.
 *
 * Processes local surgical videos 100% on-device in micro-batches of 8 frames:
 *   1. WebGPU shader-f16 check + deterministic sin(i/50) self-test (cosine > 0.999)
 *   2. 1 fps frame decode via mediabunny (WebCodecs) — or main-thread <video> fallback
 *   3. Black-frame filtering (ITU-R 601-2 luma max <= 8)
 *   4. Exact Pillow fixed-point bicubic resize (224x224) + ImageNet normalization
 *   5. Chunked 160x90 WebP sprite sheet packing (600 frames per chunk)
 *   6. WebGPU chest.onnx inference -> 1536-d FP16 storage (immediately freeing pixel RAM)
 */

import { fetchCachedBinary, resolveVendorUrl } from "../core/assets.ts";
import { encodeFloat16Array } from "../core/float16.ts";
import {
  checkWebGpuCapability,
  loadOrt,
  type OrtInferenceSession,
  type OrtModule,
} from "../core/ortLoader.ts";
import {
  isBlackFrame,
  makeChestCheckTensor,
  normalizeRgbToChw,
  resizeBicubic,
} from "../core/resize.ts";
import { cosineSimilarity } from "../core/search.ts";
import type { AdapterMeta, IndexingProgress } from "../core/types.ts";
import type { StoredSpriteChunk } from "../storage/libraryStore.ts";

export type WorkerInMessage =
  | {
      type: "start";
      file: File;
      meta: AdapterMeta;
      durationLimitSec?: number;
    }
  | { type: "cancel" }
  | {
      type: "fallback-frame";
      timestampSec: number;
      rgba: ArrayBuffer;
      width: number;
      height: number;
      processedSec: number;
      totalSec: number;
    }
  | { type: "fallback-finish" }
  | { type: "fallback-abort"; reason: string };

export type WorkerOutMessage =
  | { type: "progress"; update: IndexingProgress }
  | { type: "need-player-fallback"; reason: string }
  | { type: "fallback-ready" }
  | {
      type: "complete";
      durationSec: number;
      width: number;
      height: number;
      codec: string;
      method: "WebCodecs" | "HTML5 Video";
      frameCount: number;
      droppedBlackFrames: number;
      selfTestCosine: number;
      gpuName: string;
      timestampsSec: ArrayBuffer;
      segmentIds: ArrayBuffer;
      rawFeaturesFp16: ArrayBuffer;
      spriteChunks: StoredSpriteChunk[];
    }
  | { type: "error"; message: string }
  | { type: "cancelled" };

const BATCH_SIZE = 8;
const TILE_W = 160;
const TILE_H = 90;
const SPRITE_COLS = 20;
const SPRITE_MAX_ROWS = 30; // 600 frames per chunk (3200 x 2700 px)
const SPRITE_MAX_FRAMES = SPRITE_COLS * SPRITE_MAX_ROWS;

interface MediabunnyTrack {
  readonly displayWidth: number;
  readonly displayHeight: number;
  readonly codec?: string;
  getCodecParameterString(): Promise<string | null>;
  canDecode(): Promise<boolean>;
  getFirstTimestamp(): Promise<number>;
  computeDuration(): Promise<number>;
}

interface MediabunnyInput {
  getPrimaryVideoTrack(): Promise<MediabunnyTrack | null>;
  dispose(): void;
}

interface MediabunnyCanvasSink {
  canvasesAtTimestamps(
    timestamps: number[],
  ): AsyncIterable<{ canvas: OffscreenCanvas | HTMLCanvasElement; timestamp: number } | null>;
}

interface MediabunnyModule {
  ALL_FORMATS: unknown;
  BlobSource: new (file: File) => unknown;
  Input: new (opts: { formats: unknown; source: unknown }) => MediabunnyInput;
  CanvasSink: new (
    track: MediabunnyTrack,
    opts?: { poolSize?: number },
  ) => MediabunnyCanvasSink;
}

let cancelled = false;
let cancelPosted = false;
let inFallbackMode = false;
let fallbackProcessing = false;
let activeAbort: AbortController | null = null;
let activeSession: OrtInferenceSession | null = null;
let activeOrt: OrtModule | null = null;
let activeMeta: AdapterMeta | null = null;

// Streaming accumulator state (shared between WebCodecs and fallback paths)
interface StreamState {
  meta: AdapterMeta;
  step: number;
  batchBuf: Float32Array;
  batchFill: number;
  timestamps: number[];
  fp16Chunks: Uint16Array[];
  droppedBlackFrames: number;
  validFrames: number;
  startTimeMs: number;
  gpuName: string;
  selfTestCosine: number;
  width: number;
  height: number;
  durationSec: number;
  codec: string;
  method: "WebCodecs" | "HTML5 Video";
  // Reusable full-frame scratch canvas & resized RGB buffer (zero per-frame heap churn)
  fullCanvas: OffscreenCanvas | null;
  fullCtx: OffscreenCanvasRenderingContext2D | null;
  rgbScratch: Uint8ClampedArray;
  // Reusable chunked sprite sheet canvas
  spriteCanvas: OffscreenCanvas;
  spriteCtx: OffscreenCanvasRenderingContext2D;
  spriteChunkStart: number;
  spriteChunkCount: number;
  spriteChunks: StoredSpriteChunk[];
  // Reusable 1-frame canvas for fallback RGBA -> thumbnail draw
  thumbTmpCanvas: OffscreenCanvas | null;
  thumbTmpCtx: OffscreenCanvasRenderingContext2D | null;
}

let streamState: StreamState | null = null;

function post(msg: WorkerOutMessage, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

function emitProgress(update: IndexingProgress): void {
  post({ type: "progress", update });
}

function postCancelledOnce(): void {
  if (cancelPosted) return;
  cancelPosted = true;
  post({ type: "cancelled" });
}

async function cleanupWorkerSession(): Promise<void> {
  inFallbackMode = false;
  streamState = null;
  const session = activeSession;
  activeSession = null;
  if (session) {
    try {
      await session.release();
    } catch {
      // ignore
    }
  }
}

async function encodeSpriteCanvas(
  canvas: OffscreenCanvas,
  frameCount: number,
): Promise<{ blob: Blob; rows: number }> {
  const rows = Math.max(1, Math.ceil(frameCount / SPRITE_COLS));
  const finalHeight = rows * TILE_H;
  let target = canvas;

  if (finalHeight < canvas.height) {
    const cropped = new OffscreenCanvas(SPRITE_COLS * TILE_W, finalHeight);
    const cctx = cropped.getContext("2d", { alpha: false });
    if (cctx) {
      cctx.drawImage(canvas, 0, 0, cropped.width, finalHeight, 0, 0, cropped.width, finalHeight);
      target = cropped;
    }
  }

  let blob: Blob;
  try {
    blob = await target.convertToBlob({ type: "image/webp", quality: 0.72 });
    if (!blob || blob.size === 0) throw new Error("empty webp");
  } catch {
    blob = await target.convertToBlob({ type: "image/jpeg", quality: 0.75 });
  }
  return { blob, rows };
}

async function flushSpriteChunk(state: StreamState): Promise<void> {
  if (state.spriteChunkCount === 0) return;
  const { blob, rows } = await encodeSpriteCanvas(
    state.spriteCanvas,
    state.spriteChunkCount,
  );
  state.spriteChunks.push({
    blob,
    tileWidth: TILE_W,
    tileHeight: TILE_H,
    columns: SPRITE_COLS,
    rows,
    startFrameIdx: state.spriteChunkStart,
    frameCount: state.spriteChunkCount,
  });
  state.spriteChunkStart += state.spriteChunkCount;
  state.spriteChunkCount = 0;
  state.spriteCtx.fillStyle = "#000000";
  state.spriteCtx.fillRect(0, 0, state.spriteCanvas.width, state.spriteCanvas.height);
}

async function flushBatch(state: StreamState): Promise<void> {
  if (state.batchFill === 0 || !activeSession || !activeOrt) return;

  const count = state.batchFill;
  const size = state.meta.imageSize;
  const inputSlice =
    count === BATCH_SIZE
      ? state.batchBuf
      : state.batchBuf.subarray(0, count * state.step);

  const inName = activeSession.inputNames[0];
  const outName = activeSession.outputNames[0];
  const tensor = new activeOrt.Tensor("float32", inputSlice, [count, 3, size, size]);
  try {
    const outputs = await activeSession.run({ [inName]: tensor });
    try {
      const features = outputs[outName].data as Float32Array;
      state.fp16Chunks.push(encodeFloat16Array(features));
    } finally {
      for (const t of Object.values(outputs)) t.dispose?.();
    }
  } finally {
    tensor.dispose?.();
  }
  state.batchFill = 0;
}

async function ingestFrameRgba(
  state: StreamState,
  timestampSec: number,
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  sourceCanvasForThumb: OffscreenCanvas | HTMLCanvasElement | null,
): Promise<void> {
  if (isBlackFrame(rgba, state.meta.blackMaxPixel)) {
    state.droppedBlackFrames++;
    return;
  }

  const size = state.meta.imageSize;
  const rgb = resizeBicubic(rgba, width, height, size, state.rgbScratch);
  normalizeRgbToChw(
    rgb,
    size,
    state.meta.imagenetMean,
    state.meta.imagenetStd,
    state.batchBuf,
    state.batchFill * state.step,
  );
  state.batchFill++;
  state.timestamps.push(timestampSec);

  // Draw 160x90 thumbnail into chunked sprite sheet
  const localIdx = state.spriteChunkCount;
  const col = localIdx % SPRITE_COLS;
  const row = Math.floor(localIdx / SPRITE_COLS);
  if (sourceCanvasForThumb) {
    state.spriteCtx.drawImage(
      sourceCanvasForThumb,
      0,
      0,
      width,
      height,
      col * TILE_W,
      row * TILE_H,
      TILE_W,
      TILE_H,
    );
  } else {
    if (
      !state.thumbTmpCanvas ||
      state.thumbTmpCanvas.width !== width ||
      state.thumbTmpCanvas.height !== height
    ) {
      state.thumbTmpCanvas = new OffscreenCanvas(width, height);
      state.thumbTmpCtx = state.thumbTmpCanvas.getContext("2d", { alpha: false });
    }
    if (state.thumbTmpCtx && state.thumbTmpCanvas) {
      const clamped = new Uint8ClampedArray(rgba.byteLength);
      clamped.set(rgba);
      state.thumbTmpCtx.putImageData(new ImageData(clamped, width, height), 0, 0);
      state.spriteCtx.drawImage(
        state.thumbTmpCanvas,
        0,
        0,
        width,
        height,
        col * TILE_W,
        row * TILE_H,
        TILE_W,
        TILE_H,
      );
    }
  }

  state.spriteChunkCount++;
  state.validFrames++;

  if (state.spriteChunkCount >= SPRITE_MAX_FRAMES) {
    await flushSpriteChunk(state);
  }

  if (state.batchFill >= BATCH_SIZE) {
    await flushBatch(state);
  }
}

async function finalizeStream(state: StreamState): Promise<void> {
  await flushBatch(state);
  await flushSpriteChunk(state);

  const dim = state.meta.visionDim;
  const totalFrames = state.validFrames;
  const rawFeaturesFp16 = new Uint16Array(totalFrames * dim);
  let offset = 0;
  for (const chunk of state.fp16Chunks) {
    rawFeaturesFp16.set(chunk, offset);
    offset += chunk.length;
  }

  const timestampsSec = Int32Array.from(state.timestamps);
  const segmentIds = new Int32Array(totalFrames); // single continuous video -> segment 0

  await cleanupWorkerSession();

  post(
    {
      type: "complete",
      durationSec: state.durationSec,
      width: state.width,
      height: state.height,
      codec: state.codec,
      method: state.method,
      frameCount: totalFrames,
      droppedBlackFrames: state.droppedBlackFrames,
      selfTestCosine: state.selfTestCosine,
      gpuName: state.gpuName,
      timestampsSec: timestampsSec.buffer,
      segmentIds: segmentIds.buffer,
      rawFeaturesFp16: rawFeaturesFp16.buffer,
      spriteChunks: state.spriteChunks,
    },
    [timestampsSec.buffer, segmentIds.buffer, rawFeaturesFp16.buffer],
  );
}

function createStreamState(
  meta: AdapterMeta,
  gpuName: string,
  selfTestCosine: number,
  width: number,
  height: number,
  durationSec: number,
  codec: string,
  method: "WebCodecs" | "HTML5 Video",
): StreamState {
  const step = 3 * meta.imageSize * meta.imageSize;
  const spriteCanvas = new OffscreenCanvas(
    SPRITE_COLS * TILE_W,
    SPRITE_MAX_ROWS * TILE_H,
  );
  const spriteCtx = spriteCanvas.getContext("2d", { alpha: false });
  if (!spriteCtx) {
    throw new Error("OffscreenCanvas 2D context is unavailable in worker.");
  }
  spriteCtx.fillStyle = "#000000";
  spriteCtx.fillRect(0, 0, spriteCanvas.width, spriteCanvas.height);

  return {
    meta,
    step,
    batchBuf: new Float32Array(BATCH_SIZE * step),
    batchFill: 0,
    timestamps: [],
    fp16Chunks: [],
    droppedBlackFrames: 0,
    validFrames: 0,
    startTimeMs: performance.now(),
    gpuName,
    selfTestCosine,
    width,
    height,
    durationSec,
    codec,
    method,
    fullCanvas: null,
    fullCtx: null,
    rgbScratch: new Uint8ClampedArray(meta.imageSize * meta.imageSize * 3),
    spriteCanvas,
    spriteCtx,
    spriteChunkStart: 0,
    spriteChunkCount: 0,
    spriteChunks: [],
    thumbTmpCanvas: null,
    thumbTmpCtx: null,
  };
}

async function initChestSession(
  meta: AdapterMeta,
): Promise<{ gpuName: string; selfTestCosine: number }> {
  emitProgress({
    stage: "checking-gpu",
    message: "Checking WebGPU shader-f16 hardware support...",
    progress: 0.02,
  });

  const cap = await checkWebGpuCapability();
  if (!cap.supported || !cap.shaderF16) {
    throw new Error(cap.reason ?? "WebGPU with shader-f16 is required for local video indexing.");
  }
  const gpuName = cap.gpuName ?? "WebGPU GPU";

  if (cancelled) throw new Error("__CANCELLED__");

  const chestMeta = meta.models.chest;
  emitProgress({
    stage: "downloading-model",
    message: `Loading chest.onnx vision encoder (${Math.round(chestMeta.bytes / 1e6)} MB, cached locally)...`,
    progress: 0.05,
    gpuName,
  });

  activeAbort = new AbortController();
  let modelBytes: Uint8Array | null = await fetchCachedBinary(
    chestMeta.path,
    chestMeta.bytes,
    (p) => {
      emitProgress({
        stage: "downloading-model",
        message: p.fromCache
          ? "Loaded chest.onnx from browser cache"
          : `Downloading chest.onnx (${Math.round(p.loadedBytes / 1e6)} / ${Math.round(chestMeta.bytes / 1e6)} MB)...`,
        progress: 0.05 + p.progress * 0.2,
        gpuName,
      });
    },
    activeAbort.signal,
    chestMeta.sha256,
  );

  if (cancelled) throw new Error("__CANCELLED__");

  emitProgress({
    stage: "initializing-model",
    message: "Compiling WebGPU shaders for chest.onnx...",
    progress: 0.27,
    gpuName,
  });

  const ort = await loadOrt();
  activeOrt = ort;
  activeSession = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["webgpu"],
  });
  modelBytes = null; // Free ~58 MB immediately

  if (cancelled) throw new Error("__CANCELLED__");

  emitProgress({
    stage: "self-test",
    message: "Verifying WebGPU FP16 numerical accuracy...",
    progress: 0.3,
    gpuName,
  });

  const checkData = makeChestCheckTensor(meta.imageSize);
  const inName = activeSession.inputNames[0];
  const outName = activeSession.outputNames[0];
  const checkTensor = new ort.Tensor("float32", checkData, [
    1,
    3,
    meta.imageSize,
    meta.imageSize,
  ]);
  let selfTestCosine = 0;
  try {
    const checkOut = await activeSession.run({ [inName]: checkTensor });
    try {
      const actual = checkOut[outName].data as Float32Array;
      selfTestCosine = cosineSimilarity(actual, meta.chestCheckExpected);
    } finally {
      for (const t of Object.values(checkOut)) t.dispose?.();
    }
  } finally {
    checkTensor.dispose?.();
  }

  if (!(selfTestCosine > 0.999)) {
    throw new Error(
      `WebGPU FP16 self-test failed (cosine ${selfTestCosine.toFixed(5)} <= 0.999). Your GPU driver may have inaccurate FP16 shaders.`,
    );
  }

  return { gpuName, selfTestCosine };
}

async function runIndexing(
  file: File,
  meta: AdapterMeta,
  durationLimitSec?: number,
): Promise<void> {
  cancelled = false;
  cancelPosted = false;
  inFallbackMode = false;
  fallbackProcessing = false;
  activeMeta = meta;

  try {
    const { gpuName, selfTestCosine } = await initChestSession(meta);
    if (cancelled) throw new Error("__CANCELLED__");

    // Attempt WebCodecs direct decode via vendored mediabunny
    let mbInput: MediabunnyInput | null = null;
    try {
      const mbUrl = resolveVendorUrl("mediabunny.min.mjs");
      const mb = (await import(/* @vite-ignore */ mbUrl)) as MediabunnyModule;
      mbInput = new mb.Input({
        formats: mb.ALL_FORMATS,
        source: new mb.BlobSource(file),
      });
      const track = await mbInput.getPrimaryVideoTrack();
      if (!track) throw new Error("No primary video track found.");
      const codec = (await track.getCodecParameterString()) ?? track.codec ?? "unknown";
      if (!(await track.canDecode())) {
        throw new Error(`WebCodecs cannot decode codec: ${codec}`);
      }

      const rawDuration = await track.computeDuration();
      const durationSec = durationLimitSec
        ? Math.min(rawDuration, durationLimitSec)
        : rawDuration;
      const totalSec = Math.max(1, Math.floor(durationSec));
      const firstTs = Math.max(0, await track.getFirstTimestamp());
      const width = track.displayWidth;
      const height = track.displayHeight;

      const state = createStreamState(
        meta,
        gpuName,
        selfTestCosine,
        width,
        height,
        durationSec,
        codec,
        "WebCodecs",
      );
      streamState = state;

      state.fullCanvas = new OffscreenCanvas(width, height);
      state.fullCtx = state.fullCanvas.getContext("2d", {
        willReadFrequently: true,
        alpha: false,
      });
      if (!state.fullCtx) throw new Error("Failed to acquire OffscreenCanvas 2D context.");

      const seconds = Array.from({ length: totalSec }, (_, i) => i);
      const clampedTimestamps = seconds.map((s) => Math.max(s, firstTs));
      const sink = new mb.CanvasSink(track, { poolSize: 2 });

      emitProgress({
        stage: "decoding",
        message: `Indexing ${totalSec}s video via WebCodecs (${codec})...`,
        progress: 0.32,
        processedSec: 0,
        totalSec,
        validFrames: 0,
        droppedBlackFrames: 0,
        gpuName,
        selfTestCosine,
      });

      let idx = 0;
      for await (const frameObj of sink.canvasesAtTimestamps(clampedTimestamps)) {
        if (cancelled) throw new Error("__CANCELLED__");
        const sec = seconds[idx++];
        if (!frameObj) continue;

        state.fullCtx.drawImage(frameObj.canvas, 0, 0, width, height);
        const rgba = state.fullCtx.getImageData(0, 0, width, height).data;
        await ingestFrameRgba(state, sec, rgba, width, height, state.fullCanvas);

        if (idx % 4 === 0 || idx === totalSec) {
          const elapsed = Math.max(0.001, (performance.now() - state.startTimeMs) / 1000);
          const fps = idx / elapsed;
          const etaSec = Math.max(0, (totalSec - idx) / Math.max(0.1, fps));
          emitProgress({
            stage: "decoding",
            message: `Indexing frame ${idx} / ${totalSec} (${fps.toFixed(1)} fps)...`,
            progress: 0.32 + (idx / totalSec) * 0.62,
            processedSec: idx,
            totalSec,
            validFrames: state.validFrames,
            droppedBlackFrames: state.droppedBlackFrames,
            fps,
            etaSec,
            gpuName,
            selfTestCosine,
          });
        }
      }

      mbInput.dispose();
      mbInput = null;

      if (state.validFrames === 0) {
        throw new Error(
          "No non-black frames were extracted from this video. Check that the video is playable and not completely dark.",
        );
      }

      await finalizeStream(state);
    } catch (mbErr) {
      mbInput?.dispose();
      if (mbErr instanceof Error && mbErr.message === "__CANCELLED__") {
        throw mbErr;
      }
      // Fall back to main-thread HTML5 <video> seek frame pump, keeping the WebGPU session alive!
      const reason = mbErr instanceof Error ? mbErr.message : String(mbErr);
      streamState = createStreamState(
        meta,
        gpuName,
        selfTestCosine,
        0,
        0,
        0,
        "HTML5 fallback",
        "HTML5 Video",
      );
      inFallbackMode = true;
      if (cancelled) {
        await cleanupWorkerSession();
        postCancelledOnce();
        return;
      }
      post({ type: "need-player-fallback", reason });
    }
  } catch (err) {
    await cleanupWorkerSession();

    if (cancelled || (err instanceof Error && err.message === "__CANCELLED__")) {
      postCancelledOnce();
      return;
    }
    post({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

self.onmessage = async (event: MessageEvent<WorkerInMessage>) => {
  const msg = event.data;

  if (msg.type === "cancel") {
    cancelled = true;
    activeAbort?.abort();
    if (inFallbackMode && !fallbackProcessing) {
      await cleanupWorkerSession();
      postCancelledOnce();
    }
    return;
  }

  if (msg.type === "start") {
    await runIndexing(msg.file, msg.meta, msg.durationLimitSec);
    return;
  }

  if (msg.type === "fallback-abort") {
    await cleanupWorkerSession();
    if (cancelled) {
      postCancelledOnce();
    } else {
      post({ type: "error", message: msg.reason });
    }
    return;
  }

  if (msg.type === "fallback-frame") {
    if (cancelled || !streamState) {
      if (cancelled) {
        await cleanupWorkerSession();
        postCancelledOnce();
      }
      return;
    }
    fallbackProcessing = true;
    try {
      streamState.width = msg.width;
      streamState.height = msg.height;
      streamState.durationSec = Math.max(streamState.durationSec, msg.totalSec);
      const rgba = new Uint8ClampedArray(msg.rgba);
      await ingestFrameRgba(
        streamState,
        msg.timestampSec,
        rgba,
        msg.width,
        msg.height,
        null,
      );

      if (cancelled) {
        await cleanupWorkerSession();
        postCancelledOnce();
        return;
      }

      if (msg.processedSec % 4 === 0 || msg.processedSec === msg.totalSec) {
        const elapsed = Math.max(
          0.001,
          (performance.now() - streamState.startTimeMs) / 1000,
        );
        const fps = msg.processedSec / elapsed;
        const etaSec = Math.max(0, (msg.totalSec - msg.processedSec) / Math.max(0.1, fps));
        emitProgress({
          stage: "decoding",
          message: `Indexing frame ${msg.processedSec} / ${msg.totalSec} via HTML5 fallback (${fps.toFixed(1)} fps)...`,
          progress: 0.32 + (msg.processedSec / Math.max(1, msg.totalSec)) * 0.62,
          processedSec: msg.processedSec,
          totalSec: msg.totalSec,
          validFrames: streamState.validFrames,
          droppedBlackFrames: streamState.droppedBlackFrames,
          fps,
          etaSec,
          gpuName: streamState.gpuName,
          selfTestCosine: streamState.selfTestCosine,
        });
      }
      post({ type: "fallback-ready" });
    } catch (err) {
      await cleanupWorkerSession();
      if (cancelled) {
        postCancelledOnce();
      } else {
        post({
          type: "error",
          message: err instanceof Error ? err.message : String(err),
        });
      }
    } finally {
      fallbackProcessing = false;
    }
    return;
  }

  if (msg.type === "fallback-finish") {
    if (cancelled || !streamState || !activeMeta) {
      if (cancelled) {
        await cleanupWorkerSession();
        postCancelledOnce();
      }
      return;
    }
    fallbackProcessing = true;
    try {
      if (streamState.validFrames === 0) {
        throw new Error("No non-black frames were extracted from this video.");
      }
      await finalizeStream(streamState);
    } catch (err) {
      await cleanupWorkerSession();
      if (cancelled) {
        postCancelledOnce();
      } else {
        post({
          type: "error",
          message: err instanceof Error ? err.message : String(err),
        });
      }
    } finally {
      fallbackProcessing = false;
    }
  }
};
