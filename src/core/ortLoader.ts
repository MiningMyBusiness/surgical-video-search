import { resolveVendorUrl } from "./assets.ts";

/** Minimal TypeScript surface for vendored onnxruntime-web bundle. */
export interface OrtTensor {
  readonly data: Float32Array | BigInt64Array | Int32Array | Uint8Array;
  readonly dims: readonly number[];
  readonly type: string;
  dispose?(): void;
}

export interface OrtInferenceSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
  release(): Promise<void>;
}

export interface OrtModule {
  env: {
    wasm: {
      wasmPaths: string;
      numThreads: number;
    };
    logLevel?: string;
  };
  Tensor: new (
    type: string,
    data: Float32Array | BigInt64Array | Int32Array | Uint8Array,
    dims: readonly number[],
  ) => OrtTensor;
  InferenceSession: {
    create(
      buffer: Uint8Array,
      options?: { executionProviders?: string[] },
    ): Promise<OrtInferenceSession>;
  };
}

let ortPromise: Promise<OrtModule> | null = null;
let wasmQueue: Promise<void> = Promise.resolve();

/**
 * Serialize single-threaded asyncify ORT WASM session creation and `.run()` calls
 * so overlapping main-thread tasks (background local video restoration, text query
 * encoding, and surgical phase recognition) never trigger WASM re-entrancy errors.
 */
export function runWasmExclusive<T>(fn: () => Promise<T>): Promise<T> {
  const next = wasmQueue.then(fn, fn);
  wasmQueue = next.then(
    () => undefined,
    () => undefined,
  );
  return next;
}

/**
 * Lazily load the vendored `ort.webgpu.bundle.min.mjs` from `public/vendor/`
 * and configure single-threaded WASM SIMD paths (works on GitHub Pages without COOP/COEP).
 */
export function loadOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = (async () => {
      const moduleUrl = resolveVendorUrl("ort.webgpu.bundle.min.mjs");
      const ort = (await import(/* @vite-ignore */ moduleUrl)) as OrtModule;
      ort.env.wasm.wasmPaths = resolveVendorUrl("");
      ort.env.wasm.numThreads = 1;
      return ort;
    })();
  }
  return ortPromise;
}

export interface GpuCapability {
  supported: boolean;
  shaderF16: boolean;
  gpuName: string | null;
  reason?: string;
}

/** Check WebGPU + shader-f16 capability required for on-device `chest.onnx` video indexing. */
export async function checkWebGpuCapability(): Promise<GpuCapability> {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    const secure = typeof isSecureContext !== "undefined" ? isSecureContext : true;
    return {
      supported: false,
      shaderF16: false,
      gpuName: null,
      reason: secure
        ? "This browser does not support WebGPU. Use desktop Chrome, Edge, or Safari 18+ for local video indexing."
        : "WebGPU requires HTTPS or localhost.",
    };
  }

  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return {
        supported: false,
        shaderF16: false,
        gpuName: null,
        reason: "WebGPU is enabled, but no compatible GPU adapter was found.",
      };
    }
    const info = adapter.info ?? {};
    const gpuName =
      [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") ||
      "WebGPU Adapter";
    const shaderF16 = adapter.features.has("shader-f16");
    if (!shaderF16) {
      return {
        supported: true,
        shaderF16: false,
        gpuName,
        reason: "This GPU or browser lacks WebGPU 16-bit shader support (shader-f16).",
      };
    }
    return {
      supported: true,
      shaderF16: true,
      gpuName,
    };
  } catch (err) {
    return {
      supported: false,
      shaderF16: false,
      gpuName: null,
      reason: err instanceof Error ? err.message : "Failed to query WebGPU adapter.",
    };
  }
}
