import { fetchCachedBinary } from "./assets.ts";
import { loadOrt, runWasmExclusive, type OrtInferenceSession } from "./ortLoader.ts";
import { combineQueryVectors, parseQueryWordings, wordingWeights } from "./search.ts";
import { WordPieceTokenizer } from "./tokenizer.ts";
import type {
  AdapterMeta,
  EncoderStatusUpdate,
  QueryEncodeOptions,
  QueryEncoder,
  QueryEncoding,
  StarterQuery,
} from "./types.ts";

function normalizeQueryKey(raw: string): string {
  return raw.trim().replace(/\s+/g, " ").toLowerCase();
}

/**
 * 100% client-side QueryEncoder:
 * 1. Instant (<1 ms, 0 MB download) lookup for precomputed clinical starter queries.
 * 2. Lazy-loaded MedCPT + adapter_text ONNX runtime (WASM SIMD, works on every browser
 *    even without WebGPU) for arbitrary free-text and `;`-separated multi-phrasing queries.
 */
export class LocalOnnxQueryEncoder implements QueryEncoder {
  private readonly meta: AdapterMeta;
  private readonly vocabLoader: () => Promise<Record<string, number>>;
  private readonly starterMap = new Map<string, StarterQuery>();
  private readonly queryCache = new Map<string, Float32Array>();

  private tokenizer: WordPieceTokenizer | null = null;
  private medcptSession: OrtInferenceSession | null = null;
  private adapterTextSession: OrtInferenceSession | null = null;
  private initPromise: Promise<void> | null = null;

  constructor(
    meta: AdapterMeta,
    starterQueries: readonly StarterQuery[],
    vocabLoader: () => Promise<Record<string, number>>,
  ) {
    this.meta = meta;
    this.vocabLoader = vocabLoader;
    for (const q of starterQueries) {
      this.starterMap.set(normalizeQueryKey(q.text), q);
    }
  }

  isTextModelLoaded(): boolean {
    return this.medcptSession !== null && this.adapterTextSession !== null;
  }

  private async ensureModelsLoaded(
    onStatus?: (update: EncoderStatusUpdate) => void,
  ): Promise<void> {
    if (this.medcptSession && this.adapterTextSession && this.tokenizer) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const medcptMeta = this.meta.models.medcpt;
        const adapterMeta = this.meta.models.adapterText;
        const totalBytes = medcptMeta.bytes + adapterMeta.bytes;

        let medcptLoaded = 0;
        let adapterLoaded = 0;

        onStatus?.({
          stage: "downloading",
          message: `Downloading MedCPT text encoder (${Math.round(totalBytes / 1e6)} MB, cached locally)...`,
          progress: 0,
        });

        const [vocab, medcptBytes, adapterBytes, ort] = await Promise.all([
          this.vocabLoader(),
          fetchCachedBinary(
            medcptMeta.path,
            medcptMeta.bytes,
            (p) => {
              medcptLoaded = p.loadedBytes;
              const ratio = Math.min(1, (medcptLoaded + adapterLoaded) / totalBytes);
              onStatus?.({
                stage: "downloading",
                message: p.fromCache
                  ? "Loading cached MedCPT text encoder..."
                  : `Downloading MedCPT text encoder (${Math.round((medcptLoaded + adapterLoaded) / 1e6)} / ${Math.round(totalBytes / 1e6)} MB)...`,
                progress: ratio,
              });
            },
            undefined,
            medcptMeta.sha256,
          ),
          fetchCachedBinary(
            adapterMeta.path,
            adapterMeta.bytes,
            (p) => {
              adapterLoaded = p.loadedBytes;
              const ratio = Math.min(1, (medcptLoaded + adapterLoaded) / totalBytes);
              onStatus?.({
                stage: "downloading",
                message: p.fromCache
                  ? "Loading cached text adapter..."
                  : `Downloading MedCPT text encoder (${Math.round((medcptLoaded + adapterLoaded) / 1e6)} / ${Math.round(totalBytes / 1e6)} MB)...`,
                progress: ratio,
              });
            },
            undefined,
            adapterMeta.sha256,
          ),
          loadOrt(),
        ]);

        this.tokenizer = new WordPieceTokenizer(vocab, {
          maxLength: this.meta.maxTextTokens,
        });

        onStatus?.({
          stage: "initializing",
          message: "Initializing in-browser text encoder (WASM SIMD)...",
          progress: 1,
        });

        // WASM SIMD guarantees exact parity across all browsers (even without WebGPU)
        // and runs a single text query in ~20-50 ms without WebGPU shader compilation delay.
        const [medcptSession, adapterTextSession] = await runWasmExclusive(async () => {
          const med = await ort.InferenceSession.create(medcptBytes, {
            executionProviders: ["wasm"],
          });
          const adp = await ort.InferenceSession.create(adapterBytes, {
            executionProviders: ["wasm"],
          });
          return [med, adp] as const;
        });

        this.medcptSession = medcptSession;
        this.adapterTextSession = adapterTextSession;
        onStatus?.({
          stage: "ready",
          message: "Text encoder ready",
          progress: 1,
        });
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  async encode(
    rawQuery: string,
    onStatus?: (update: EncoderStatusUpdate) => void,
    options?: QueryEncodeOptions,
  ): Promise<QueryEncoding> {
    const t0 = performance.now();
    const wordings = parseQueryWordings(rawQuery);
    if (wordings.length === 0) {
      throw new Error("Please enter a non-empty search query.");
    }
    const weights = wordingWeights(wordings.length, this.meta.searchWeight);
    const key = normalizeQueryKey(rawQuery);

    // 1. Instant precomputed starter query hit (0 MB ONNX download)
    const starter = this.starterMap.get(key);
    if (starter) {
      return {
        query: rawQuery.trim(),
        wordings,
        weights,
        vector: Float32Array.from(starter.vector),
        source: "starter-cache",
        encodeMs: performance.now() - t0,
      };
    }

    // 2. Session in-memory cache of previously encoded custom queries
    const cachedVec = this.queryCache.get(key);
    if (cachedVec) {
      return {
        query: rawQuery.trim(),
        wordings,
        weights,
        vector: cachedVec,
        source: "onnx-local",
        encodeMs: performance.now() - t0,
      };
    }

    // 3. Lazy-load MedCPT + adapter_text ONNX and run on-device
    await this.ensureModelsLoaded(onStatus);
    if (options?.signal?.aborted) {
      throw new DOMException("Search superseded by a newer query.", "AbortError");
    }
    onStatus?.({
      stage: "encoding",
      message: `Encoding "${rawQuery.trim()}"...`,
    });

    const ort = await loadOrt();
    const batch = this.tokenizer!.encodeBatch(wordings);
    const totalDim = this.meta.embedDimPerSeed * this.meta.numSeeds;

    const combined = await runWasmExclusive(async () => {
      if (options?.signal?.aborted) {
        throw new DOMException("Search superseded by a newer query.", "AbortError");
      }
      const inputIdsTensor = new ort.Tensor("int64", batch.inputIds, [
        batch.batchSize,
        batch.seqLen,
      ]);
      const maskTensor = new ort.Tensor("int64", batch.attentionMask, [
        batch.batchSize,
        batch.seqLen,
      ]);

      let clsData: Float32Array;
      try {
        const medcptOut = await this.medcptSession!.run({
          input_ids: inputIdsTensor,
          attention_mask: maskTensor,
        });
        const clsTensor = medcptOut[this.medcptSession!.outputNames[0]];
        try {
          clsData = Float32Array.from(clsTensor.data as Float32Array);
        } finally {
          for (const t of Object.values(medcptOut)) t.dispose?.();
        }
      } finally {
        inputIdsTensor.dispose?.();
        maskTensor.dispose?.();
      }

      const adapterInName = this.adapterTextSession!.inputNames[0];
      const adapterOutName = this.adapterTextSession!.outputNames[0];
      const adapterInTensor = new ort.Tensor("float32", clsData, [
        batch.batchSize,
        this.meta.textDim,
      ]);
      try {
        const adapterOut = await this.adapterTextSession!.run({
          [adapterInName]: adapterInTensor,
        });
        try {
          const textProj = adapterOut[adapterOutName].data as Float32Array;
          return combineQueryVectors(textProj, weights, totalDim);
        } finally {
          for (const t of Object.values(adapterOut)) t.dispose?.();
        }
      } finally {
        adapterInTensor.dispose?.();
      }
    });

    this.queryCache.set(key, combined);

    return {
      query: rawQuery.trim(),
      wordings,
      weights,
      vector: combined,
      source: "onnx-local",
      encodeMs: performance.now() - t0,
    };
  }
}
