import type { Binned3sSegment } from "./phaseTypes.ts";

export interface SeedCalibration {
  seed: number;
  logTemp: number;
  bias: number;
}

export interface ModelAssetMeta {
  path: string;
  precision?: string;
  bytes: number;
  sha256: string;
}

export interface AdapterMeta {
  version: string;
  imageSize: number;
  imagenetMean: [number, number, number];
  imagenetStd: [number, number, number];
  blackMaxPixel: number;
  visionDim: number;
  textDim: number;
  embedDimPerSeed: number;
  numSeeds: number;
  poolSeconds: number;
  hitWindowSeconds: number;
  searchWeight: number;
  maxTextTokens: number;
  specialTokens?: Record<string, number>;
  seeds: SeedCalibration[];
  models: {
    chest: ModelAssetMeta;
    adapterVision: ModelAssetMeta;
    adapterText: ModelAssetMeta;
    medcpt: ModelAssetMeta;
  };
  chestCheckExpected: number[];
}

export interface SpriteSheetMeta {
  path: string;
  bytes?: number;
  tileWidth: number;
  tileHeight: number;
  columns: number;
  rows?: number;
}

export interface DemoCaseMeta {
  id: string;
  title: string;
  procedure: string;
  sourceRecordingId: string;
  videoPath: string;
  videoBytes?: number;
  durationSec: number;
  chapterStartsSec?: number[];
  sprite: SpriteSheetMeta;
  featureRowOffset: number;
  frameCount: number;
  timestampsSec: number[];
  segmentIds: number[];
}

export interface DemoManifest {
  version?: string;
  attribution: string;
  license?: string;
  licenseUrl: string;
  datasetUrl?: string;
  featuresPath: string;
  featuresBytes: number;
  featuresSha256?: string;
  totalFrames: number;
  dim: number;
  dtype: "float16";
  cases: DemoCaseMeta[];
}

export interface StarterQuery {
  text: string;
  category: string;
  procedures: string[];
  vector: number[];
}

export interface StarterQueriesFile {
  queries: StarterQuery[];
}

export interface LocalSpriteChunk {
  objectUrl: string;
  tileWidth: number;
  tileHeight: number;
  columns: number;
  rows: number;
  startFrameIdx: number;
  frameCount: number;
}

/**
 * Unified video case representation for both pre-indexed Open-H demo cases
 * and locally indexed user surgical videos.
 */
export interface VideoCase {
  id: string;
  source: "demo" | "local";
  title: string;
  procedure: string;
  durationSec: number;
  videoUrl: string | null;
  requiresRelink?: boolean;
  chapterStartsSec: number[];
  frameCount: number;
  timestampsSec: Int32Array;
  segmentIds: Int32Array;
  /** Pre-projected 6-seed vision vectors [frameCount * 3072] */
  visionProj: Float32Array;
  /** Optional 3-second binned raw 1536-d chest.onnx features for procedure & phase recognition */
  binned3s?: Binned3sSegment[];
  /** Demo single sprite sheet URL & layout */
  demoSprite?: {
    url: string;
    tileWidth: number;
    tileHeight: number;
    columns: number;
    rows: number;
  };
  /** Local multi-chunk sprite sheets (avoids browser max canvas height on long surgeries) */
  localSprites?: LocalSpriteChunk[];
  /** Extra metadata for local videos */
  localMeta?: {
    fingerprint: string;
    fileName: string;
    fileSize: number;
    lastModified: number;
    width: number;
    height: number;
    codec: string;
    createdAt: number;
    droppedBlackFrames: number;
    persisted: boolean;
  };
}

export interface SearchHit {
  rank: number;
  caseId: string;
  caseTitle: string;
  procedure: string;
  source: "demo" | "local";
  /** Row index within the case's frame arrays */
  localFrameIdx: number;
  /** Row index within the global searched frame table */
  globalRowIdx: number;
  timestampSec: number;
  segmentId: number;
  score: number;
  confidence: number;
  /** Local frame indices within the case for [-2s, 0s, +2s] preview strip */
  stripLocalIndices: number[];
}

export interface CaseTimelineScores {
  caseId: string;
  timestampsSec: Int32Array;
  segmentIds: Int32Array;
  scores: Float32Array;
  confidences: Float32Array;
}

export interface SearchResult {
  query: string;
  wordings: string[];
  weights: number[];
  encoderSource: "starter-cache" | "onnx-local";
  usedLlmExpansion: boolean;
  llmVariants: string[];
  encodeMs: number;
  searchMs: number;
  hits: SearchHit[];
  timelines: Map<string, CaseTimelineScores>;
}

export interface QueryEncoding {
  query: string;
  wordings: string[];
  weights: number[];
  vector: Float32Array;
  source: "starter-cache" | "onnx-local";
  usedLlmExpansion?: boolean;
  llmVariants?: string[];
  encodeMs: number;
}

export interface EncoderStatusUpdate {
  stage: "expanding" | "downloading" | "initializing" | "encoding" | "ready";
  message: string;
  progress?: number; // 0..1
}

export interface QueryEncodeOptions {
  skipLlmExpansion?: boolean;
  signal?: AbortSignal;
}

export interface QueryEncoder {
  encode(
    rawQuery: string,
    onStatus?: (update: EncoderStatusUpdate) => void,
    options?: QueryEncodeOptions,
  ): Promise<QueryEncoding>;
  isTextModelLoaded(): boolean;
}

export interface IndexingProgress {
  stage:
    | "checking-gpu"
    | "downloading-model"
    | "initializing-model"
    | "self-test"
    | "decoding"
    | "pooling"
    | "projecting"
    | "saving"
    | "done"
    | "error"
    | "cancelled";
  message: string;
  progress: number; // 0..1
  processedSec?: number;
  totalSec?: number;
  validFrames?: number;
  droppedBlackFrames?: number;
  fps?: number;
  etaSec?: number;
  gpuName?: string;
  selfTestCosine?: number;
}
