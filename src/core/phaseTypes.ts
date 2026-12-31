export interface PhaseClassMeta {
  id: number;
  key: string;
  label: string;
  color: string;
}

export interface ViterbiConfig {
  weight: number;
  logTrans: number[][];
  logStart: number[];
  logEnd: number[];
}

export interface PhaseModelAssetMeta {
  path: string;
  bytes: number;
  sha256: string;
  seeds: number;
  rfRadiusBins?: number;
  rfWindowSeconds?: number;
}

export interface ProcedurePhaseMeta {
  id: number;
  key: string;
  title: string;
  shortTitle: string;
  stage?: string;
  model: PhaseModelAssetMeta;
  phases: PhaseClassMeta[];
  viterbiRecommended: boolean;
  viterbi: ViterbiConfig;
}

export interface ProcedureClassifierMeta {
  path: string;
  bytes: number;
  sha256: string;
  seeds: number;
  otherClassIndex: number;
  oodThreshold: number;
  labels: string[];
}

export interface PhaseChapter {
  phaseId: number;
  phaseKey: string;
  phaseLabel: string;
  color?: string;
  startSec: number;
  endSec: number;
  confidence: number;
}

export interface DemoCasePhaseMeta {
  caseId: string;
  groundTruthProcedure: string;
  detectedProcedure: string;
  confidence: number;
  procedureProbs: Record<string, number>;
  chaptersDefault: PhaseChapter[];
  chaptersCompleteSurgery: PhaseChapter[];
}

export interface PhaseMeta {
  version: string;
  binSeconds: number;
  maxSegmentGapSeconds: number;
  minSegmentSeconds: number;
  minSegmentBins: number;
  visionDim: number;
  procedureClassifier: ProcedureClassifierMeta;
  procedures: ProcedurePhaseMeta[];
  demoCases: Record<string, DemoCasePhaseMeta>;
}

export interface Binned3sSegment {
  segmentId: number;
  t0Sec: number;
  timestampsSec: Int32Array;
  validMask: Uint8Array;
  /** Row-major float32 [T * dim] */
  features: Float32Array;
  T: number;
}

/** Compact FP16 serialization of a 3-second binned segment for IndexedDB persistence. */
export interface StoredBinned3sSegment {
  segmentId: number;
  t0Sec: number;
  timestampsSec: ArrayBuffer;
  validMask: ArrayBuffer;
  featuresFp16: ArrayBuffer;
  T: number;
}

export interface ProcedureDetectionResult {
  detectedProcedure: string; // one of 6 supported keys or "other"
  isSupported: boolean;
  confidence: number; // max supported class probability
  probs: Record<string, number>;
}

export interface CasePhaseState {
  enabled: boolean;
  loading: boolean;
  loadingMessage?: string;
  error?: string;
  detection: ProcedureDetectionResult | null;
  /** Active procedure key for phase timeline, or null if unsupported/off */
  activeProcedureKey: string | null;
  /** True when user manually overrode the detected procedure */
  manualOverride: boolean;
  completeSurgeryMode: boolean;
  chaptersDefault: PhaseChapter[];
  chaptersCompleteSurgery: PhaseChapter[];
  /** Optional active phase filter (phaseKey) restricting search hits */
  filterPhaseKey: string | null;
}
