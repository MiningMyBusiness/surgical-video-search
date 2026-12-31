import { findChapterAtTimestamp } from "./phaseMath.ts";
import type { PhaseChapter } from "./phaseTypes.ts";
import { mergedHits, scoreFrames, stripAroundHit } from "./search.ts";
import type {
  AdapterMeta,
  CaseTimelineScores,
  QueryEncoding,
  SearchHit,
  SearchResult,
  VideoCase,
} from "./types.ts";

/**
 * Execute ranked retrieval across one or more VideoCases using a pre-encoded
 * multi-seed query vector, returning top-K non-maximum-suppressed hits and
 * per-case calibrated confidence timelines.
 */
export function searchVideoCases(
  cases: readonly VideoCase[],
  encoding: QueryEncoding,
  meta: AdapterMeta,
  topK = 15,
): SearchResult {
  const t0 = performance.now();

  let totalFrames = 0;
  for (const c of cases) totalFrames += c.frameCount;

  const timelines = new Map<string, CaseTimelineScores>();

  if (totalFrames === 0) {
    return {
      query: encoding.query,
      wordings: encoding.wordings,
      weights: encoding.weights,
      encoderSource: encoding.source,
      usedLlmExpansion: Boolean(encoding.usedLlmExpansion),
      llmVariants: encoding.llmVariants ?? [],
      encodeMs: encoding.encodeMs,
      searchMs: performance.now() - t0,
      hits: [],
      timelines,
    };
  }

  const allScores = new Float32Array(totalFrames);
  const allConfidences = new Float32Array(totalFrames);
  const allVideoIds = new Array<string>(totalFrames);
  const allSegmentIds = new Int32Array(totalFrames);
  const allTimestamps = new Int32Array(totalFrames);
  const allLocalIdx = new Int32Array(totalFrames);
  const caseById = new Map<string, VideoCase>();

  let offset = 0;
  for (const c of cases) {
    caseById.set(c.id, c);
    if (c.frameCount === 0) continue;

    const { scores, confidences } = scoreFrames(
      c.visionProj,
      encoding.vector,
      meta.seeds,
      meta.embedDimPerSeed,
    );

    timelines.set(c.id, {
      caseId: c.id,
      timestampsSec: c.timestampsSec,
      segmentIds: c.segmentIds,
      scores,
      confidences,
    });

    allScores.set(scores, offset);
    allConfidences.set(confidences, offset);
    allSegmentIds.set(c.segmentIds, offset);
    allTimestamps.set(c.timestampsSec, offset);
    for (let i = 0; i < c.frameCount; i++) {
      allVideoIds[offset + i] = c.id;
      allLocalIdx[offset + i] = i;
    }
    offset += c.frameCount;
  }

  const hitGlobalRows = mergedHits(
    allScores,
    allVideoIds,
    allSegmentIds,
    allTimestamps,
    topK,
    meta.hitWindowSeconds,
  );

  const hits: SearchHit[] = hitGlobalRows.map((globalRowIdx, idx) => {
    const caseId = allVideoIds[globalRowIdx];
    const videoCase = caseById.get(caseId)!;
    const stripGlobal = stripAroundHit(
      globalRowIdx,
      allVideoIds,
      allSegmentIds,
      allTimestamps,
      [-2, 0, 2],
    );

    return {
      rank: idx + 1,
      caseId,
      caseTitle: videoCase.title,
      procedure: videoCase.procedure,
      source: videoCase.source,
      localFrameIdx: allLocalIdx[globalRowIdx],
      globalRowIdx,
      timestampSec: allTimestamps[globalRowIdx],
      segmentId: allSegmentIds[globalRowIdx],
      score: allScores[globalRowIdx],
      confidence: allConfidences[globalRowIdx],
      stripLocalIndices: stripGlobal.map((g) => allLocalIdx[g]),
    };
  });

  return {
    query: encoding.query,
    wordings: encoding.wordings,
    weights: encoding.weights,
    encoderSource: encoding.source,
    usedLlmExpansion: Boolean(encoding.usedLlmExpansion),
    llmVariants: encoding.llmVariants ?? [],
    encodeMs: encoding.encodeMs,
    searchMs: performance.now() - t0,
    hits,
    timelines,
  };
}

/**
 * Compute top-K NMS-merged hits restricted to frames inside a selected surgical phase
 * on `videoCase`, using precomputed `CaseTimelineScores` (zero re-encoding/re-scoring).
 */
export function computePhaseFilteredHits(
  videoCase: VideoCase,
  timeline: CaseTimelineScores,
  chapters: readonly PhaseChapter[],
  phaseKey: string,
  hitWindowSeconds = 5,
  topK = 15,
): SearchHit[] {
  if (videoCase.frameCount === 0 || chapters.length === 0) return [];

  const candidateLocalIdxs: number[] = [];
  for (let i = 0; i < timeline.timestampsSec.length; i++) {
    const ch = findChapterAtTimestamp(chapters, timeline.timestampsSec[i]);
    if (ch && ch.phaseKey === phaseKey) {
      candidateLocalIdxs.push(i);
    }
  }
  if (candidateLocalIdxs.length === 0) return [];

  const m = candidateLocalIdxs.length;
  const subScores = new Float32Array(m);
  const subVideoIds = new Array<string>(m).fill(videoCase.id);
  const subSegIds = new Int32Array(m);
  const subTimestamps = new Int32Array(m);

  for (let k = 0; k < m; k++) {
    const localIdx = candidateLocalIdxs[k];
    subScores[k] = timeline.scores[localIdx];
    subSegIds[k] = timeline.segmentIds[localIdx];
    subTimestamps[k] = timeline.timestampsSec[localIdx];
  }

  const pickedSubRows = mergedHits(
    subScores,
    subVideoIds,
    subSegIds,
    subTimestamps,
    topK,
    hitWindowSeconds,
  );

  const fullVideoIds = new Array<string>(videoCase.frameCount).fill(videoCase.id);

  return pickedSubRows.map((subRow, idx) => {
    const localFrameIdx = candidateLocalIdxs[subRow];
    const stripLocalIndices = stripAroundHit(
      localFrameIdx,
      fullVideoIds,
      videoCase.segmentIds,
      videoCase.timestampsSec,
      [-2, 0, 2],
    );
    return {
      rank: idx + 1,
      caseId: videoCase.id,
      caseTitle: videoCase.title,
      procedure: videoCase.procedure,
      source: videoCase.source,
      localFrameIdx,
      globalRowIdx: localFrameIdx,
      timestampSec: timeline.timestampsSec[localFrameIdx],
      segmentId: timeline.segmentIds[localFrameIdx],
      score: timeline.scores[localFrameIdx],
      confidence: timeline.confidences[localFrameIdx],
      stripLocalIndices,
    };
  });
}
