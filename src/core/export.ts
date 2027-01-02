import { findChapterAtTimestamp } from "./phaseMath.ts";
import type { PhaseChapter } from "./phaseTypes.ts";
import type { SearchHit, SearchResult } from "./types.ts";

export function formatTimestamp(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const mm = String(mins).padStart(2, "0");
  const ss = String(rem).padStart(2, "0");
  return hrs > 0 ? `${hrs}:${mm}:${ss}` : `${mm}:${ss}`;
}

const NUMERIC_LITERAL_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
const FORMULA_TRIGGER_RE = /^[\t\r ]*[=+\-@]/;

export function escapeCsvCell(val: string | number): string {
  let str = String(val);
  // Neutralize spreadsheet formula triggers (=, +, -, @) while keeping valid negative numbers intact
  if (
    typeof val === "string" &&
    FORMULA_TRIGGER_RE.test(str) &&
    !NUMERIC_LITERAL_RE.test(str.trim())
  ) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function buildHitsCsv(
  result: SearchResult,
  phaseChaptersByCase?: ReadonlyMap<string, readonly PhaseChapter[]>,
): string {
  const header = [
    "rank",
    "query",
    "case_id",
    "case_title",
    "procedure",
    "phase",
    "source",
    "timestamp_sec",
    "timestamp_formatted",
    "segment_id",
    "confidence_pct",
    "cosine_score",
  ];
  const rows = result.hits.map((h: SearchHit) => {
    const chapters = phaseChaptersByCase?.get(h.caseId);
    const ch = chapters ? findChapterAtTimestamp(chapters, h.timestampSec) : null;
    return [
      h.rank,
      result.query,
      h.caseId,
      h.caseTitle,
      h.procedure,
      ch?.phaseLabel ?? "",
      h.source,
      h.timestampSec,
      formatTimestamp(h.timestampSec),
      h.segmentId,
      (h.confidence * 100).toFixed(2),
      h.score.toFixed(6),
    ]
      .map(escapeCsvCell)
      .join(",");
  });
  return [header.join(","), ...rows].join("\n") + "\n";
}

export function buildHitsJson(
  result: SearchResult,
  phaseChaptersByCase?: ReadonlyMap<string, readonly PhaseChapter[]>,
): string {
  const detectedPhases: Record<
    string,
    Array<{
      phaseKey: string;
      phaseLabel: string;
      startSec: number;
      endSec: number;
      startFormatted: string;
      endFormatted: string;
      confidence: number;
    }>
  > = {};

  if (phaseChaptersByCase) {
    for (const [caseId, chapters] of phaseChaptersByCase.entries()) {
      if (chapters.length === 0) continue;
      detectedPhases[caseId] = chapters.map((ch) => ({
        phaseKey: ch.phaseKey,
        phaseLabel: ch.phaseLabel,
        startSec: ch.startSec,
        endSec: ch.endSec,
        startFormatted: formatTimestamp(ch.startSec),
        endFormatted: formatTimestamp(ch.endSec),
        confidence: ch.confidence,
      }));
    }
  }

  const payload = {
    query: result.query,
    wordings: result.wordings,
    weights: result.weights,
    encoderSource: result.encoderSource,
    exportedAt: new Date().toISOString(),
    hitCount: result.hits.length,
    hits: result.hits.map((h) => {
      const chapters = phaseChaptersByCase?.get(h.caseId);
      const ch = chapters ? findChapterAtTimestamp(chapters, h.timestampSec) : null;
      return {
        rank: h.rank,
        caseId: h.caseId,
        caseTitle: h.caseTitle,
        procedure: h.procedure,
        phase: ch
          ? {
              phaseKey: ch.phaseKey,
              phaseLabel: ch.phaseLabel,
              startSec: ch.startSec,
              endSec: ch.endSec,
              confidence: ch.confidence,
            }
          : null,
        source: h.source,
        timestampSec: h.timestampSec,
        timestampFormatted: formatTimestamp(h.timestampSec),
        segmentId: h.segmentId,
        confidence: Number(h.confidence.toFixed(6)),
        confidencePct: Number((h.confidence * 100).toFixed(2)),
        cosineScore: Number(h.score.toFixed(6)),
      };
    }),
    ...(Object.keys(detectedPhases).length > 0 ? { detectedPhases } : {}),
  };
  return JSON.stringify(payload, null, 2) + "\n";
}

export function triggerFileDownload(
  content: string,
  filename: string,
  mimeType: string,
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function slugifyFilename(text: string): string {
  return (
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "search-results"
  );
}
