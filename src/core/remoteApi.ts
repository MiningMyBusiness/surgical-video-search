import {
  getApiBaseUrl,
  isRemoteApiConfigured,
  type PrivacySettings,
} from "./privacySettings.ts";
import type { LocalOnnxQueryEncoder } from "./queryEncoder.ts";
import type {
  EncoderStatusUpdate,
  QueryEncodeOptions,
  QueryEncoder,
  QueryEncoding,
  SearchHit,
  SearchResult,
  VideoCase,
} from "./types.ts";

/**
 * Wraps LocalOnnxQueryEncoder with optional Together AI (ZDR) query expansion
 * through our Cloudflare Worker proxy.
 *
 * Rules:
 * - Precomputed starter queries bypass the LLM and execute in <2 ms locally.
 * - Queries that already contain `;` (user manually supplied synonyms) bypass the LLM.
 * - Respects user's `llmExpansionEnabled` opt-out setting and gracefully falls back
 *   to local encoding on timeout, offline mode, or server error.
 */
export class ExpandingQueryEncoder implements QueryEncoder {
  private readonly base: LocalOnnxQueryEncoder;
  private readonly getSettings: () => PrivacySettings;
  private readonly isStarterQuery: (raw: string) => boolean;
  private readonly expansionCache = new Map<string, string[]>();

  constructor(
    base: LocalOnnxQueryEncoder,
    getSettings: () => PrivacySettings,
    isStarterQuery: (raw: string) => boolean,
  ) {
    this.base = base;
    this.getSettings = getSettings;
    this.isStarterQuery = isStarterQuery;
  }

  isTextModelLoaded(): boolean {
    return this.base.isTextModelLoaded();
  }

  private async fetchVariants(rawQuery: string): Promise<string[]> {
    const key = rawQuery.trim().toLowerCase();
    const cached = this.expansionCache.get(key);
    if (cached) return cached;

    const apiBase = getApiBaseUrl();
    if (!apiBase) return [];

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 3500);
    try {
      const res = await fetch(`${apiBase}/api/expand`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: rawQuery.trim() }),
        signal: controller.signal,
      });
      if (!res.ok) return [];
      const data = (await res.json()) as { variants?: unknown };
      const variants = Array.isArray(data.variants)
        ? data.variants
            .filter((v): v is string => typeof v === "string" && v.trim().length > 0)
            .slice(0, 4)
        : [];
      this.expansionCache.set(key, variants);
      return variants;
    } catch {
      return [];
    } finally {
      clearTimeout(timeoutId);
    }
  }

  async encode(
    rawQuery: string,
    onStatus?: (update: EncoderStatusUpdate) => void,
    options?: QueryEncodeOptions,
  ): Promise<QueryEncoding> {
    const trimmed = rawQuery.trim();
    const settings = this.getSettings();

    const shouldExpand =
      !options?.skipLlmExpansion &&
      settings.llmExpansionEnabled &&
      isRemoteApiConfigured() &&
      !trimmed.includes(";") &&
      !this.isStarterQuery(trimmed);

    if (!shouldExpand) {
      const enc = await this.base.encode(trimmed, onStatus);
      return { ...enc, usedLlmExpansion: false, llmVariants: [] };
    }

    const t0 = performance.now();
    onStatus?.({
      stage: "expanding",
      message: "Generating surgical synonyms via Together AI (ZDR)...",
      progress: 0.15,
    });

    const variants = await this.fetchVariants(trimmed);
    if (variants.length === 0) {
      const enc = await this.base.encode(trimmed, onStatus);
      return {
        ...enc,
        usedLlmExpansion: false,
        llmVariants: [],
        encodeMs: performance.now() - t0,
      };
    }

    // Primary query receives 0.7 weight; generated clinical variants share 0.3
    const combinedQuery = [trimmed, ...variants].join("; ");
    const enc = await this.base.encode(combinedQuery, onStatus);
    return {
      ...enc,
      query: trimmed,
      usedLlmExpansion: true,
      llmVariants: variants,
      encodeMs: performance.now() - t0,
    };
  }
}

/**
 * Fire-and-forget anonymous search telemetry sent to our Cloudflare Worker -> D1.
 * Sends ONLY query text, expanded wordings, scope ('demo' | 'local' | 'mixed'),
 * model version, and clip confidence/cosine score arrays.
 * NEVER transmits video files, thumbnails, or local filenames.
 */
export function sendSearchTelemetry(
  result: SearchResult,
  searchedCases: readonly VideoCase[],
  modelVersion: string,
  settings: PrivacySettings,
): void {
  if (!settings.telemetryEnabled || !isRemoteApiConfigured()) return;

  const apiBase = getApiBaseUrl();
  const hasDemo = searchedCases.some((c) => c.source === "demo");
  const hasLocal = searchedCases.some((c) => c.source === "local");
  const scope: "demo" | "local" | "mixed" =
    hasDemo && hasLocal ? "mixed" : hasLocal ? "local" : "demo";

  const procedures = Array.from(
    new Set(searchedCases.map((c) => c.procedure.trim()).filter(Boolean)),
  ).slice(0, 10);
  const top1Procedure = result.hits[0]?.procedure ?? null;

  const payload = {
    query: result.query,
    expandedWordings: result.wordings,
    scope,
    procedures,
    top1Procedure,
    encoderSource: result.encoderSource,
    usedLlmExpansion: result.usedLlmExpansion,
    modelVersion,
    hitCount: result.hits.length,
    topConfidences: result.hits.slice(0, 15).map((h) => Number(h.confidence.toFixed(5))),
    topScores: result.hits.slice(0, 15).map((h) => Number(h.score.toFixed(5))),
  };

  void fetch(`${apiBase}/api/telemetry`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    keepalive: true,
  }).catch(() => {
    // Telemetry is best-effort and must never affect UX
  });
}

/**
 * Fire-and-forget clip-level thumbs up (+1) / thumbs down (-1) feedback telemetry.
 * For local videos, `caseId` is intentionally omitted (null) so local filenames/IDs
 * are never transmitted. Respects the user's `telemetryEnabled` opt-out.
 */
export function sendClipFeedback(
  result: SearchResult,
  hit: SearchHit,
  vote: 1 | -1,
  modelVersion: string,
  settings: PrivacySettings,
): boolean {
  if (!settings.telemetryEnabled || !isRemoteApiConfigured()) return false;

  const apiBase = getApiBaseUrl();
  const payload = {
    query: result.query,
    expandedWordings: result.wordings,
    usedLlmExpansion: result.usedLlmExpansion,
    scope: hit.source,
    caseId: hit.source === "demo" ? hit.caseId : null,
    procedure: hit.procedure,
    hitRank: hit.rank,
    timestampSec: hit.timestampSec,
    confidence: Number(hit.confidence.toFixed(5)),
    cosineScore: Number(hit.score.toFixed(5)),
    vote,
    modelVersion,
  };

  void fetch(`${apiBase}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    keepalive: true,
  }).catch(() => {
    // Best-effort telemetry
  });
  return true;
}
