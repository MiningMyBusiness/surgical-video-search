import { COMMON_PROCEDURES } from "./benchmark.ts";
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

const KNOWN_TELEMETRY_PROCEDURES = new Set<string>([
  "hysterectomy",
  "inguinal_hernia",
  "cholecystectomy",
  "gastric_bypass",
  "lung_resection",
  "liver_resection",
  "prostatectomy",
  "local_video",
  ...COMMON_PROCEDURES.map((p) => p.toLowerCase()),
  ...COMMON_PROCEDURES.map((p) =>
    p
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, ""),
  ),
]);

/**
 * Redact arbitrary custom procedure strings on local videos before sending telemetry
 * so accidental case notes or identifiers in custom procedure fields never leave the browser.
 */
export function sanitizeTelemetryProcedure(
  procedure: string,
  source: "demo" | "local",
): string {
  const trimmed = procedure.trim();
  if (!trimmed) return source === "local" ? "local_video" : "unknown";
  if (source === "demo") return trimmed.slice(0, 64);
  const lower = trimmed.toLowerCase();
  const slug = lower.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  if (KNOWN_TELEMETRY_PROCEDURES.has(lower) || KNOWN_TELEMETRY_PROCEDURES.has(slug)) {
    return trimmed.slice(0, 64);
  }
  return "custom_local";
}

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

  private async fetchVariants(
    rawQuery: string,
    externalSignal?: AbortSignal,
  ): Promise<string[]> {
    const key = rawQuery.trim().toLowerCase();
    const cached = this.expansionCache.get(key);
    if (cached) return cached;

    const apiBase = getApiBaseUrl();
    if (!apiBase || externalSignal?.aborted) return [];

    const controller = new AbortController();
    const onExternalAbort = () => controller.abort();
    externalSignal?.addEventListener("abort", onExternalAbort, { once: true });
    const timeoutId = globalThis.setTimeout(() => controller.abort(), 3500);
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
      externalSignal?.removeEventListener("abort", onExternalAbort);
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
      const enc = await this.base.encode(trimmed, onStatus, options);
      return { ...enc, usedLlmExpansion: false, llmVariants: [] };
    }

    const t0 = performance.now();
    onStatus?.({
      stage: "expanding",
      message: "Generating surgical synonyms via Together AI (ZDR)...",
      progress: 0.15,
    });

    const variants = await this.fetchVariants(trimmed, options?.signal);
    if (options?.signal?.aborted) {
      throw new DOMException("Search superseded by a newer query.", "AbortError");
    }
    if (variants.length === 0) {
      const enc = await this.base.encode(trimmed, onStatus, options);
      return {
        ...enc,
        usedLlmExpansion: false,
        llmVariants: [],
        encodeMs: performance.now() - t0,
      };
    }

    // Primary query receives 0.7 weight; generated clinical variants share 0.3
    const combinedQuery = [trimmed, ...variants].join("; ");
    const enc = await this.base.encode(combinedQuery, onStatus, options);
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
    new Set(
      searchedCases
        .map((c) => sanitizeTelemetryProcedure(c.procedure, c.source))
        .filter(Boolean),
    ),
  ).slice(0, 10);
  const top1Hit = result.hits[0];
  const top1Procedure = top1Hit
    ? sanitizeTelemetryProcedure(top1Hit.procedure, top1Hit.source)
    : null;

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
    procedure: sanitizeTelemetryProcedure(hit.procedure, hit.source),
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
