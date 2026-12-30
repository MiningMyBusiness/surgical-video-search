/**
 * Cloudflare Worker proxy for Surgical Video Search:
 *   - POST /api/expand     -> Calls Together AI (ZDR) using server-side secret TOGETHER_API_KEY
 *                             to generate 2-4 surgical synonym phrasings.
 *   - POST /api/telemetry  -> Persists anonymous search text + match scores to Cloudflare D1
 *                             (never logs IPs, video filenames, or thumbnails).
 *   - GET  /api/health     -> Lightweight readiness check.
 */

interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  run(): Promise<unknown>;
}

interface D1Database {
  prepare(query: string): D1PreparedStatement;
}

export interface Env {
  TOGETHER_API_KEY?: string;
  TOGETHER_MODEL?: string;
  ALLOWED_ORIGINS?: string;
  TELEMETRY_DB?: D1Database;
}

const DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo";
const SYSTEM_PROMPT = `You are a surgical video retrieval assistant.
Given a user's short search query for a laparoscopic or robotic surgical video, return 2 to 4 concise, clinically accurate alternative phrasings (surgical actions, anatomical landmarks, or surgical instruments) describing the same visual moment.
Rules:
- Return ONLY a JSON object of the form {"variants": ["phrase 1", "phrase 2", "phrase 3"]}.
- Each variant must be 2 to 10 words long, plain English / clinical terminology, no semicolons.
- Do not repeat the original query verbatim.
- Focus on visually observable surgical scenes (instruments, tissue manipulation, anatomy, hemostasis, suturing).`;

// Lightweight per-isolate sliding-window rate limiter (protects Together AI quota)
const rateBuckets = new Map<string, number[]>();

function isRateLimited(key: string, maxPerMinute: number): boolean {
  const now = Date.now();
  const windowStart = now - 60_000;
  const timestamps = (rateBuckets.get(key) ?? []).filter((t) => t > windowStart);
  if (timestamps.length >= maxPerMinute) {
    rateBuckets.set(key, timestamps);
    return true;
  }
  timestamps.push(now);
  rateBuckets.set(key, timestamps);
  // Prevent unbounded memory growth across many unique clients
  if (rateBuckets.size > 5000) {
    rateBuckets.clear();
  }
  return false;
}

function getAllowedOrigins(env: Env): Set<string> {
  const raw =
    env.ALLOWED_ORIGINS ??
    "https://miningmybusiness.github.io,http://localhost:5173,http://127.0.0.1:4173";
  return new Set(
    raw
      .split(",")
      .map((s) => s.trim().replace(/\/+$/, ""))
      .filter(Boolean),
  );
}

function corsHeaders(origin: string | null, allowed: Set<string>): Record<string, string> {
  const normalized = origin ? origin.replace(/\/+$/, "") : "";
  if (normalized && allowed.has(normalized)) {
    return {
      "Access-Control-Allow-Origin": normalized,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Access-Control-Max-Age": "86400",
      Vary: "Origin",
    };
  }
  return { Vary: "Origin" };
}

function jsonResponse(
  body: unknown,
  status: number,
  headers: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...headers,
    },
  });
}

function sanitizeVariants(rawVariants: unknown, originalQuery: string): string[] {
  if (!Array.isArray(rawVariants)) return [];
  const origNorm = originalQuery.trim().toLowerCase();
  const seen = new Set<string>([origNorm]);
  const out: string[] = [];

  for (const item of rawVariants) {
    if (typeof item !== "string") continue;
    const cleaned = item
      .replace(/[;\r\n\t]+/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 100);
    if (cleaned.length < 2) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
    if (out.length >= 4) break;
  }
  return out;
}

async function handleExpand(
  request: Request,
  env: Env,
  headers: Record<string, string>,
): Promise<Response> {
  if (!env.TOGETHER_API_KEY) {
    return jsonResponse(
      { error: "Together AI API key is not configured on this Worker." },
      503,
      headers,
    );
  }

  const clientIp = request.headers.get("CF-Connecting-IP") ?? "unknown";
  if (isRateLimited(`expand:${clientIp}`, 30)) {
    return jsonResponse({ error: "Rate limit exceeded. Try again shortly." }, 429, headers);
  }

  let payload: { query?: unknown };
  try {
    payload = (await request.json()) as { query?: unknown };
  } catch {
    return jsonResponse({ error: "Invalid JSON body." }, 400, headers);
  }

  const rawQuery = typeof payload.query === "string" ? payload.query.trim() : "";
  if (rawQuery.length < 2 || rawQuery.length > 240) {
    return jsonResponse(
      { error: "Query must be between 2 and 240 characters." },
      400,
      headers,
    );
  }

  const model = env.TOGETHER_MODEL || DEFAULT_MODEL;
  const togetherRes = await fetch("https://api.together.xyz/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.TOGETHER_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model,
      temperature: 0.2,
      max_tokens: 140,
      response_format: { type: "json_object" },
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: `Surgical search query: "${rawQuery}"` },
      ],
    }),
  });

  if (!togetherRes.ok) {
    return jsonResponse(
      { error: `Together AI upstream error (HTTP ${togetherRes.status}).` },
      502,
      headers,
    );
  }

  const data = (await togetherRes.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const content = data.choices?.[0]?.message?.content ?? "{}";

  let parsed: { variants?: unknown } = {};
  try {
    parsed = JSON.parse(content) as { variants?: unknown };
  } catch {
    // Fallback if model wrapped JSON in markdown fences
    const match = content.match(/\{[\s\S]*\}/);
    if (match) {
      try {
        parsed = JSON.parse(match[0]) as { variants?: unknown };
      } catch {
        parsed = {};
      }
    }
  }

  const variants = sanitizeVariants(parsed.variants, rawQuery);
  return jsonResponse({ originalQuery: rawQuery, variants, model }, 200, headers);
}

async function handleTelemetry(
  request: Request,
  env: Env,
  headers: Record<string, string>,
): Promise<Response> {
  const clientIp = request.headers.get("CF-Connecting-IP") ?? "unknown";
  if (isRateLimited(`telemetry:${clientIp}`, 120)) {
    return new Response(null, { status: 429, headers });
  }

  let body: Record<string, unknown>;
  try {
    body = (await request.json()) as Record<string, unknown>;
  } catch {
    return jsonResponse({ error: "Invalid JSON body." }, 400, headers);
  }

  // Strictly whitelist anonymous search fields; drop everything else.
  const queryText =
    typeof body.query === "string" ? body.query.trim().slice(0, 300) : "";
  if (!queryText) {
    return jsonResponse({ error: "Missing query field." }, 400, headers);
  }

  const expandedWordings = Array.isArray(body.expandedWordings)
    ? body.expandedWordings
        .filter((w): w is string => typeof w === "string")
        .slice(0, 8)
        .map((w) => w.trim().slice(0, 120))
    : [];

  const scope =
    body.scope === "demo" || body.scope === "local" || body.scope === "mixed"
      ? body.scope
      : "demo";

  const procedures = Array.isArray(body.procedures)
    ? Array.from(
        new Set(
          body.procedures
            .filter((p): p is string => typeof p === "string")
            .map((p) => p.trim().slice(0, 64))
            .filter(Boolean),
        ),
      ).slice(0, 10)
    : [];

  const top1Procedure =
    typeof body.top1Procedure === "string" && body.top1Procedure.trim().length > 0
      ? body.top1Procedure.trim().slice(0, 64)
      : null;

  const encoderSource =
    body.encoderSource === "starter-cache" || body.encoderSource === "onnx-local"
      ? body.encoderSource
      : "onnx-local";

  const usedLlmExpansion = body.usedLlmExpansion === true ? 1 : 0;
  const modelVersion =
    typeof body.modelVersion === "string" ? body.modelVersion.slice(0, 64) : null;

  const topConfidences = Array.isArray(body.topConfidences)
    ? body.topConfidences
        .filter((n): n is number => typeof n === "number" && Number.isFinite(n))
        .slice(0, 15)
        .map((n) => Number(n.toFixed(5)))
    : [];

  const topScores = Array.isArray(body.topScores)
    ? body.topScores
        .filter((n): n is number => typeof n === "number" && Number.isFinite(n))
        .slice(0, 15)
        .map((n) => Number(n.toFixed(5)))
    : [];

  const hitCount =
    typeof body.hitCount === "number" && Number.isFinite(body.hitCount)
      ? Math.max(0, Math.min(100, Math.floor(body.hitCount)))
      : topConfidences.length;

  const top1Confidence = topConfidences.length > 0 ? topConfidences[0] : null;
  const top1Score = topScores.length > 0 ? topScores[0] : null;

  if (env.TELEMETRY_DB) {
    await env.TELEMETRY_DB.prepare(
      `INSERT INTO search_events (
        query_text,
        expanded_wordings_json,
        scope,
        procedures_json,
        top1_procedure,
        encoder_source,
        used_llm_expansion,
        model_version,
        hit_count,
        top1_confidence,
        top1_score,
        top_confidences_json,
        top_scores_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
      .bind(
        queryText,
        JSON.stringify(expandedWordings),
        scope,
        JSON.stringify(procedures),
        top1Procedure,
        encoderSource,
        usedLlmExpansion,
        modelVersion,
        hitCount,
        top1Confidence,
        top1Score,
        JSON.stringify(topConfidences),
        JSON.stringify(topScores),
      )
      .run();
  }

  return new Response(null, { status: 204, headers });
}

async function handleFeedback(
  request: Request,
  env: Env,
  headers: Record<string, string>,
): Promise<Response> {
  const clientIp = request.headers.get("CF-Connecting-IP") ?? "unknown";
  if (isRateLimited(`feedback:${clientIp}`, 120)) {
    return new Response(null, { status: 429, headers });
  }

  let body: Record<string, unknown>;
  try {
    body = (await request.json()) as Record<string, unknown>;
  } catch {
    return jsonResponse({ error: "Invalid JSON body." }, 400, headers);
  }

  const queryText =
    typeof body.query === "string" ? body.query.trim().slice(0, 300) : "";
  const vote = body.vote === 1 || body.vote === -1 ? body.vote : null;
  if (!queryText || vote === null) {
    return jsonResponse({ error: "Missing query or valid vote (1 or -1)." }, 400, headers);
  }

  const expandedWordings = Array.isArray(body.expandedWordings)
    ? body.expandedWordings
        .filter((w): w is string => typeof w === "string")
        .slice(0, 8)
        .map((w) => w.trim().slice(0, 120))
    : [];

  const usedLlmExpansion = body.usedLlmExpansion === true ? 1 : 0;
  const scope = body.scope === "local" ? "local" : "demo";
  // Never store local video IDs or filenames; only store public demo case IDs
  const caseId =
    scope === "demo" && typeof body.caseId === "string"
      ? body.caseId.trim().slice(0, 64)
      : null;
  const procedure =
    typeof body.procedure === "string" ? body.procedure.trim().slice(0, 64) : null;

  const hitRank =
    typeof body.hitRank === "number" && Number.isFinite(body.hitRank)
      ? Math.max(1, Math.min(100, Math.floor(body.hitRank)))
      : 1;
  const timestampSec =
    typeof body.timestampSec === "number" && Number.isFinite(body.timestampSec)
      ? Math.max(0, Math.floor(body.timestampSec))
      : null;
  const confidence =
    typeof body.confidence === "number" && Number.isFinite(body.confidence)
      ? Number(body.confidence.toFixed(5))
      : 0;
  const cosineScore =
    typeof body.cosineScore === "number" && Number.isFinite(body.cosineScore)
      ? Number(body.cosineScore.toFixed(5))
      : 0;
  const modelVersion =
    typeof body.modelVersion === "string" ? body.modelVersion.slice(0, 64) : null;

  if (env.TELEMETRY_DB) {
    await env.TELEMETRY_DB.prepare(
      `INSERT INTO clip_feedback (
        query_text,
        expanded_wordings_json,
        used_llm_expansion,
        scope,
        case_id,
        procedure,
        hit_rank,
        timestamp_sec,
        confidence,
        cosine_score,
        vote,
        model_version
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
      .bind(
        queryText,
        JSON.stringify(expandedWordings),
        usedLlmExpansion,
        scope,
        caseId,
        procedure,
        hitRank,
        timestampSec,
        confidence,
        cosineScore,
        vote,
        modelVersion,
      )
      .run();
  }

  return new Response(null, { status: 204, headers });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const allowed = getAllowedOrigins(env);
    const origin = request.headers.get("Origin");
    const headers = corsHeaders(origin, allowed);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers });
    }

    // Reject cross-origin POST requests from unrecognized origins
    if (
      request.method === "POST" &&
      origin &&
      !allowed.has(origin.replace(/\/+$/, ""))
    ) {
      return jsonResponse({ error: "Origin not allowed." }, 403, headers);
    }

    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/health") {
      return jsonResponse(
        {
          ok: true,
          model: env.TOGETHER_MODEL || DEFAULT_MODEL,
          hasTogetherKey: Boolean(env.TOGETHER_API_KEY),
          hasTelemetryDb: Boolean(env.TELEMETRY_DB),
        },
        200,
        headers,
      );
    }

    if (request.method === "POST" && url.pathname === "/api/expand") {
      return handleExpand(request, env, headers);
    }

    if (request.method === "POST" && url.pathname === "/api/telemetry") {
      return handleTelemetry(request, env, headers);
    }

    if (request.method === "POST" && url.pathname === "/api/feedback") {
      return handleFeedback(request, env, headers);
    }

    return jsonResponse({ error: "Not found." }, 404, headers);
  },
};
