// Generated / synchronized Worker binding and runtime types for surgical-video-search-api.
// Re-generate after binding updates in wrangler.jsonc via `npx wrangler types`.

export interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  run(): Promise<unknown>;
}

export interface D1Database {
  prepare(query: string): D1PreparedStatement;
}

export interface RateLimit {
  limit(options: { key: string }): Promise<{ success: boolean }>;
}

export interface ExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
  passThroughOnException(): void;
}

export interface ExportedHandler<E = Env> {
  fetch(request: Request, env: E, ctx: ExecutionContext): Promise<Response>;
}

export interface Env {
  TOGETHER_API_KEY?: string;
  TOGETHER_MODEL?: string;
  ALLOWED_ORIGINS?: string;
  TELEMETRY_DB?: D1Database;
  EXPAND_RATE_LIMITER?: RateLimit;
  TELEMETRY_RATE_LIMITER?: RateLimit;
}
