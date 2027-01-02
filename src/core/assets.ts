/**
 * Asset URL resolution & Cache API persistence for large immutable binaries
 * (ONNX models and demo_features.bin).
 */

export const ASSET_CACHE_NAME = "surgical-video-search-assets-v2";
const LEGACY_CACHE_NAMES = ["surgical-video-search-assets-v1"] as const;
const VERIFIED_SHA256_HEADER = "X-Asset-Sha256";

export async function computeSha256Hex(bytes: Uint8Array): Promise<string | null> {
  if (typeof crypto === "undefined" || !crypto.subtle) {
    return null;
  }
  const view =
    bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? (bytes.buffer as ArrayBuffer)
      : (bytes.buffer.slice(
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength,
        ) as ArrayBuffer);
  const digest = await crypto.subtle.digest("SHA-256", view);
  const arr = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < arr.length; i++) {
    hex += arr[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function getAppBaseHref(): string {
  const base = import.meta.env.BASE_URL || "/";
  if (typeof self !== "undefined" && self.location?.origin) {
    return new URL(base, self.location.origin).href;
  }
  return base;
}

/** Resolve a file in `public/meta/` (hosted on GitHub Pages alongside the app bundle). */
export function resolveMetaUrl(filename: string): string {
  const clean = filename.replace(/^\/+/, "");
  return new URL(`meta/${clean}`, getAppBaseHref()).href;
}

/** Resolve a file in `public/vendor/` (vendored ORT / mediabunny). */
export function resolveVendorUrl(filename: string): string {
  const clean = filename.replace(/^\/+/, "");
  return new URL(`vendor/${clean}`, getAppBaseHref()).href;
}

/**
 * Resolve a large binary/media asset (models/*.onnx, demo/*) against VITE_ASSET_BASE_URL.
 * - Dev: VITE_ASSET_BASE_URL=/media
 * - Prod: VITE_ASSET_BASE_URL=https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2
 */
export function resolveAssetUrl(relativePath: string): string {
  const cleanRel = relativePath.replace(/^\/+/, "");
  const rawBase = (import.meta.env.VITE_ASSET_BASE_URL || "/media").replace(/\/+$/, "");

  if (/^https?:\/\//i.test(rawBase)) {
    return `${rawBase}/${cleanRel}`;
  }

  const basePath = rawBase.startsWith("/") ? rawBase : `/${rawBase}`;
  if (typeof self !== "undefined" && self.location?.origin) {
    return `${self.location.origin}${basePath}/${cleanRel}`;
  }
  return `${basePath}/${cleanRel}`;
}

export interface DownloadProgress {
  loadedBytes: number;
  totalBytes: number;
  progress: number;
  fromCache: boolean;
}

/** Remove legacy v1 Cache API buckets in the background so returning users reclaim storage quota. */
export async function cleanupLegacyAssetCaches(): Promise<void> {
  if (typeof caches === "undefined") return;
  for (const name of LEGACY_CACHE_NAMES) {
    try {
      await caches.delete(name);
    } catch {
      // Non-fatal in restricted contexts
    }
  }
}

async function downloadFromNetwork(
  url: string,
  relativePath: string,
  expectedBytes?: number,
  onProgress?: (p: DownloadProgress) => void,
  signal?: AbortSignal,
  cacheMode?: RequestCache,
): Promise<Uint8Array> {
  const response = await fetch(url, {
    signal,
    mode: "cors",
    ...(cacheMode ? { cache: cacheMode } : {}),
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch ${relativePath} (HTTP ${response.status})`);
  }

  const headerLen = Number(response.headers.get("content-length") || "0");
  const totalBytes = expectedBytes || headerLen || 0;

  let bytes: Uint8Array;
  if (response.body) {
    const reader = response.body.getReader();
    if (totalBytes > 0) {
      bytes = new Uint8Array(totalBytes);
      let offset = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (offset + value.byteLength > bytes.byteLength) {
          // Content-Length underestimated; grow buffer cleanly
          const grown = new Uint8Array(offset + value.byteLength);
          grown.set(bytes.subarray(0, offset), 0);
          bytes = grown;
        }
        bytes.set(value, offset);
        offset += value.byteLength;
        onProgress?.({
          loadedBytes: offset,
          totalBytes: Math.max(totalBytes, offset),
          progress: Math.min(1, offset / Math.max(totalBytes, offset)),
          fromCache: false,
        });
      }
      if (offset !== bytes.byteLength) {
        bytes = bytes.subarray(0, offset);
      }
    } else {
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.({
          loadedBytes: loaded,
          totalBytes: 0,
          progress: 0,
          fromCache: false,
        });
      }
      bytes = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
    onProgress?.({
      loadedBytes: bytes.byteLength,
      totalBytes: bytes.byteLength,
      progress: 1,
      fromCache: false,
    });
  }

  return bytes;
}

/**
 * Fetch an immutable binary asset with Cache API persistence and streaming progress.
 * Subsequent loads return from the browser Cache API instantaneously and work offline.
 */
export async function fetchCachedBinary(
  relativePath: string,
  expectedBytes?: number,
  onProgress?: (p: DownloadProgress) => void,
  signal?: AbortSignal,
  expectedSha256?: string,
): Promise<Uint8Array> {
  const url = resolveAssetUrl(relativePath);
  const canCache = typeof caches !== "undefined";
  const normSha = expectedSha256?.trim().toLowerCase() || undefined;

  const matchesIntegrity = async (
    bytes: Uint8Array,
    preverifiedHeader?: string | null,
  ): Promise<{ ok: boolean; actualSha?: string | null }> => {
    if (expectedBytes && bytes.byteLength !== expectedBytes) {
      return { ok: false };
    }
    if (!normSha) {
      return { ok: true };
    }
    if (preverifiedHeader && preverifiedHeader.toLowerCase() === normSha) {
      return { ok: true, actualSha: normSha };
    }
    const actualSha = await computeSha256Hex(bytes);
    if (actualSha !== null && actualSha !== normSha) {
      return { ok: false, actualSha };
    }
    return { ok: true, actualSha };
  };

  if (canCache) {
    try {
      const cache = await caches.open(ASSET_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        const buf = await cached.arrayBuffer();
        const bytes = new Uint8Array(buf);
        const headerSha = cached.headers.get(VERIFIED_SHA256_HEADER);
        const check = await matchesIntegrity(bytes, headerSha);
        if (check.ok) {
          // Stamp legacy cache entries so subsequent loads skip re-hashing
          if (normSha && !headerSha && check.actualSha === normSha) {
            const copy = new Uint8Array(bytes.byteLength);
            copy.set(bytes);
            await cache
              .put(
                url,
                new Response(copy.buffer, {
                  status: 200,
                  headers: {
                    "Content-Type": "application/octet-stream",
                    "Content-Length": String(bytes.byteLength),
                    [VERIFIED_SHA256_HEADER]: normSha,
                  },
                }),
              )
              .catch(() => {});
          }
          onProgress?.({
            loadedBytes: bytes.byteLength,
            totalBytes: bytes.byteLength,
            progress: 1,
            fromCache: true,
          });
          return bytes;
        }
        await cache.delete(url).catch(() => {});
      }
    } catch {
      // Cache API unavailable (e.g., restricted context) — fall through to network
    }
  }

  let bytes = await downloadFromNetwork(url, relativePath, expectedBytes, onProgress, signal);
  let check = await matchesIntegrity(bytes);

  // If browser HTTP cache returned a stale/corrupted version, retry once bypassing HTTP cache.
  if (!check.ok) {
    bytes = await downloadFromNetwork(
      url,
      relativePath,
      expectedBytes,
      onProgress,
      signal,
      "reload",
    );
    check = await matchesIntegrity(bytes);
  }

  if (expectedBytes && bytes.byteLength !== expectedBytes) {
    throw new Error(
      `Asset ${relativePath} size mismatch: got ${bytes.byteLength} bytes, expected ${expectedBytes}`,
    );
  }
  if (!check.ok && normSha) {
    throw new Error(
      `Asset ${relativePath} SHA-256 integrity mismatch: got ${check.actualSha ?? "unknown"}, expected ${normSha}`,
    );
  }

  // Persist into Cache API for instant reload & offline reuse
  if (canCache) {
    try {
      const cache = await caches.open(ASSET_CACHE_NAME);
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      const headers: Record<string, string> = {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(bytes.byteLength),
      };
      if (normSha && check.actualSha === normSha) {
        headers[VERIFIED_SHA256_HEADER] = normSha;
      }
      await cache.put(
        url,
        new Response(copy.buffer, {
          status: 200,
          headers,
        }),
      );
    } catch {
      // Quota exceeded or private browsing — non-fatal
    }
  }

  return bytes;
}

export interface CachedAssetInfo {
  url: string;
  label: string;
  bytes: number;
}

/** Inspect cached model/feature entries currently stored in the browser Cache API. */
export async function listCachedAssets(): Promise<CachedAssetInfo[]> {
  if (typeof caches === "undefined") return [];
  try {
    const cache = await caches.open(ASSET_CACHE_NAME);
    const keys = await cache.keys();
    const out: CachedAssetInfo[] = [];
    for (const req of keys) {
      const res = await cache.match(req);
      if (!res) continue;
      const cl = Number(res.headers.get("content-length") || "0");
      const bytes = cl || (await res.clone().arrayBuffer()).byteLength;
      const parts = req.url.split("/");
      out.push({
        url: req.url,
        label: parts[parts.length - 1] || req.url,
        bytes,
      });
    }
    return out;
  } catch {
    return [];
  }
}

/** Clear all cached ONNX models and binary features from the Cache API. */
export async function clearAssetCache(): Promise<void> {
  if (typeof caches === "undefined") return;
  await caches.delete(ASSET_CACHE_NAME);
  await cleanupLegacyAssetCaches();
}
