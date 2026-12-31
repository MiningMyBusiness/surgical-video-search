# Upgrade Guide: `v2` 6-Seed Combined Adapter (`liver+image-linear-decay`)

This note lists the remaining steps for the agent in `/Volumes/2tb-stinky-v2/projects/surgical-video-search` to finish upgrading from the 3-seed `liver` adapter (`v1`, `1536-d`) to the 6-seed `liver+image-linear-decay` combined adapter (`v2`, `3072-d`).

---

## 1. What Is Already Done

1. **Hugging Face Remote Assets (`v2/`):**
   * The complete updated asset bundle (`models/adapter_vision.onnx` `11.18 MB`, `models/adapter_text.onnx` `7.98 MB`, `demo/demo_features.bin` `21.77 MB`, plus unchanged `chest.onnx`, `medcpt.onnx`, and the 5 Open-H MP4s/WebPs) is already uploaded and live at:
     `https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2`
   * `v1/` was intentionally left untouched so the currently live GitHub Pages deployment keeps working without downtime until this commit deploys.
2. **Metadata, Fixtures & Local Media:**
   * Updated `public/meta/{adapter_meta.json, starter_queries.json, demo_manifest.json, vocab.json}` (`version: "v1-chest-liver+image-linear-decay"`, `numSeeds: 6`, `embedDimPerSeed: 512`, `dim: 3072`) have already been copied into `public/meta/`.
   * Updated `tests/fixtures/{parity_fixtures.json, sample_clip_parity.json}` have already been copied into `tests/fixtures/`.
   * Updated `docs/{webapp_implementation_plan.md, webapp_technical_contract.md}` have already been copied into `docs/`.
   * `public/media` already symlinks to `light-adapter-surgvideo-text/data/webapp_export/remote_assets`, so local development (`VITE_ASSET_BASE_URL=/media`) already points to the new 6-seed binaries.
3. **Core TypeScript Compatibility (Already Dynamic):**
   * `src/core/visionProjector.ts`, `src/core/queryEncoder.ts`, `src/core/search.ts` (`scoreFrames`), `src/core/searchEngine.ts`, `src/ui/app.ts` (`buildDemoCases`), and `tests/parity.test.ts` already compute `totalDim = meta.embedDimPerSeed * meta.numSeeds` (`512 * 6 = 3072`) and read `manifest.dim` (`3072`) dynamically.
   * Locally indexed videos stored in IndexedDB (`src/storage/libraryStore.ts`) persist raw `1536-d` `chest.onnx` features (`rawFeaturesFp16`), which did **not** change—so returning users' saved local videos will automatically re-project through the new 6-seed `adapter_vision.onnx` on load without re-indexing.

---

## 2. Remaining Code & Config Changes to Make in `surgical-video-search`

### Step 1: Switch Production Asset URL from `v1` to `v2` (2 Files — Critical!)
Both `.env.production` **and** `.github/workflows/deploy-pages.yml` set `VITE_ASSET_BASE_URL`. Update **both** from `/resolve/main/v1` to `/resolve/main/v2`:

1. **`.env.production` (line 1):**
   ```env
   VITE_ASSET_BASE_URL=https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2
   ```
2. **`.github/workflows/deploy-pages.yml` (line 43):**
   ```yaml
        env:
          VITE_ASSET_BASE_URL: https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2
   ```
   *(If `deploy-pages.yml` is left on `v1`, GitHub Actions will override `.env.production` at build time and fail with a byte-length mismatch when fetching the 3-seed `v1` `demo_features.bin` against the 6-seed `demo_manifest.json`!)*

### Step 2: Bump Cache API Name & Harden Cache Fallback (`src/core/assets.ts`)
1. In `src/core/assets.ts` (line 6), bump `ASSET_CACHE_NAME`:
   ```ts
   export const ASSET_CACHE_NAME = "surgical-video-search-assets-v2";
   ```
   *(Optional bonus cleanup: delete `"surgical-video-search-assets-v1"` once in the background on startup so returning users reclaim ~240 MB of old Cache API quota.)*
2. *(Recommended resilience in local dev)* In `fetchCachedBinary` (`src/core/assets.ts`), if `expectedBytes` is provided and the network `fetch(url)` returns a stale browser HTTP-cached response whose `bytes.byteLength !== expectedBytes`, retry `fetch(url, { signal, mode: "cors", cache: "reload" })` once before throwing a size-mismatch error. That prevents local dev (`/media/...` where the URL has no `/v2/` prefix) from ever failing if a developer's browser cached the old `/media/demo/demo_features.bin`.

### Step 3: Minor Default / Comment Tidy-Up
* `src/core/search.ts` (line 30): update the fallback default parameter in `combineQueryVectors(..., dim = 1536)` to `dim = 3072` (all callers already pass `totalDim` explicitly, and updating the default keeps standalone callers consistent) and update the JSDoc comment on `scoreFrames` (`default 6 seeds x 512-d = 3072-d`).
* `src/core/types.ts` (line 116): update JSDoc comment on `VideoCase.visionProj` (`Pre-projected 6-seed vision vectors [frameCount * 3072]`).

---

## 3. Verification & Deployment Checklist

Run these checks in `/Volumes/2tb-stinky-v2/projects/surgical-video-search`:

1. **Unit & Python Parity Suite (Vitest):**
   ```zsh
   npm test
   ```
   *Confirms 100% parity against the new 6-seed `3072-d` `tests/fixtures/parity_fixtures.json`.*
2. **Production Type-Check & Build:**
   ```zsh
   npm run build
   ```
3. **End-to-End Browser Tests (Playwright):**
   ```zsh
   npx playwright test
   ```
   *Confirms cold-load starter queries, on-device WASM `MedCPT + adapter_text` (`3072-d`), WebGPU local video indexing against the new `sample_clip_parity.json`, and zero-upload offline privacy.*
4. **Commit & Push to `main`:**
   * Commit the updated `public/meta/*.json`, `tests/fixtures/*.json`, `docs/*.md`, `.env.production`, `.github/workflows/deploy-pages.yml`, `src/core/assets.ts`, `src/core/search.ts`, and `src/core/types.ts`, then push to trigger `Deploy to GitHub Pages`.
