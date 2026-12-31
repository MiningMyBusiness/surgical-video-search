# Surgical Video Search — Implementation & Testing Plan

This document specifies the architecture, deployment setup (**GitHub Pages + Public Hugging Face Static Dataset Repo**), phased implementation roadmap, and automated verification suite for the **100% static, client-side Surgical Video Search web application**.

Work is split cleanly across two repositories:
1. **Model & Demo Asset Producer (`light-adapter-surgvideo-text`)**: Python scripts that export the trained vision student (`chest`), the 6-seed combined multimodal adapter (`liver+image-linear-decay`, combining 3 MLP-vision seeds and 3 linear-vision seeds for stronger Critical View of Safety retrieval), the in-browser `MedCPT` text encoder + WordPiece vocabulary, deterministic parity fixtures, and 5 stitched & pre-indexed clinical cases from **Open-H-Embodiment (`cmr_surgical`, CC BY 4.0)**.
2. **Static Web Application (`surgical-video-search`)**: A zero-backend TypeScript + Vite single-page app deployed to **GitHub Pages** that fetches immutable binary weights/media from **Hugging Face** and supports both **instant pre-indexed clinical demo search** (works on any browser, even without WebGPU) and **100% private on-device WebGPU indexing** of a user's local surgical recordings.

---

## 1. Architecture & Hosting Topology (GitHub Pages + Hugging Face)

```mermaid
flowchart LR
    subgraph Repo1["1. light-adapter-surgvideo-text (Local Python Build)"]
        PT["chest (ConvNeXt-Tiny)<br/>+ liver+image-linear-decay (6 seeds)<br/>+ MedCPT-Query-Encoder"] --> EXP["14_export_webapp.py"]
        OH["Open-H cmr_surgical<br/>(val-split episodes)"] --> DEMO["15_build_openh_demo.py"]
    end

    subgraph HF["2. Public Hugging Face Dataset Repo (Unsharded Binary CDN)"]
        EXP --> HF_MODELS["v1/models/<br/>chest.onnx (~58.6 MB)<br/>medcpt.onnx (~218.9 MB)<br/>adapter_vision.onnx (~11 MB)<br/>adapter_text.onnx (~8 MB)"]
        DEMO --> HF_DEMO["v1/demo/<br/>cases/*.mp4 (5 stitched cases)<br/>cases/*.webp (sprite strips)<br/>demo_features.bin (~21.8 MB)"]
    end

    subgraph GHP["3. GitHub Pages (surgical-video-search Static App <2 MB)"]
        CODE["index.html + TS/Vite Bundle<br/>vocab.json + adapter_meta.json<br/>starter_queries.json + demo_manifest.json"]
    end

    subgraph Client["4. User Browser (Zero Backend Compute)"]
        GHP --> UI["Search & Timeline Heatmap UI"]
        HF_DEMO -- "HTTP Range (206) + CORS" --> UI
        HF_MODELS -- "Lazy fetch & Cache API" --> WORKER["Web Worker:<br/>mediabunny + resizeBicubic +<br/>WebGPU chest.onnx + medcpt.onnx"]
        LOCAL["User Local .mp4/.mov<br/>(Never Uploaded)"] --> WORKER
        WORKER --> IDB["OPFS / IndexedDB<br/>(1536-d FP16, ~11 MB/hr)"]
        IDB --> UI
    end
```

### 1.1 Why GitHub Pages + Public Hugging Face Dataset Repo Works Cleanly
* **No file sharding or Git LFS headaches:** GitHub Pages hosts only the lightweight web application bundle and small JSON metadata (`< 2 MB` total in git). All large immutable binaries (`.onnx` weights, stitched `.mp4` videos, `.webp` sprite sheets, and `demo_features.bin`) live in a public Hugging Face **Dataset** repository (e.g., `https://huggingface.co/datasets/<hf-username>/surgical-video-search-assets`), which supports multi-gigabyte files natively for free without sharding.
* **Native Video Scrubbing & Browser Caching:** Hugging Face `resolve/main/...` endpoints serve `Access-Control-Allow-Origin: *` CORS headers, immutable ETag/redirect URLs, and HTTP `206 Partial Content` (`Range` requests), allowing `<video>` players on GitHub Pages to seek instantaneously into a 20-minute MP4 without downloading the whole file.
* **Clean Version Pinning:** Prefixing assets on Hugging Face with a version folder (`v1/models/...`, `v1/demo/...`) lets you upload `v2/` (e.g., after post-Gate-2 adapter training) without breaking cached `v1/` sessions during deployment.

### 1.2 Environment Configuration & Critical Hugging Face CSP Rules
* **Configurable Asset Base URL (`VITE_ASSET_BASE_URL`):**
  * **Local Development (`.env.development`):** `VITE_ASSET_BASE_URL=/media` — reads directly from `public/media/` (populated or symlinked from `light-adapter-surgvideo-text/data/webapp_export/`), enabling 100% offline local development and Playwright testing.
  * **Production GitHub Pages (`.env.production`):** `VITE_ASSET_BASE_URL=https://huggingface.co/datasets/<hf-username>/surgical-video-search-assets/resolve/main/v1`, built with Vite `base: "/surgical-video-search/"` (matching the GitHub repo name).
* **Hugging Face 302 Redirects & `Content-Security-Policy`:**
  * Requests to `https://huggingface.co/datasets/.../resolve/main/...` issue an HTTP `302` redirect to Hugging Face's storage/CDN domains (`https://*.hf.co`, e.g., `cas-bridge.xethub.hf.co` or `cdn-lfs*.hf.co`, and `https://*.huggingface.co`).
  * Under browser CSP rules, **redirect destinations must also be whitelisted**. The app's `<meta http-equiv="Content-Security-Policy">` must be:
    ```html
    <meta http-equiv="Content-Security-Policy" content="
      default-src 'none';
      script-src 'self' 'wasm-unsafe-eval' blob:;
      worker-src 'self' blob:;
      style-src 'self' 'unsafe-inline';
      connect-src 'self' blob: https://huggingface.co https://*.hf.co https://*.huggingface.co;
      media-src 'self' blob: https://huggingface.co https://*.hf.co https://*.huggingface.co;
      img-src 'self' blob: data: https://huggingface.co https://*.hf.co https://*.huggingface.co;
    ">
    ```
  * Any `<video>` or `<img>` element loading cross-origin Hugging Face media must set `crossorigin="anonymous"` if frames/canvases are ever inspected, or standard `<video preload="metadata">` for pure playback.

---

## 2. Core Technical Design Decisions

### 2.1 Decoupled Vision Backbone (`chest`) and Combined Adapter (`liver+image-linear-decay`)
* **Vision Student (`chest.onnx`, ~58.6 MB FP16):** Exported from `data/distill/chest/last.pt` (`ConvNeXt-Tiny` + `Linear(768, 1536)` + baked-in teacher `mean`/`std` scaling buffers). Outputs raw `1536-d` features.
* **Temporal Pooling Before Projection:** The combined `liver+image-linear-decay` adapter (`data/adapters/liver/seed{0,1,2}.pt` + `data/adapters/image-linear-decay/seed{0,1,2}.pt`, 6 models total, `3072-d` concatenated embedding) uses **9-second centered temporal pooling** (`pool_seconds = 9`) over raw `1536-d` features within the same video/segment (ignoring dropped black frames), *before* passing through `Adapter.encode_vision` (where `liver` uses the 2-layer `ProjectionHead` and `image-linear-decay` uses a bias-free single `LinearHead`).
* **Hot-Swappable Adapter (`adapter_vision.onnx` ~11 MB, `adapter_text.onnx` ~8 MB):** Storing raw `1536-d` FP16 embeddings (`~11 MB` per hour of 1 fps video) in the browser's OPFS / IndexedDB means upgrading the adapter (such as moving from 3-seed `liver` to 6-seed `liver+image-linear-decay`) never requires users to re-decode or re-run `ConvNeXt-Tiny` on their local surgical videos—re-projecting 1 hour of cached `1536-d` vectors through `adapter_vision.onnx` takes `< 35 ms`.

### 2.2 100% Client-Side Text Query Pipeline (`MedCPT` + Future Expansion Hook)
* **In-Browser Text ONNX (`medcpt.onnx` + `adapter_text.onnx`):**
  * Exports `ncbi/MedCPT-Query-Encoder` with internal `token_type_ids = 0` and first-token (`hidden[:, 0]`) pooling baked into the graph (`(input_ids, attention_mask) → [B, 768]`).
  * **Precision Check During Export:** `14_export_webapp.py` benchmarks both FP16 (`~218 MB`) and dynamic INT8 (`~110 MB`) against PyTorch FP32 across all validation queries. Because Hugging Face removes the 100 MB file ceiling, we can ship whichever precision passes strict accuracy (`cosine ≥ 0.990` and `< 0.3` val mAP delta for INT8; otherwise FP16) while verifying fast execution on both WebGPU and WASM SIMD (so browsers without WebGPU can still run custom free-text queries on the pre-indexed demo!).
* **Zero-Wait Demo Cold Start (`starter_queries.json`):**
  * Precomputes `liver` query embeddings for ~25 clinical starter queries (~150 KB JSON shipped in the GitHub Pages app bundle). Clicking any starter query chip executes search in `< 2 ms` on initial page load before `medcpt.onnx` has even been downloaded.
* **Dependency-Free WordPiece Tokenizer (`src/core/tokenizer.ts`):**
  * Pure TypeScript BERT `uncased` WordPiece tokenizer reading `vocab.json` (~230 KB). Note: `MedCPT` uses `PubMedBERT`'s vocabulary IDs (`[PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4`), **not** standard `bert-base-uncased` IDs (`101`/`102`)—ids must always be looked up from `vocab.json`.
* **Extensibility Hook for Future Server-Side LLM Query Expansion:**
  * Define a clean `QueryEncoder` interface (`encode(query: string): Promise<QueryEncoding>`). Version 1 ships `LocalOnnxQueryEncoder` (supporting `;`-separated multi-phrasing with `0.7` weight on the primary phrasing and `0.3 / (n - 1)` on additional phrasings). Adding optional server-side LLM expansion later is a single plug-in implementation with offline fallback to `LocalOnnxQueryEncoder`.

### 2.3 Low-Memory Streaming Web Worker for Local Video Indexing
* Unlike `web_test/test.js` (which buffered all decoded `224×224×3` float32 frames in RAM to benchmark two models back-to-back, consuming ~2.17 GB RAM per hour of video), `src/worker/indexer.worker.ts` streams frames in **micro-batches of 8**:
  1. Decode 1 frame per integer second (`0, 1, 2, ...`) via `mediabunny` (`WebCodecs` hardware decode with HTML5 `<video>` seek fallback).
  2. Drop blacked-out frames (`max_pixel_luminance <= 8`, matching `1_prepare_captions.py`) while keeping exact `timestamp_sec`.
  3. Resize via exact Pillow fixed-point bicubic (`resize.ts`), normalize with ImageNet mean/std, run `chest.onnx` on WebGPU every 8 valid frames, store `1536-d` FP16 vectors + compact `160×90` WebP thumbnails in IndexedDB/OPFS, and immediately release pixel buffers (`< 80 MB` flat JS heap on multi-hour surgeries).

### 2.4 Open-H-Embodiment Demo Cases (`cmr_surgical`, CC BY 4.0)
* **Why Open-H:** Permissive **CC BY 4.0** license allows public redistribution and streaming of surgical video clips on Hugging Face + GitHub Pages with attribution to NVIDIA / CMR Surgical.
* **Strict Data Split & Gate 2 Hygiene:**
  * Filter `cmr_surgical` recording UUIDs strictly to the **10% `val` hash split** (`md5(surgery_uuid) < 0.10` from `10_other_datasets.py`), ensuring even the distilled `chest` vision student never trained on any demo case.
  * Exclude `prostatectomy` so prostate surgery remains completely unseen for Gate 2 (`GraSP`) and because `liver` has not been trained on prostate-specific terminology.
* **Case Composition (5 Clinical Cases, ~75–90 Minutes Total):**
  * **3 Hysterectomy cases + 2 Inguinal Hernia cases**, each built by stitching **12–20 chronological 1-minute episodes** (`<surgery_uuid>_<start_frame>`) from a single `val` recording UUID into a web-optimized 480p H.264 `.mp4` (`-movflags +faststart`, 2 s GOP keyframes for instant scrubbing).
  * **Segment-Aware Boundary Metadata:** Whenever two stitched 60 s episodes have a gap in original `<start_frame>` recording time, `demo_manifest.json` increments `segment_id` so 9 s feature pooling and 5 s hit suppression never cross a video cut.

---

## 3. Phased Build Roadmap

### Phase 1: Model Export & Open-H Demo Builder (in `light-adapter-surgvideo-text`)
1. **`14_export_webapp.py`**
   * Exports `models/chest.onnx`, `models/adapter_vision.onnx`, `models/adapter_text.onnx`, and `models/medcpt.onnx` (with automated FP16 vs. INT8 precision check).
   * Exports lightweight app metadata JSONs (`meta/adapter_meta.json`, `meta/vocab.json`, `meta/starter_queries.json`, and `tests/parity_fixtures.json`).
   * Runs `onnx.checker` and ONNXRuntime numerical agreement assertions (`cosine ≥ 0.999` on vision/adapter, `≥ 0.990` on text).
2. **`15_build_openh_demo.py`**
   * Reads `episodes.jsonl` for `hysterectomy` and `inguinal_hernia`, filters to `val`-split `surgery` UUIDs, selects 3 hysterectomy + 2 hernia recordings with rich multi-episode coverage, downloads & stitches each into `demo/cases/<case_id>.mp4`, generates `demo/cases/<case_id>_sprites.webp` (`160×90` grid), computes 1 fps `chest` + `liver` pooled vectors (`demo/demo_features.bin`), and writes `meta/demo_manifest.json`.
   * Prints a pre-publish quality table showing top hits across 20 clinical queries.
3. **Upload Binary Bundle to Hugging Face Dataset Repo**
   * Upload `models/` and `demo/` to `huggingface.co/datasets/<hf-username>/surgical-video-search-assets` under `v1/` via `huggingface_hub` (`HfApi().upload_folder(...)`).

### Phase 2: Static Web App & Pre-Indexed Demo UI (in `surgical-video-search`)
1. **Project Scaffold & GitHub Pages Workflow:**
   * Vite + TypeScript setup (`package.json`, `tsconfig.json`, `vite.config.ts`), vendored/bundled `onnxruntime-web` (WebGPU + WASM SIMD) and `mediabunny`, strict CSP header, and `.github/workflows/deploy-pages.yml`.
2. **Core Math & Search Engine (`src/core/`):**
   * `tokenizer.ts` (WordPiece using `vocab.json`), `resize.ts` (ported from `web_test/resize.js`), `pooling.ts` (segment-aware 9 s window pooling), `search.ts` (`0.7` multi-wording weighting, 3-seed ensemble dot product, calibrated per-seed `sigmoid(logit)` probability, 5 s `mergedHits` NMS), and `queryEncoder.ts` (instant `starter_queries.json` lookup + lazy-loaded `medcpt.onnx` + `adapter_text.onnx`).
3. **Clinical Search & Video Highlighting UI (`src/ui/`):**
   * **Sidebar:** Open-H Demo Cases (with procedure badges & duration) + *"My Local Videos (On-Device)"* section, plus *"Search All Cases"* vs. *"Current Case"* toggle.
   * **Search Bar & Starter Chips:** Categorized clinical query chips (*Actions*, *Anatomy*, *Instruments*) + free-text input supporting `;` synonyms.
   * **Video Player + Similarity Heatmap Scrub Bar:** HTML5 `<video>` player with an interactive `<canvas>` timeline heatmap plotting calibrated match probability (`0–100%`) across the surgery duration, click-to-seek markers, and cut-boundary ticks.
   * **Ranked Highlight Cards & Clip Timestamp Export:** 3-thumbnail moment strip (`-2 s, 0 s, +2 s`), case title, timestamp, calibrated match badge, keyboard navigation (`J`/`K` or `[`/`]`), and **CSV / JSON export** of matched moments.

### Phase 3: WebGPU On-Device Local Video Indexing (in `surgical-video-search`)
1. **Web Worker Indexer (`src/worker/indexer.worker.ts`):**
   * Hardware WebGPU `shader-f16` capability check + startup `sin(i / 50)` deterministic self-test (`cosine > 0.999`).
   * Streaming `BATCH = 8` decode → black-frame filter → `resizeBicubic` → `chest.onnx` WebGPU inference → `160×90` WebP thumbnail capture, with live FPS/ETA progress bar and cancellation.
2. **Persistent Local Storage (`src/storage/libraryStore.ts`):**
   * Stores `1536-d` FP16 features, timestamps, and strip thumbnails in OPFS / IndexedDB keyed by `(file.name, file.size, file.lastModified, chestModelHash)`.
   * Restores indexed local libraries across browser refreshes; runs 9 s pooling + `adapter_vision.onnx` projection on load (`< 25 ms/hr`), and re-links local `.mp4` playback via File System Access handle or `<input type="file">`.

### Phase 4: Fallbacks, Caching & Licensing Polish
1. **Service Worker / Cache API Model Persistence:** Cache fetched Hugging Face `.onnx` models and `demo_features.bin` locally so subsequent visits load instantaneously and work offline.
2. **Graceful Non-WebGPU Fallback:** Keep the Open-H Demo 100% usable on every device (mobile Safari, Firefox, older laptops) via precomputed starter vectors + WASM SIMD text encoding, while showing a clear desktop Chrome/Edge/Safari 18+ requirement badge on the local WebGPU indexing modal.
3. **Attribution & Research Notice:** Footer crediting Open-H-Embodiment (`NVIDIA / CMR Surgical, CC BY 4.0`), verifiable *"0 bytes of local video uploaded"* indicator, and non-commercial academic research disclaimer for the model weights.

---

## 4. Verification & Testing Plan

| Layer | Test Suite | What Is Verified | Pass Criterion |
|---|---|---|---|
| **Python Export** | `pytest tests/test_export_webapp.py` (in `light-adapter-surgvideo-text`) | PyTorch vs. ONNXRuntime outputs for `chest.onnx`, `adapter_vision.onnx`, `adapter_text.onnx`, `medcpt.onnx`, and binary offsets of `demo_features.bin`. | `cosine ≥ 0.999` (vision/adapter), `cosine ≥ 0.990` (text), valid JSON/binary schemas. |
| **TS Math & Tokenizer Parity** | `vitest run` (`tests/parity.test.ts` in `surgical-video-search`) | `tokenizer.ts` vs. Python `AutoTokenizer` across 500+ surgical phrases (including `parity_fixtures.json`); `resize.ts` vs. Pillow bicubic; `isBlackFrame`; `poolOverTime(9s)` with missing frames & segment cuts; `wordingWeights(0.7)`; `mergedHits(5s)` & calibrated `sigmoid`. | **100% exact** token IDs, `uint8` resized pixels, and top-10 `mergedHits` row indices; float diff `< 1e-5`. |
| **Demo Search & Heatmap E2E** | `playwright test` (`tests/demo.spec.ts`) | Cold load downloads `0 MB` of `.onnx`; starter query returns hits in `< 50 ms`; custom free-text query loads `medcpt.onnx` and updates timeline heatmap; clicking hit seeks `<video>` to `t - 2 s`; CSV/JSON export downloads valid file. | All assertions pass in headless/headed Chromium + simulated non-WebGPU context. |
| **WebGPU Local Indexing Parity** | `playwright test` (`tests/local-index.spec.ts`) | Index a 2-minute real surgical `.mp4` via `indexer.worker.ts` on WebGPU and compare indexed vectors & top-10 search hits against Python `6_search_app.py`. | `sin(i / 50)` self-test `> 0.999`; per-second video feature cosine `≥ 0.995`; `≥ 9/10` top-10 hit overlap across 10 queries. |
| **Zero-Upload Privacy Audit** | `playwright test` (`tests/privacy.spec.ts`) | Monitor all requests via `page.on("request")` and run local `.mp4` indexing + 5 free-text searches with `context.setOffline(true)` (after asset cache warm-up). | **0 outbound requests** during local indexing/search; 0 bytes of video/thumbnails/filenames ever transmitted. |
| **Memory & Long-Video Stress** | Manual + Playwright heap check | Index a `≥ 60 min` (`> 1.5 GB`) 1080p `.mp4` and an HEVC `.mov` file; reload browser tab to verify OPFS/IndexedDB persistence. | Peak JS heap `< 250 MB` throughout indexing; persisted index reloads in `< 200 ms`. |
