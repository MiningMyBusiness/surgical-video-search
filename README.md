# Surgical Video Search

A 100% static, client-side web application for natural language search over surgical video libraries.

- **Instant Pre-Indexed Clinical Demo:** Search across 5 Open-H-Embodiment (`cmr_surgical`, CC BY 4.0) robotic hysterectomy and inguinal hernia cases in `< 50 ms` on page load with `0 MB` of vision ONNX downloads.
- **On-Device Free-Text Search (+ Optional ZDR Synonym Expansion):** Lazily runs `MedCPT` + 6-seed `liver+image-linear-decay` text adapter in-browser via ONNX Runtime WASM SIMD (works even on browsers without WebGPU), supporting `;`-separated weighted multi-phrasing (`0.7` primary weight). Optionally expands plain-English queries via a Cloudflare Worker proxy (`Together AI` Zero Data Retention) and logs anonymous text/score telemetry to D1, with one-click **Strict Local-Only** opt-out in *Privacy & AI Settings*.
- **Private On-Device Local Video Indexing:** Drop any local `.mp4` / `.mov` / `.webm` surgical video to index it at 1 fps inside a streaming WebGPU (`shader-f16`) Web Worker (`BATCH = 8`, black-frame filter, Pillow-exact fixed-point bicubic resize) with **0 bytes of video, frames, thumbnails, or local filenames ever uploaded**. Raw `1536-d` FP16 features (~11 MB/hr) and chunked sprite sheets can optionally persist in IndexedDB.
- **Interactive Calibrated Timeline Heatmap, Surgical Phases & Moment Strips:** Visualizes calibrated 6-seed sigmoid match confidence across the surgery alongside opt-in CPU WASM procedure & surgical phase recognition, episode cut markers, hover sprite previews, 3-frame (`-2s, 0s, +2s`) highlight strips, keyboard shortcuts (`/` search, `J`/`K` or `[`/`]` next/prev hit, `Space` play/pause), and CSV/JSON export.

## Environment Configuration

| Environment | File | `VITE_ASSET_BASE_URL` | `VITE_API_BASE_URL` |
|---|---|---|---|
| Local Development | `.env.development` | `/media` (reads from `public/media/` symlink) | *(empty — strict local-only during dev/E2E; override in `.env.development.local`)* |
| GitHub Pages Production | `.env.production` | `https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2` | Deployed Cloudflare Worker URL (optional) |

## Development & Testing

```bash
# Install dependencies
npm install

# Start local dev server (uses public/media symlink)
npm run dev

# Run TypeScript check and Vitest Python-parity test suite
npm run typecheck
npm test

# Build production static bundle for GitHub Pages (base: /surgical-video-search/)
npm run build

# Run Playwright E2E suite (demo, privacy/offline, WebGPU local indexing)
npm run test:e2e
```

## Deployment (GitHub Pages + Hugging Face)

GitHub Actions (`.github/workflows/deploy-pages.yml`) automatically tests, builds with `.env.production`, and deploys `dist/` to GitHub Pages on pushes to `main`. Large binary model weights (`models/*.onnx`) and demo media (`demo/*`) are fetched directly from the public Hugging Face Dataset repo with SHA-256 integrity verification, Cache API persistence, and strict CSP allowlisting (`https://huggingface.co`, `https://*.hf.co`, `https://*.huggingface.co`, plus the pinned Worker origin when configured).

## Attribution, License & Research Notice

- **License:** This project is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](LICENSE) — Copyright © 2026 SKA Labs / Kiran Bhattacharyya.
- **Demo Clips:** Sourced from [PhysicalAI-Robotics-Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment) (NVIDIA / CMR Surgical), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Research Notice:** This software is a research prototype and is not cleared for clinical diagnosis or patient care.
