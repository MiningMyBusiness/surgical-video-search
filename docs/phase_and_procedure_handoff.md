# Procedure Type Detection & Surgical Phase Recognition — Web App Integration Handoff (`v2`)

This document is the integration brief for adding **opt-in Procedure Type Detection and Surgical Phase Recognition** to `/Volumes/2tb-stinky-v2/projects/surgical-video-search`.

All 7 ONNX models (`procedure_cls.onnx` + 6 modular `phase_<proc>.onnx` models) have been trained on frozen `chest` (`ConvNeXt-Tiny`, `1536-d`) embeddings, verified in Node.js `onnxruntime-web` WASM (`worst max_prob_diff = 0.000211 < 0.001` across `T = 1, 10, 120, 1200`), and uploaded additively to Hugging Face under **`kdb6df/surgical-video-search-assets/v2/models/`** (zero breaking changes to existing search).

---

## 1. Files to Copy Into `surgical-video-search`

Copy these two files from `light-adapter-surgvideo-text/data/webapp_export/` into `surgical-video-search`:

| Source (`light-adapter-surgvideo-text`) | Destination (`surgical-video-search`) | Size | Purpose |
| :--- | :--- | ---: | :--- |
| `data/webapp_export/app_meta/phase_meta.json` | `public/meta/phase_meta.json` *(alongside `adapter_meta.json` / `demo_manifest.json`)* | `37 KB` | 6 supported procedures, phase names & hex colors, OOD threshold, ONNX URLs & SHA-256 hashes, optional Soft-Viterbi matrices, and precomputed Open-H demo timelines |
| `data/webapp_export/test_fixtures/phase_parity_fixtures.json` | `tests/fixtures/phase_parity_fixtures.json` *(alongside `parity_fixtures.json`)* | `3.2 MB` | Exact reference vectors for 3 s binning, `procedure_cls.onnx`, all 6 `phase_<proc>.onnx` models, hysteresis filtering, and Soft-Viterbi decoding |

### Remote Models on Hugging Face (`v2/models/`)
Already hosted under `${VITE_ASSET_BASE_URL}/models/` (`https://huggingface.co/datasets/kdb6df/surgical-video-search-assets/resolve/main/v2/models/`):

| File | Size (FP16) | 1-hr WASM Latency | When to Download |
| :--- | ---: | ---: | :--- |
| `models/procedure_cls.onnx` | `2.73 MB` | `~149 ms` | Lazy-load once when user enables **"Detect Procedure & Phases"** on an uploaded video |
| `models/phase_cholecystectomy.onnx` | `3.95 MB` | `~179 ms` | Lazy-load **only** when detected/selected procedure is `cholecystectomy` |
| `models/phase_hysterectomy.onnx` | `3.95 MB` | `~136 ms` | Lazy-load **only** when detected/selected procedure is `hysterectomy` |
| `models/phase_gastric_bypass.onnx` | `3.96 MB` | `~110 ms` | Lazy-load **only** when detected/selected procedure is `gastric_bypass` |
| `models/phase_lung_resection.onnx` | `3.95 MB` | `~110 ms` | Lazy-load **only** when detected/selected procedure is `lung_resection` |
| `models/phase_liver_resection.onnx` | `3.95 MB` | `~108 ms` | Lazy-load **only** when detected/selected procedure is `liver_resection` |
| `models/phase_prostatectomy.onnx` | `3.95 MB` | `~103 ms` | Lazy-load **only** when detected/selected procedure is `prostatectomy` |

> [!TIP]
> Run all 7 phase/procedure models on the **WASM CPU** execution provider (`executionProviders: ['wasm']`), NOT WebGPU. Each model is `< 4 MB` and finishes a full 1-hour surgery in `100–180 ms` on single-threaded WASM with zero GPU shader compilation overhead.

---

## 2. Important Indexing Pipeline Change for User Uploads

Both `procedure_cls.onnx` and `phase_<proc>.onnx` take **raw `1536-d` `chest.onnx` embeddings binned onto a 3-second grid** (`features_3s: float32[T, 1536]`), **NOT** the `3072-d` `adapter_vision.onnx` search embeddings.

* **During video indexing** (when `chest.onnx` already computes `1536-d` vectors at 1 fps before passing them to `adapter_vision.onnx`):
  * Bin those raw `1536-d` `chest` features directly into **3-second segments** (`BIN_SEC = 3`, splitting whenever `segmentId` changes or timestamp gap `> 12 s`, averaging frames inside each 3 s bin, and linearly interpolating interior empty bins `<= 9 s`) and persist the compact FP16 binned `chest_3s` array in IndexedDB/OPFS alongside the search index (`~3.7 MB` FP16 per 1-hour surgery!).
  * That way, if the user enables *"Detect Procedure & Phases"* **after** indexing a video, zero re-extraction of `chest.onnx` is required—detection finishes in `< 300 ms`.
* **For the 5 Open-H Demo Cases (`hyst_01..03`, `hernia_01..02`):**
  * `phase_meta.json` already ships `demoCases[caseId]` with precomputed procedure detection and dense 12-minute phase chapters (`chaptersDefault` and `chaptersCompleteSurgery`).
  * `hyst_01..03` render Hysterectomy phase timelines **instantly with zero model downloads** (`99.1%–99.9%` confidence); `hernia_01..02` cleanly display `"Procedure not recognized — Keyword search active"` (`0.0%–0.2%`).

---

## 3. Exact Inference & Post-Processing Specification

### 3.1 Canonical 3-Second Segment Binning (Match `phase_parity_fixtures.json → binningCase`)
Given sorted non-black 1 fps frames `(features [N, 1536], timestampsSec [N], segmentIds [N])`:
1. Split into contiguous segments whenever `segmentIds[i] !== segmentIds[i - 1]` **or** `timestampsSec[i] - timestampsSec[i - 1] > 12.0`.
2. Within each segment starting at `t0 = timestampsSec[0]`:
   * Assign frame `i` to bin `k = Math.floor((timestampsSec[i] - t0) / 3 + 1e-9)`.
   * Total bins `T = k_last + 1`; bin timestamps `timestampsSec[k] = t0 + k * 3`.
   * Average raw `1536-d` features of all frames falling in bin `k` (`validMask[k] = true`).
   * For any interior empty bin `k` (`validMask[k] === false`) with valid neighbors `lo < k < hi`, linearly interpolate: `alpha = (k - lo) / (hi - lo); feat[k] = (1 - alpha) * feat[lo] + alpha * feat[hi]`.

### 3.2 Procedure Type Detection (`procedure_cls.onnx`)
* Concatenate all **valid** (`validMask === true`) 3 s bins across the video's segments → `Float32Array[T_valid * 1536]`, shape `[T_valid, 1536]`.
* Run `procedure_cls.onnx` with input `features_3s`:
  * Outputs: `probs: float32[7]`, `logits: float32[7]`, `attn_weights: float32[T_valid]`.
  * Indices `0..5` match `phase_meta.procedures[0..5].key`; index `6` is `"other"`.
* **OOD Decision Rule (calibrated on multi-scale `val`):**
  * `maxSupProb = Math.max(...probs.slice(0, 6))`, `topSupIdx = argmax(probs.slice(0, 6))`.
  * If `argmax(probs) === 6` **OR** `maxSupProb < phase_meta.procedureClassifier.oodThreshold` (`0.952589`), classify as **`"other"` (unsupported procedure)** — do **not** run phase recognition automatically (user can still manually pick a procedure from the override dropdown).
  * Otherwise, detected procedure is `procedures[topSupIdx]` with confidence `maxSupProb`.

### 3.3 Modular Phase Recognition (`phase_<key>.onnx`)
* Run `phase_<key>.onnx` **independently per contiguous 3 s segment** (`features_3s: float32[T_seg, 1536]`) → `phase_probs: float32[T_seg, C_p]` (never run temporal convolutions across a `> 12 s` segment cut).
* **Default Post-Processing (Partial-Clip-Safe Hysteresis, `minSegmentBins = 3` = `9 s`):**
  1. Start from `preds[t] = argmax(phase_probs[t])` and run-length encode contiguous runs `(label, start, end)`.
  2. While `runs.length > 1` and any run has `end - start < 3`: pick the shortest run (tie-break by earliest index), compute the mean probability of its left neighbor's label and right neighbor's label over `[start, end)`, relabel `[start, end)` to the higher-probability neighbor, and re-merge adjacent identical runs.
  3. Convert final runs into chapters `{ phaseId, phaseKey, phaseLabel, color, startSec: timestampsSec[s], endSec: timestampsSec[e - 1] + 3, confidence: mean(probs[s:e, phaseId]) }`.
* **Optional *"Complete Surgery Mode"* Toggle (Soft-Viterbi, off by default):**
  * Uses `procedure.viterbi` (`weight: 0.5`, `logTrans`, `logStart`, `logEnd`) directly in TypeScript (log-domain Viterbi DP over `Math.log(Math.max(prob, 1e-7))`).
  * Recommended (`viterbiRecommended: true`) for ordered surgeries (`cholecystectomy`, `hysterectomy`, `gastric_bypass`, `liver_resection`) when the user indicates a full start-to-finish recording (e.g., suggest when duration `> 20 min`). Keep **off by default** so partial clips are never distorted.

---

## 4. Suggested UX Integration (Opt-In, Zero Default Overhead)

1. **Opt-In Control:** Keyword search remains primary. Add a compact toggle/button in the video header (e.g., **"Detect Procedure & Phases"**) that stays off until clicked (or auto-renders precomputed timelines on the 3 Open-H hysterectomy demo cases with a subtle badge).
2. **Procedure Badge & Override Dropdown:**
   * Supported: `Hysterectomy (99%)` + dropdown to switch to any of the 6 procedures or `Off (Search Only)`.
   * Unsupported/OOD: `Procedure not recognized — Keyword search active` (with dropdown still available if the clinician wants to force a procedure).
3. **Color-Coded Phase Chapter Bar + Search Filter:**
   * Render a thin color-coded phase bar directly above the existing similarity heatmap scrub bar, using the hex colors in `phase_meta.json` (hover tooltip showing phase label, time range, and confidence; click seeks to chapter start).
   * Add optional clickable phase filter chips to restrict search results to a selected surgical phase, and include detected phase intervals in the CSV/JSON export.
4. **Vitest Parity Tests:**
   * Add a Vitest suite asserting `binningCase`, `procedureCases`, and `phaseCases` (`shortClip` ONNX inference + `postProcessing120` hysteresis & Viterbi outputs) against `tests/fixtures/phase_parity_fixtures.json` with `< 1e-3` max probability tolerance.
