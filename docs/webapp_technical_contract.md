# Surgical Video Search — Technical Contract & Handoff Specification

This specification is a self-contained technical reference for building the static frontend in `surgical-video-search`. Because `surgical-video-search` lives in its own repository, **every exact constant, tensor signature, tokenization quirk, mathematical formula, and binary/JSON file schema** from `light-adapter-surgvideo-text` is documented below so the frontend matches Python training and evaluation bit-for-bit.

---

## 1. Exact Preprocessing & Model Constants

### 1.1 Vision Preprocessing (`chest.onnx`)
* **Frame Sampling:** Integer seconds `t = 0, 1, 2, ..., floor(duration) - 1` (`1 fps`).
  * In WebCodecs (`mediabunny` `CanvasSink.canvasesAtTimestamps`), clamp `t` to `Math.max(t, trackFirstTimestamp)`.
  * In HTML5 `<video>` fallback, seek to `t + 0.001` seconds.
* **Black-Frame Removal (Out-of-Body Filter):**
  * Compute grayscale luminance per pixel before or after resize: `L = Math.round(0.299 * R + 0.587 * G + 0.114 * B)` (matching PIL `image.convert("L")` ITU-R 601-2 luma: `L = (R * 19595 + G * 38470 + B * 7471 + 32768) >> 16`).
  * **Drop the frame** if `max(L) <= 8` (`BLACK_MAX_PIXEL = 8`).
  * Dropped seconds are **not** stored in the feature array; surviving frames keep their true `timestamp_sec` so temporal pooling averages only valid visible frames within `±4 s`.
* **Resize (Whole Frame Squashed, No Center Crop):**
  * Resize full `width × height` RGBA image directly to `224 × 224` RGB (`uint8`) using **Pillow's 22-bit fixed-point bicubic kernel** (`resize.js` / `resize.ts`). **Never** use browser `ctx.drawImage(..., 224, 224)`, which shifts ConvNeXt features measurably.
* **Normalization (CHW `float32` Tensor `[B, 3, 224, 224]`):**
  * `MEAN = [0.485, 0.456, 0.406]`
  * `STD  = [0.229, 0.224, 0.225]`
  * For channel `c ∈ {0, 1, 2}` and pixel `i ∈ [0, 224*224)`:
    ```ts
    tensor[b * 150528 + c * 50176 + i] = (rgb[3 * i + c] / 255 - MEAN[c]) / STD[c];
    ```
* **GPU Self-Test Tensor (`check_image`):**
  * Deterministic input to verify WebGPU FP16 shader accuracy on startup:
    ```ts
    const check = Float32Array.from({ length: 3 * 224 * 224 }, (_, i) => Math.sin(i / 50));
    ```
  * Must achieve `cosine(chestSession.run(check), adapterMeta.chestCheckExpected) > 0.999`.

### 1.2 Text Tokenization (`ncbi/MedCPT-Query-Encoder`)

> [!WARNING]
> **Critical Vocabulary Quirk:** `ncbi/MedCPT-Query-Encoder` uses the **PubMedBERT** vocabulary (`30,522` tokens), **NOT** `bert-base-uncased`! Its special token IDs are:
> * `[PAD] = 0`
> * `[UNK] = 1`
> * `[CLS] = 2` *(NOT 101!)*
> * `[SEP] = 3` *(NOT 102!)*
> * `[MASK] = 4`
> Always look up `[PAD]`, `[UNK]`, `[CLS]`, and `[SEP]` dynamically from `vocab.json`!

Exact Hugging Face `BertTokenizer` rules to implement in `src/core/tokenizer.ts`:
1. **Clean text:** Remove control chars (`U+0000`, `U+FFFD`, category `Cc`/`Cf` except `\t`, `\n`, `\r`, which become spaces).
2. **Chinese/CJK char padding:** Insert spaces around CJK unified ideographs (`0x4E00..0x9FFF`, `0x3400..0x4DBF`, etc., matching `tokenize_chinese_chars: true`).
3. **Whitespace split + Lowercase + Strip Accents:**
   * `.toLowerCase()`
   * Unicode NFD normalization (`token.normalize("NFD")`) and strip all combining marks (`/\p{Mn}/gu`, Unicode category `Mn`).
4. **Punctuation split:** Split on any character that is ASCII punctuation (`! " # $ % & ' ( ) * + , - . / : ; < = > ? @ [ \ ] ^ _ ` { | } ~`) or Unicode general category `P*` (`/\p{P}/u`), keeping each punctuation character as its own token.
5. **Greedy Longest-Match WordPiece:**
   * For each basic token (if `length > 100`, emit `[UNK]`): greedily match longest prefix in `vocab` (prefixed with `"##"` after position `0`). If any sub-piece cannot match, the entire basic token becomes `[UNK]`.
6. **Sequence Framing & Truncation (`max_length = 128`):**
   * Truncate WordPiece IDs to at most `126` tokens (`128 - 2`).
   * Frame as `[CLS_ID, ...ids, SEP_ID]` (`length = L`, where `2 <= L <= 128`).
   * `attention_mask` is `[1, 1, ..., 1]` of length `L` (for single-query encoding `B = 1`, no right-padding needed; when batching multiple `;`-separated wordings, right-pad `input_ids` with `PAD_ID = 0` and `attention_mask` with `0` to the longest sequence in the batch).
   * Pass `BigInt64Array` (`int64` tensors `[B, L]`) to `onnxruntime-web`.

---

## 2. Exact Retrieval & Scoring Algorithms

### 2.1 Centered Temporal Feature Pooling (`pool_over_time`)
Matches `evaluation.pool_over_time(vision, frames, seconds=9)`:
* Runs **independently per `(video_id, segment_id)`** on raw `1536-d` `chest` features **before** `adapter_vision.onnx`.
* Given sorted integer timestamps `times[0..N-1]` (strictly increasing within a segment) and raw features `vision[0..N-1][1536]`:
  * `half = Math.floor(poolSeconds / 2)` (`4` when `poolSeconds = 9`).
  * For each frame `i`, average `vision[lo..hi-1]` (in `float64` or `float32` prefix sums) over all frames `j` in the same `(video_id, segment_id)` satisfying:
    `times[i] - half <= times[j] <= times[i] + half`
  * Note: both endpoints `times[i] - 4` and `times[i] + 4` are **inclusive** (`side="left"` for `times[i] - 4`, `side="right"` for `times[i] + 4`).

### 2.2 6-Seed Combined Adapter Projection & Calibrated Sigmoid Confidence
The combined `liver+image-linear-decay` adapter has `S = 6` models (`3` seeds of `liver` using 2-layer `ProjectionHead` + `3` seeds of `image-linear-decay` using bias-free 1-layer `LinearHead` on vision; `EMBED_DIM = 512` per seed; total concatenated dimension `3072`).
* **Vision Side (`adapter_vision.onnx`):**
  * Input: `pooled_features` (`float32 [N, 1536]`).
  * Inside the ONNX graph, for each seed `s ∈ {0..5}`:
    `v_s = L2Normalize(VisionHead_s((x - vision_mean_s) / vision_std_s))` (`[N, 512]`, unit L2 norm).
  * Output `vision_proj` (`float32 [N, 3072]`): `[v_0, ..., v_5]` concatenated along axis 1 (**not** pre-divided by 6, so each `512-d` slice remains unit-norm for per-seed logit calibration!).
* **Text Side (`adapter_text.onnx`):**
  * Input: `medcpt_cls` (`float32 [M, 768]`, raw `MedCPT` first-token output).
  * Inside the ONNX graph, for each seed `s ∈ {0..5}`:
    `t_s = L2Normalize(MLP_text_s((y - text_mean_s) / text_std_s))` (`[M, 512]`, unit L2 norm).
  * Output `text_proj` (`float32 [M, 3072]`): `[t_0, ..., t_5]` concatenated along axis 1.
* **Multi-Wording Query Weighting (`;` separator):**
  * Split query on `";"` and trim whitespace, keeping non-empty strings `w_0, ..., w_{M-1}`.
  * Weights `alpha`:
    * If `M === 1`: `[1.0]`
    * If `M > 1`: `[0.7, 0.3 / (M - 1), ..., 0.3 / (M - 1)]` (`SEARCH_WEIGHT = 0.7`).
  * Combined query vector `q` (`float32 [3072]`):
    `q[d] = sum_{m=0}^{M-1} alpha[m] * text_proj[m, d]`
    *(Note: just as in `6_search_app.py`, do NOT re-normalize `q` after weighted averaging—dot-product linearity matches weighted score averaging across wordings.)*
* **Frame Scoring & Calibrated Heatmap Probability:**
  * For frame `i` and seed `s ∈ {0..5}` (slice `[512*s .. 512*(s+1)]`):
    * `cos_s = dot(vision_proj[i, 512*s : 512*(s+1)], q[512*s : 512*(s+1)])`
    * `logit_s = cos_s * Math.exp(log_temp[s]) + bias[s]`
    * `prob_s = 1 / (1 + Math.exp(-logit_s))`
  * **Ranking score:** `score[i] = (sum_{s=0}^5 cos_s) / 6` (identical ranking to `6_search_app.py`).
  * **Calibrated timeline heatmap confidence:** `confidence[i] = (sum_{s=0}^5 prob_s) / 6 ∈ [0, 1]`.

### 2.3 Non-Maximum Suppression / Hit Merging (`merged_hits`)
Matches `evaluation.merged_hits(order, videos, times, k)` (`HIT_WINDOW = 5` seconds):
1. Sort all searched frame indices `i` by descending `score[i]` (ties broken deterministically by index or seeded shuffle).
2. Iterate `i` in ranked order:
   * Accept `i` into `hits` if and only if for **every** previously accepted hit `h ∈ hits`:
     `video_id[i] !== video_id[h]` **OR** `segment_id[i] !== segment_id[h]` **OR** `Math.abs(times[i] - times[h]) > 5`
     *(Note strict `> 5`: frames at `|Δt| <= 5` seconds are merged into the higher-scoring hit!)*
   * Stop once `hits.length === topK`.
3. **Preview Strip Offsets (`STRIP = [-2, 0, +2]`):**
   * For each hit row `r`, find the closest available frame rows within the same `(video_id, segment_id)` to `[times[r] - 2, times[r], times[r] + 2]`, deduplicating indices while preserving order (matching `Search.around` in `6_search_app.py`).

---

## 3. Exported Asset File Schemas

### 3.1 Directory Layout Produced by `light-adapter-surgvideo-text`
```text
webapp_export/
├── app_meta/                       # Commit directly to surgical-video-search/src/data/ or public/meta/ (<2 MB)
│   ├── adapter_meta.json
│   ├── vocab.json
│   ├── starter_queries.json
│   └── demo_manifest.json
├── remote_assets/                  # Upload to Hugging Face Dataset Repo under v1/ (and symlink to public/media/ locally)
│   ├── models/
│   │   ├── chest.onnx
│   │   ├── adapter_vision.onnx
│   │   ├── adapter_text.onnx
│   │   └── medcpt.onnx
│   └── demo/
│       ├── demo_features.bin       # Pre-projected 3-seed FP16 vision_proj [N_total, 1536] (~2.8 MB/1000 frames)
│       └── cases/
│           ├── hyst_01.mp4
│           ├── hyst_01_sprites.webp
│           └── ...
└── test_fixtures/                  # Copy to surgical-video-search/tests/fixtures/
    ├── parity_fixtures.json
    └── sample_clip.mp4             # Short 30–60 s Open-H val clip for Playwright WebGPU E2E parity test
```

### 3.2 JSON & Binary Contracts

#### `adapter_meta.json`
```json
{
  "version": "v1-chest-liver+image-linear-decay",
  "imageSize": 224,
  "imagenetMean": [0.485, 0.456, 0.406],
  "imagenetStd": [0.229, 0.224, 0.225],
  "blackMaxPixel": 8,
  "visionDim": 1536,
  "textDim": 768,
  "embedDimPerSeed": 512,
  "numSeeds": 6,
  "poolSeconds": 9,
  "hitWindowSeconds": 5,
  "searchWeight": 0.7,
  "maxTextTokens": 128,
  "seeds": [
    { "seed": 0, "logTemp": 3.0475, "bias": -9.5125 },
    { "seed": 1, "logTemp": 3.0412, "bias": -9.5180 },
    { "seed": 2, "logTemp": 3.0475, "bias": -9.5125 }
  ],
  "models": {
    "chest": { "path": "models/chest.onnx", "bytes": 57123456, "sha256": "..." },
    "adapterVision": { "path": "models/adapter_vision.onnx", "bytes": 6312345, "sha256": "..." },
    "adapterText": { "path": "models/adapter_text.onnx", "bytes": 3987654, "sha256": "..." },
    "medcpt": { "path": "models/medcpt.onnx", "bytes": 112345678, "precision": "int8", "sha256": "..." }
  },
  "chestCheckExpected": [0.12345, -0.04567, "... (1536 floats)"]
}
```

#### `demo_manifest.json` & `demo_features.bin`
* `demo_features.bin`: Raw little-endian IEEE 754 `float16` (`Uint16Array` decoded to `Float32Array` in JS) of shape `[totalFrames, 1536]` containing the **already 9s-pooled & `adapter_vision`-projected** `[v_0, v_1, v_2]` vectors for all demo cases concatenated in `cases` order.
  * Why store pre-projected `vision_proj` for the demo? So **Demo Mode needs `0 MB` of vision/adapter ONNX downloads** and starts searching in `< 50 ms` on page load!
* `demo_manifest.json`:
```json
{
  "attribution": "Surgical video clips from PhysicalAI-Robotics-Open-H-Embodiment (NVIDIA / CMR Surgical), licensed under CC BY 4.0.",
  "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
  "featuresPath": "demo/demo_features.bin",
  "featuresBytes": 14745600,
  "totalFrames": 4800,
  "dim": 1536,
  "dtype": "float16",
  "cases": [
    {
      "id": "hyst_01",
      "title": "Robotic Hysterectomy — Case 1",
      "procedure": "hysterectomy",
      "sourceRecordingId": "uuid-from-openh-val-split",
      "videoPath": "demo/cases/hyst_01.mp4",
      "durationSec": 960,
      "sprite": {
        "path": "demo/cases/hyst_01_sprites.webp",
        "tileWidth": 160,
        "tileHeight": 90,
        "columns": 20
      },
      "featureRowOffset": 0,
      "frameCount": 942,
      "timestampsSec": [0, 1, 2, "... (length 942, playback seconds in stitched MP4)"],
      "segmentIds": [0, 0, 0, "... (length 942, increments at non-contiguous episode boundaries)"]
    }
  ]
}
```
*(In `sprite`, frame index `k` within a case `0 <= k < frameCount` sits at `col = k % columns`, `row = Math.floor(k / columns)`, rendered via CSS `background-position` or `<canvas>` crop with zero extra HTTP requests!)*

#### `starter_queries.json`
```json
{
  "queries": [
    {
      "text": "suturing the vaginal cuff",
      "category": "Actions",
      "procedures": ["hysterectomy"],
      "vector": [0.0312, -0.0184, "... (1536 floats = [t_0, t_1, t_2])"]
    }
  ]
}
```
