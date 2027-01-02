import {
  cleanupLegacyAssetCaches,
  clearAssetCache,
  fetchCachedBinary,
  listCachedAssets,
  resolveAssetUrl,
  resolveMetaUrl,
} from "../core/assets.ts";
import {
  COMMON_PROCEDURES,
  estimateIndexingTime,
  formatEstimateRange,
  formatHumanDuration,
  matchStarterProcedureKey,
  probeVideoDuration,
} from "../core/benchmark.ts";
import {
  buildHitsCsv,
  buildHitsJson,
  formatTimestamp,
  slugifyFilename,
  triggerFileDownload,
} from "../core/export.ts";
import { decodeFloat16Bytes } from "../core/float16.ts";
import { checkWebGpuCapability, type GpuCapability } from "../core/ortLoader.ts";
import { PhaseInferenceEngine } from "../core/phaseEngine.ts";
import {
  findChapterAtTimestamp,
  hydrateChapterColors,
} from "../core/phaseMath.ts";
import type {
  CasePhaseState,
  PhaseChapter,
  PhaseMeta,
  ProcedurePhaseMeta,
} from "../core/phaseTypes.ts";
import {
  isRemoteApiConfigured,
  loadPrivacySettings,
  savePrivacySettings,
  type PrivacySettings,
} from "../core/privacySettings.ts";
import { LocalOnnxQueryEncoder } from "../core/queryEncoder.ts";
import {
  ExpandingQueryEncoder,
  sendClipFeedback,
  sendSearchTelemetry,
} from "../core/remoteApi.ts";
import {
  computePhaseFilteredHits,
  searchVideoCases,
} from "../core/searchEngine.ts";
import type {
  AdapterMeta,
  DemoManifest,
  IndexingProgress,
  QueryEncoder,
  SearchHit,
  SearchResult,
  StarterQueriesFile,
  StarterQuery,
  VideoCase,
} from "../core/types.ts";
import {
  clearAllLocalVideos,
  deleteLocalVideo,
  getLocalVideoById,
  listLocalVideoIds,
  makeFileFingerprint,
  updateLocalVideoProcedure,
} from "../storage/libraryStore.ts";
import {
  hydrateStoredLocalVideo,
  LocalVideoIndexer,
} from "../worker/indexerController.ts";
import { TimelineHeatmap } from "./heatmap.ts";
import { applySpriteStyle } from "./sprite.ts";

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatProcedureLabel(proc: string): string {
  if (proc === "hysterectomy") return "Hysterectomy";
  if (proc === "inguinal_hernia") return "Inguinal Hernia";
  if (proc === "local_video") return "Local Video";
  return proc.includes("_") ? proc.replace(/_/g, " ") : proc;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1e6) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1e9) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${(bytes / 1e9).toFixed(2)} GB`;
}

export class SurgicalSearchApp {
  private readonly root: HTMLElement;

  private meta: AdapterMeta | null = null;
  private manifest: DemoManifest | null = null;
  private phaseMeta: PhaseMeta | null = null;
  private phaseEngine = new PhaseInferenceEngine();
  private phaseStates = new Map<string, CasePhaseState>();
  private starterQueries: StarterQuery[] = [];
  private queryEncoder: QueryEncoder | null = null;
  private gpuCap: GpuCapability = { supported: false, shaderF16: false, gpuName: null };

  private demoCases: VideoCase[] = [];
  private localCases: VideoCase[] = [];
  private localFileHandles = new Map<string, FileSystemFileHandleLike>();
  private phaseDetectSeq = new Map<string, number>();
  private activeCaseId: string | null = null;
  private searchScope: "all" | "current" = "all";
  private activeCategory = "All";

  private currentResult: SearchResult | null = null;
  private displayedHits: SearchHit[] = [];
  private activeHitIdx = -1;
  private isSearching = false;
  private searchAbortController: AbortController | null = null;
  private pendingSearch: {
    rawQuery: string;
    options?: { skipLlmExpansion?: boolean };
  } | null = null;
  private activeIndexer: LocalVideoIndexer | null = null;
  private batchCancelled = false;
  private pendingRelinkCaseId: string | null = null;
  private privacySettings: PrivacySettings = loadPrivacySettings();
  private clipVotes = new Map<string, 1 | -1>();
  private stagedVideos: Array<{
    id: string;
    file: File;
    fileHandle?: FileSystemFileHandleLike;
    durationSec: number | null;
    procedure: string;
  }> = [];

  // DOM references
  private videoEl!: HTMLVideoElement;
  private heatmap!: TimelineHeatmap;
  private searchInput!: HTMLInputElement;
  private searchBtn!: HTMLButtonElement;
  private clearBtn!: HTMLButtonElement;
  private searchStatusBar!: HTMLElement;
  private searchStatusText!: HTMLElement;
  private searchProgressFill!: HTMLElement;
  private privacyDisclosureBarEl!: HTMLElement;
  private expansionRowEl!: HTMLElement;
  private starterTabsEl!: HTMLElement;
  private chipListEl!: HTMLElement;
  private demoCaseListEl!: HTMLElement;
  private localCaseListEl!: HTMLElement;
  private playerTitleEl!: HTMLElement;
  private playerMetaEl!: HTMLElement;
  private chapterPillsEl!: HTMLElement;
  private relinkOverlayEl!: HTMLElement;
  private phasePanelEl!: HTMLElement;
  private heatmapAxisEl!: HTMLElement;
  private resultsHeaderTitleEl!: HTMLElement;
  private resultsMetaEl!: HTMLElement;
  private resultsListEl!: HTMLElement;
  private exportCsvBtn!: HTMLButtonElement;
  private exportJsonBtn!: HTMLButtonElement;
  private prevHitBtn!: HTMLButtonElement;
  private nextHitBtn!: HTMLButtonElement;
  private gpuPillEl!: HTMLElement;
  private sidebarGpuNoticeEl!: HTMLElement;
  private sidebarBatchBarEl!: HTMLElement;
  private sidebarBatchTextEl!: HTMLElement;
  private sidebarBatchFillEl!: HTMLElement;
  private clearSavedVideosBtn!: HTMLButtonElement;
  private footerAttributionEl!: HTMLElement;

  // Indexing modal refs
  private indexModalEl!: HTMLElement;
  private indexDropzoneEl!: HTMLElement;
  private indexFileInputEl!: HTMLInputElement;
  private relinkFileInputEl!: HTMLInputElement;
  private indexPersistCheckboxEl!: HTMLInputElement;
  private indexGpuBannerEl!: HTMLElement;
  private indexStagedWrapEl!: HTMLElement;
  private indexStagedListEl!: HTMLElement;
  private indexStagedSummaryEl!: HTMLElement;
  private indexStartBtnEl!: HTMLButtonElement;
  private indexProgressWrapEl!: HTMLElement;
  private indexOverallWrapEl!: HTMLElement;
  private indexOverallTextEl!: HTMLElement;
  private indexOverallFillEl!: HTMLElement;
  private indexQueueListEl!: HTMLElement;
  private indexStageTextEl!: HTMLElement;
  private indexProgressFillEl!: HTMLElement;
  private indexStatFpsEl!: HTMLElement;
  private indexStatFramesEl!: HTMLElement;
  private indexStatEtaEl!: HTMLElement;
  private indexCancelBtn!: HTMLButtonElement;
  private indexPickBtn!: HTMLButtonElement;

  // Cache & privacy modal refs
  private cacheModalEl!: HTMLElement;
  private cacheListEl!: HTMLElement;
  private cacheSummaryEl!: HTMLElement;
  private privacyModalEl!: HTMLElement;
  private toggleLlmEl!: HTMLInputElement;
  private toggleTelemetryEl!: HTMLInputElement;
  private privacyApiNoticeEl!: HTMLElement;
  private contactModalEl!: HTMLElement;
  private copyEmailBtnEl!: HTMLButtonElement;

  constructor(root: HTMLElement) {
    this.root = root;
  }

  async init(): Promise<void> {
    this.renderShell();
    this.bindEvents();
    void cleanupLegacyAssetCaches();

    // Check WebGPU capability in parallel with loading lightweight app metadata
    const [gpuCap, meta, manifest, starters, phaseMeta] = await Promise.all([
      checkWebGpuCapability(),
      this.fetchJson<AdapterMeta>(resolveMetaUrl("adapter_meta.json")),
      this.fetchJson<DemoManifest>(resolveMetaUrl("demo_manifest.json")),
      this.fetchJson<StarterQueriesFile>(resolveMetaUrl("starter_queries.json")),
      this.fetchJson<PhaseMeta>(resolveMetaUrl("phase_meta.json")).catch(() => null),
    ]);

    this.gpuCap = gpuCap;
    this.meta = meta;
    this.manifest = manifest;
    this.phaseMeta = phaseMeta;
    this.starterQueries = starters.queries;

    if (phaseMeta) {
      this.initDemoPhaseStates(phaseMeta);
    }

    this.updateGpuStatusUI();
    this.updateFooterAttribution();
    this.updatePrivacyDisclosureUI();

    const starterKeySet = new Set(
      this.starterQueries.map((q) => q.text.trim().replace(/\s+/g, " ").toLowerCase()),
    );
    const localEncoder = new LocalOnnxQueryEncoder(
      meta,
      this.starterQueries,
      () => this.fetchJson<Record<string, number>>(resolveMetaUrl("vocab.json")),
    );
    this.queryEncoder = new ExpandingQueryEncoder(
      localEncoder,
      () => this.privacySettings,
      (raw) => starterKeySet.has(raw.trim().replace(/\s+/g, " ").toLowerCase()),
    );

    // Load pre-projected demo features (~21.8 MB FP16, cached in Cache API -> 0 MB ONNX needed!)
    this.setSearchStatus("Loading pre-indexed Open-H clinical demo library...", 0.15);
    const featBytes = await fetchCachedBinary(
      manifest.featuresPath,
      manifest.featuresBytes,
      (p) => {
        if (!p.fromCache) {
          this.setSearchStatus(
            `Loading demo embeddings (${formatBytes(p.loadedBytes)} / ${formatBytes(p.totalBytes)})...`,
            p.progress,
          );
        }
      },
      undefined,
      manifest.featuresSha256,
    );
    const allDemoFeatures = decodeFloat16Bytes(featBytes);
    this.demoCases = this.buildDemoCases(manifest, allDemoFeatures);

    this.clearSearchStatus();

    // Select first demo case immediately and render procedure-prioritized starter chips
    if (this.demoCases.length > 0) {
      this.selectCase(this.demoCases[0].id, false);
    }
    this.renderStarterChips();
    this.renderSidebarCases();

    // Restore any locally indexed videos persisted in IndexedDB (non-blocking)
    void this.restorePersistedLocalVideos();

    // Expose lightweight debug hook for Playwright parity verification
    (window as unknown as Record<string, unknown>).__SURG_SEARCH_APP__ = {
      getState: () => ({
        demoCaseCount: this.demoCases.length,
        localCaseCount: this.localCases.length,
        activeCaseId: this.activeCaseId,
        lastResult: this.currentResult
          ? {
              query: this.currentResult.query,
              encoderSource: this.currentResult.encoderSource,
              encodeMs: this.currentResult.encodeMs,
              searchMs: this.currentResult.searchMs,
              hits: this.currentResult.hits,
            }
          : null,
        gpuCap: this.gpuCap,
      }),
    };
  }

  private async fetchJson<T>(url: string): Promise<T> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
    }
    return (await res.json()) as T;
  }

  private buildDemoCases(
    manifest: DemoManifest,
    allFeatures: Float32Array,
  ): VideoCase[] {
    const dim = manifest.dim;
    return manifest.cases.map((c) => {
      const start = c.featureRowOffset * dim;
      const end = (c.featureRowOffset + c.frameCount) * dim;
      const rows =
        c.sprite.rows ?? Math.max(1, Math.ceil(c.frameCount / c.sprite.columns));
      return {
        id: c.id,
        source: "demo",
        title: c.title,
        procedure: c.procedure,
        durationSec: c.durationSec,
        videoUrl: resolveAssetUrl(c.videoPath),
        chapterStartsSec: c.chapterStartsSec ?? [],
        frameCount: c.frameCount,
        timestampsSec: Int32Array.from(c.timestampsSec),
        segmentIds: Int32Array.from(c.segmentIds),
        visionProj: allFeatures.subarray(start, end),
        demoSprite: {
          url: resolveAssetUrl(c.sprite.path),
          tileWidth: c.sprite.tileWidth,
          tileHeight: c.sprite.tileHeight,
          columns: c.sprite.columns,
          rows,
        },
      };
    });
  }

  private async restorePersistedLocalVideos(): Promise<void> {
    if (!this.meta) return;
    try {
      const ids = await listLocalVideoIds();
      if (ids.length === 0) return;

      const hydratedCases: VideoCase[] = [];
      for (const id of ids) {
        const rec = await getLocalVideoById(id);
        if (!rec) continue;
        if (rec.fileHandle) {
          this.localFileHandles.set(rec.id, rec.fileHandle);
        }
        let videoUrl: string | null = null;
        if (rec.fileHandle) {
          try {
            const perm = await rec.fileHandle.queryPermission?.({ mode: "read" });
            if (perm === "granted") {
              const file = await rec.fileHandle.getFile();
              videoUrl = URL.createObjectURL(file);
            }
          } catch {
            // Handle needs fresh user gesture to relink
          }
        }
        const hydrated = await hydrateStoredLocalVideo(rec, this.meta, videoUrl);
        hydratedCases.push(hydrated);
      }
      hydratedCases.sort(
        (a, b) => (b.localMeta?.createdAt ?? 0) - (a.localMeta?.createdAt ?? 0),
      );
      for (const hydrated of hydratedCases) {
        if (!this.localCases.some((c) => c.id === hydrated.id)) {
          this.localCases.push(hydrated);
        }
      }
      this.renderSidebarCases();
    } catch {
      // IndexedDB disabled/unavailable — keep demo mode working cleanly
    }
  }

  private allCases(): VideoCase[] {
    return [...this.localCases, ...this.demoCases];
  }

  private getCaseById(id: string | null): VideoCase | null {
    if (!id) return null;
    return this.allCases().find((c) => c.id === id) ?? null;
  }

  private renderShell(): void {
    this.root.innerHTML = `
      <div class="app-shell">
        <header class="topbar">
          <div class="brand">
            <div class="brand-mark" aria-hidden="true">
              <svg width="26" height="14" viewBox="0 0 52 16" fill="none">
                <path d="M0 8 H12 L16 2 L20 13 L24 6 L27 8 H52" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
            </div>
            <div>
              <div class="brand-title-row">
                <h1 class="brand-title">Surgical Video Search</h1>
                <button type="button" class="brand-byline-btn" id="brand-contact-btn" title="About SKA Labs & Contact">by SKA Labs</button>
              </div>
              <p class="brand-privacy-line" data-testid="privacy-lead">
                <span class="dot"></span> No video data leaves your computer — all video decoding &amp; AI computation run locally on your machine.
              </p>
            </div>
          </div>
          <div class="topbar-meta">
            <span class="pill" id="gpu-pill" data-testid="gpu-pill">Checking WebGPU...</span>
            <button type="button" class="btn btn-ghost btn-sm" id="open-privacy-btn" data-testid="open-privacy-btn">Privacy &amp; AI</button>
            <button type="button" class="btn btn-ghost btn-sm" id="open-cache-btn">Cached Models</button>
            <button type="button" class="btn btn-ghost btn-sm" id="open-contact-btn" data-testid="open-contact-btn">Contact</button>
            <button type="button" class="btn btn-primary btn-sm" id="open-index-btn" data-testid="open-index-btn">+ Index Local Videos</button>
          </div>
        </header>

        <div class="workspace">
          <aside class="sidebar">
            <div class="sidebar-section">
              <div class="section-header">
                <h2 class="section-label">Search Scope</h2>
              </div>
              <div class="scope-toggle" role="group" aria-label="Search scope">
                <button type="button" class="scope-btn active" id="scope-all-btn" data-scope="all">All Cases</button>
                <button type="button" class="scope-btn" id="scope-current-btn" data-scope="current">Current Case</button>
              </div>
            </div>

            <div class="sidebar-section">
              <div class="section-header">
                <h2 class="section-label">Open-H Clinical Demo</h2>
              </div>
              <div class="case-list" id="demo-case-list" data-testid="demo-case-list"></div>
            </div>

            <div class="sidebar-section">
              <div class="section-header">
                <h2 class="section-label">My Local Videos (On-Device)</h2>
                <button type="button" class="btn btn-ghost btn-sm hidden" id="clear-saved-videos-btn" data-testid="clear-saved-videos-btn" title="Remove all saved local video indexes from this browser">Clear Saved</button>
              </div>
              <div id="sidebar-gpu-notice"></div>
              <div class="sidebar-batch-bar hidden" id="sidebar-batch-bar" role="button" tabindex="0" title="Click to view indexing progress">
                <div class="sidebar-batch-top">
                  <span id="sidebar-batch-text">Indexing...</span>
                </div>
                <div class="progress-track" style="height: 6px;">
                  <div class="progress-fill" id="sidebar-batch-fill" style="width: 0%;"></div>
                </div>
              </div>
              <div class="case-list" id="local-case-list" data-testid="local-case-list"></div>
            </div>
          </aside>

          <main class="main-content">
            <section class="search-panel">
              <form class="search-form" id="search-form">
                <div class="search-input-wrap">
                  <input
                    type="text"
                    id="search-input"
                    data-testid="search-input"
                    class="search-input"
                    placeholder="Describe an action, anatomy, or instrument — do not enter patient names or PHI (use ; for synonyms)"
                    autocomplete="off"
                    spellcheck="false"
                  />
                  <span class="kbd-hint">/</span>
                </div>
                <button type="submit" class="btn btn-primary" id="search-btn" data-testid="search-btn">Search</button>
                <button type="button" class="btn btn-ghost" id="clear-btn">Clear</button>
              </form>

              <div class="search-status-bar hidden" id="search-status-bar" data-testid="search-status-bar">
                <span id="search-status-text"></span>
                <div class="progress-track" style="max-width: 220px;">
                  <div class="progress-fill" id="search-progress-fill" style="width: 0%;"></div>
                </div>
              </div>

              <div class="expansion-row hidden" id="expansion-row" data-testid="expansion-row"></div>

              <div class="privacy-disclosure-bar" id="privacy-disclosure-bar" data-testid="privacy-disclosure-bar"></div>

              <div class="starter-row">
                <div class="starter-tabs" id="starter-tabs"></div>
                <div class="chip-list" id="chip-list" data-testid="starter-chips"></div>
              </div>
            </section>

            <section class="stage-grid">
              <div class="player-card">
                <div class="card-header">
                  <div>
                    <h2 class="card-title" id="player-title">Loading clinical case...</h2>
                    <div class="card-subtitle" id="player-meta"></div>
                  </div>
                </div>

                <div class="video-stage">
                  <video
                    id="video-player"
                    data-testid="video-player"
                    controls
                    playsinline
                    preload="metadata"
                    crossorigin="anonymous"
                  ></video>
                  <div class="video-relink-overlay hidden" id="relink-overlay">
                    <div style="font-weight: 700; font-size: 14px;">Local video file needs relinking for playback</div>
                    <div style="color: var(--text-secondary); font-size: 12.5px; max-width: 360px;">
                      Your indexed search embeddings and thumbnails are restored from browser storage. Select the original video file to resume playback (nothing is uploaded).
                    </div>
                    <button type="button" class="btn btn-primary" id="overlay-relink-btn">Relink Video File</button>
                  </div>
                </div>

                <div class="video-controls-bar">
                  <div class="chapter-pills" id="chapter-pills"></div>
                  <div class="nav-hits-group">
                    <button type="button" class="btn btn-ghost btn-sm" id="skip-back-btn" title="Back 5 seconds">-5s</button>
                    <button type="button" class="btn btn-ghost btn-sm" id="skip-fwd-btn" title="Forward 5 seconds">+5s</button>
                    <select id="playback-rate-select" class="rate-select" aria-label="Playback speed" title="Playback speed">
                      <option value="0.5">0.5×</option>
                      <option value="1" selected>1×</option>
                      <option value="1.5">1.5×</option>
                      <option value="2">2×</option>
                    </select>
                    <button type="button" class="btn btn-ghost btn-sm" id="prev-hit-btn" title="Previous hit (K or [)" disabled>← Prev Hit</button>
                    <button type="button" class="btn btn-ghost btn-sm" id="next-hit-btn" title="Next hit (J or ])" disabled>Next Hit →</button>
                  </div>
                </div>

                <div class="phase-panel" id="phase-panel" data-testid="phase-panel"></div>

                <div class="heatmap-section">
                  <div class="heatmap-header">
                    <span><strong>Calibrated Match Confidence</strong> (click or drag to seek · dashed ticks = episode cuts)</span>
                    <div class="heatmap-legend">
                      <span>0%</span>
                      <span class="legend-bar"></span>
                      <span>100%</span>
                    </div>
                  </div>
                  <div class="heatmap-wrap" id="heatmap-wrap" data-testid="heatmap-wrap">
                    <canvas class="heatmap-canvas" id="heatmap-canvas"></canvas>
                    <div class="heatmap-tooltip hidden" id="heatmap-tooltip">
                      <div class="tooltip-thumb"></div>
                      <div class="tooltip-meta">
                        <span class="tooltip-time">00:00</span>
                        <span class="tooltip-conf"></span>
                      </div>
                    </div>
                  </div>
                  <div class="heatmap-axis" id="heatmap-axis"></div>
                </div>
              </div>

              <div class="results-card">
                <div class="card-header">
                  <div>
                    <h2 class="card-title" id="results-header-title">Ranked Moments</h2>
                    <div class="card-subtitle" id="results-meta" data-testid="results-meta">Select a starter query or enter text above</div>
                  </div>
                  <div class="results-actions">
                    <button type="button" class="btn btn-ghost btn-sm" id="export-csv-btn" data-testid="export-csv-btn" disabled>CSV</button>
                    <button type="button" class="btn btn-ghost btn-sm" id="export-json-btn" data-testid="export-json-btn" disabled>JSON</button>
                  </div>
                </div>
                <div class="results-caveat" data-testid="results-caveat">
                  Surfaces the <strong>top 15</strong> matching clips. Accuracy depends on how well the model knows the surgical concept you asked for — see
                  <a href="https://github.com/MiningMyBusiness/light-adapter-surgvideo-text" target="_blank" rel="noopener noreferrer">model details &amp; training scope</a>.
                </div>
                <div class="results-list" id="results-list" data-testid="results-list">
                  <div class="results-empty">
                    Click any clinical starter chip above for instant (&lt;50 ms) search across 5 Open-H surgical cases, or type any free-text surgical query.
                  </div>
                </div>
              </div>
            </section>
          </main>
        </div>

        <footer class="footer">
          <div class="footer-left">
            <div>
              Built by <a href="https://www.ska-labs.com" target="_blank" rel="noopener noreferrer"><strong>SKA Labs</strong></a> &amp; <strong>Kiran Bhattacharyya, PhD</strong> ·
              <button type="button" class="link-btn" id="footer-contact-btn">Contact (kiran.bhattacharyya@ska-labs.com)</button>
            </div>
            <div id="footer-attribution"></div>
          </div>
          <div class="footer-right">
            Research prototype — not cleared for clinical diagnosis or patient care. Model weights for non-commercial academic research.
          </div>
        </footer>
      </div>

      <!-- Hidden file inputs -->
      <input type="file" id="index-file-input" data-testid="index-file-input" accept="video/*,.mp4,.mov,.mkv,.webm" multiple hidden />
      <input type="file" id="relink-file-input" accept="video/*,.mp4,.mov,.mkv,.webm" hidden />

      <!-- Local Video Indexing Modal -->
      <div class="modal-backdrop hidden" id="index-modal" data-testid="index-modal" role="dialog" aria-modal="true" aria-labelledby="index-modal-title">
        <div class="modal-dialog">
          <div class="modal-header">
            <h2 id="index-modal-title">Index Local Surgical Videos (On-Device WebGPU)</h2>
            <button type="button" class="btn btn-ghost btn-sm" id="close-index-modal-btn">Close</button>
          </div>
          <div class="modal-body">
            <div class="pill pill-privacy" style="align-self: flex-start;">
              <span class="dot"></span> Privacy Guaranteed: 0 bytes of your video ever leave this computer
            </div>

            <div id="index-gpu-banner"></div>

            <label class="persist-optin" for="index-persist-checkbox">
              <input type="checkbox" id="index-persist-checkbox" data-testid="index-persist-checkbox" />
              <span>
                <strong>Save indexes on this computer for future visits</strong>
                <span class="persist-optin-sub">
                  Off by default (session-only in RAM — cleared when you close this tab, safer on shared computers). Turn on to store compact ~11 MB/hr FP16 embeddings &amp; thumbnails in this browser so you won't need to re-index next visit.
                </span>
              </span>
            </label>

            <div class="dropzone" id="index-dropzone">
              <div style="font-weight: 600; font-size: 14px;">Drop one or multiple .mp4, .mov, or .webm surgical recordings</div>
              <div style="color: var(--text-muted); font-size: 12px;">
                Samples 1 frame/sec · Auto-filters out-of-body black frames · Processes your queue locally on WebGPU
              </div>
              <button type="button" class="btn btn-primary" id="index-pick-btn">Choose Video Files</button>
            </div>

            <datalist id="procedure-datalist">
              ${COMMON_PROCEDURES.map((p) => `<option value="${escapeHtml(p)}"></option>`).join("")}
            </datalist>

            <div class="staged-wrap hidden" id="index-staged-wrap" data-testid="index-staged-wrap">
              <div class="staged-header">
                <span class="section-label">Ready to Index (Optional Procedure Label)</span>
                <button type="button" class="link-btn" id="index-clear-staged-btn">Clear list</button>
              </div>
              <div class="staged-list" id="index-staged-list" data-testid="index-staged-list"></div>
              <div class="staged-footer">
                <span class="staged-summary" id="index-staged-summary" data-testid="index-staged-summary"></span>
                <button type="button" class="btn btn-primary" id="index-start-btn" data-testid="start-indexing-btn">Start Indexing</button>
              </div>
            </div>

            <div id="index-progress-wrap" style="display: none; flex-direction: column; gap: 10px;">
              <div id="index-overall-wrap" style="display: flex; flex-direction: column; gap: 6px;">
                <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                  <span id="index-overall-text" data-testid="index-overall-text" style="font-size: 12.5px; font-weight: 700; color: var(--accent);">Indexing 1 of 1 videos</span>
                  <button type="button" class="btn btn-danger btn-sm" id="index-cancel-btn">Cancel</button>
                </div>
                <div class="progress-track" style="height: 8px;">
                  <div class="progress-fill" id="index-overall-fill" style="width: 0%;"></div>
                </div>
              </div>

              <div style="display: flex; flex-direction: column; gap: 5px;">
                <span id="index-stage-text" data-testid="index-stage-text" style="font-size: 12px; color: var(--text-secondary);">Preparing...</span>
                <div class="progress-track" style="height: 6px;">
                  <div class="progress-fill" id="index-progress-fill" style="width: 0%;"></div>
                </div>
              </div>

              <div class="telemetry-grid">
                <div class="telemetry-stat">
                  <div class="telemetry-label">Speed</div>
                  <div class="telemetry-val" id="index-stat-fps">—</div>
                </div>
                <div class="telemetry-stat">
                  <div class="telemetry-label">Valid / Black</div>
                  <div class="telemetry-val" id="index-stat-frames">—</div>
                </div>
                <div class="telemetry-stat">
                  <div class="telemetry-label">Est. Remaining</div>
                  <div class="telemetry-val" id="index-stat-eta">—</div>
                </div>
              </div>

              <div class="queue-list" id="index-queue-list" data-testid="index-queue-list"></div>
            </div>
          </div>
        </div>
      </div>

      <!-- Cache Inspector Modal -->
      <div class="modal-backdrop hidden" id="cache-modal" role="dialog" aria-modal="true" aria-labelledby="cache-modal-title">
        <div class="modal-dialog">
          <div class="modal-header">
            <h2 id="cache-modal-title">Browser Model & Feature Cache</h2>
            <button type="button" class="btn btn-ghost btn-sm" id="close-cache-modal-btn">Close</button>
          </div>
          <div class="modal-body">
            <div style="font-size: 12.5px; color: var(--text-secondary);">
              Downloaded ONNX weights and demo embeddings are stored in your browser's Cache API so future visits load instantaneously and work offline.
            </div>
            <div id="cache-summary" style="font-size: 12.5px; font-weight: 600;"></div>
            <div class="cache-list" id="cache-list"></div>
            <div style="display: flex; justify-content: flex-end; gap: 8px;">
              <button type="button" class="btn btn-danger btn-sm" id="clear-cache-btn">Clear Cached Assets</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Privacy & AI Search Settings Modal -->
      <div class="modal-backdrop hidden" id="privacy-modal" data-testid="privacy-modal" role="dialog" aria-modal="true" aria-labelledby="privacy-modal-title">
        <div class="modal-dialog">
          <div class="modal-header">
            <h2 id="privacy-modal-title">Privacy &amp; AI Search Settings</h2>
            <button type="button" class="btn btn-ghost btn-sm" id="close-privacy-modal-btn">Close</button>
          </div>
          <div class="modal-body">
            <div class="pill pill-privacy" style="align-self: flex-start;">
              <span class="dot"></span> Always On: Video files, frames &amp; thumbnails never leave your computer
            </div>

            <div id="privacy-api-notice"></div>

            <label class="persist-optin" for="toggle-llm-expansion">
              <input type="checkbox" id="toggle-llm-expansion" data-testid="toggle-llm-expansion" />
              <span>
                <strong>AI Query Expansion (Together AI · Zero Data Retention)</strong>
                <span class="persist-optin-sub">
                  Sends only your typed search text (never video) to Llama-3.3-70B on a Zero Data Retention account to generate 2–4 surgical synonyms (weighted 30% alongside 70% on your exact query).
                </span>
              </span>
            </label>

            <label class="persist-optin" for="toggle-telemetry">
              <input type="checkbox" id="toggle-telemetry" data-testid="toggle-telemetry" />
              <span>
                <strong>Anonymous Search &amp; Clip Feedback Telemetry</strong>
                <span class="persist-optin-sub">
                  Logs only your search text, clip match scores, and optional thumbs-up/down ratings (never video, thumbnails, IP addresses, or local filenames) so we can see which queries work well or poorly.
                </span>
              </span>
            </label>

            <div class="notice-box" style="color: var(--text-muted);">
              Please do not enter patient names, MRNs, or other PHI into the search box. Turning both options off puts the app into <strong>strict local-only mode</strong> (zero outbound query requests).
            </div>

            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;">
              <button type="button" class="btn btn-ghost btn-sm" id="opt-out-all-btn" data-testid="opt-out-all-btn">Opt Out of Both (Strict Local-Only)</button>
              <button type="button" class="btn btn-primary btn-sm" id="save-privacy-done-btn">Done</button>
            </div>
          </div>
        </div>
      </div>

      <!-- About & Contact Modal (SKA Labs) -->
      <div class="modal-backdrop hidden" id="contact-modal" data-testid="contact-modal" role="dialog" aria-modal="true" aria-labelledby="contact-modal-title">
        <div class="modal-dialog">
          <div class="modal-header">
            <h2 id="contact-modal-title">About &amp; Contact — SKA Labs</h2>
            <button type="button" class="btn btn-ghost btn-sm" id="close-contact-modal-btn">Close</button>
          </div>
          <div class="modal-body">
            <div class="contact-brand-hero">
              <svg class="contact-signal-mark" width="52" height="16" viewBox="0 0 52 16" fill="none" aria-hidden="true">
                <path d="M0 8 H12 L16 2 L20 13 L24 6 L27 8 H52" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
              <div style="font-size: 16px; font-weight: 600; color: var(--fg-on-ink);">SKA Labs</div>
              <div style="font-size: 12.5px; color: var(--text-secondary);">
                Created by <strong style="color: var(--text-primary);">Kiran Bhattacharyya, PhD</strong> at <a href="https://www.ska-labs.com" target="_blank" rel="noopener noreferrer">www.ska-labs.com</a>.
              </div>
            </div>

            <div style="font-size: 13px; color: var(--text-secondary); line-height: 1.55;">
              Questions, clinical collaborations, feedback on search accuracy, or interest in adapting surgical video search for your procedures or datasets? Reach out directly:
            </div>

            <div class="contact-email-box">
              <div>
                <div class="telemetry-label">Direct Contact</div>
                <div class="contact-email-addr">kiran.bhattacharyya@ska-labs.com</div>
              </div>
              <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                <button type="button" class="btn btn-ghost btn-sm" id="copy-email-btn">Copy Email</button>
                <a class="btn btn-primary btn-sm" href="mailto:kiran.bhattacharyya@ska-labs.com?subject=Surgical%20Video%20Search%20Inquiry">Email Kiran</a>
              </div>
            </div>

            <div class="contact-links-row">
              <a href="https://www.ska-labs.com" target="_blank" rel="noopener noreferrer">SKA Labs Website →</a>
              <a href="https://github.com/MiningMyBusiness/light-adapter-surgvideo-text" target="_blank" rel="noopener noreferrer">Model Repository →</a>
            </div>
          </div>
        </div>
      </div>
    `;

    this.videoEl = this.root.querySelector<HTMLVideoElement>("#video-player")!;
    this.searchInput = this.root.querySelector<HTMLInputElement>("#search-input")!;
    this.searchBtn = this.root.querySelector<HTMLButtonElement>("#search-btn")!;
    this.clearBtn = this.root.querySelector<HTMLButtonElement>("#clear-btn")!;
    this.searchStatusBar = this.root.querySelector<HTMLElement>("#search-status-bar")!;
    this.searchStatusText = this.root.querySelector<HTMLElement>("#search-status-text")!;
    this.searchProgressFill = this.root.querySelector<HTMLElement>("#search-progress-fill")!;
    this.privacyDisclosureBarEl = this.root.querySelector<HTMLElement>("#privacy-disclosure-bar")!;
    this.expansionRowEl = this.root.querySelector<HTMLElement>("#expansion-row")!;
    this.starterTabsEl = this.root.querySelector<HTMLElement>("#starter-tabs")!;
    this.chipListEl = this.root.querySelector<HTMLElement>("#chip-list")!;
    this.demoCaseListEl = this.root.querySelector<HTMLElement>("#demo-case-list")!;
    this.localCaseListEl = this.root.querySelector<HTMLElement>("#local-case-list")!;
    this.playerTitleEl = this.root.querySelector<HTMLElement>("#player-title")!;
    this.playerMetaEl = this.root.querySelector<HTMLElement>("#player-meta")!;
    this.chapterPillsEl = this.root.querySelector<HTMLElement>("#chapter-pills")!;
    this.relinkOverlayEl = this.root.querySelector<HTMLElement>("#relink-overlay")!;
    this.phasePanelEl = this.root.querySelector<HTMLElement>("#phase-panel")!;
    this.heatmapAxisEl = this.root.querySelector<HTMLElement>("#heatmap-axis")!;
    this.resultsHeaderTitleEl = this.root.querySelector<HTMLElement>("#results-header-title")!;
    this.resultsMetaEl = this.root.querySelector<HTMLElement>("#results-meta")!;
    this.resultsListEl = this.root.querySelector<HTMLElement>("#results-list")!;
    this.exportCsvBtn = this.root.querySelector<HTMLButtonElement>("#export-csv-btn")!;
    this.exportJsonBtn = this.root.querySelector<HTMLButtonElement>("#export-json-btn")!;
    this.prevHitBtn = this.root.querySelector<HTMLButtonElement>("#prev-hit-btn")!;
    this.nextHitBtn = this.root.querySelector<HTMLButtonElement>("#next-hit-btn")!;
    this.gpuPillEl = this.root.querySelector<HTMLElement>("#gpu-pill")!;
    this.sidebarGpuNoticeEl = this.root.querySelector<HTMLElement>("#sidebar-gpu-notice")!;
    this.sidebarBatchBarEl = this.root.querySelector<HTMLElement>("#sidebar-batch-bar")!;
    this.sidebarBatchTextEl = this.root.querySelector<HTMLElement>("#sidebar-batch-text")!;
    this.sidebarBatchFillEl = this.root.querySelector<HTMLElement>("#sidebar-batch-fill")!;
    this.clearSavedVideosBtn = this.root.querySelector<HTMLButtonElement>("#clear-saved-videos-btn")!;
    this.footerAttributionEl = this.root.querySelector<HTMLElement>("#footer-attribution")!;

    this.indexModalEl = this.root.querySelector<HTMLElement>("#index-modal")!;
    this.indexDropzoneEl = this.root.querySelector<HTMLElement>("#index-dropzone")!;
    this.indexFileInputEl = this.root.querySelector<HTMLInputElement>("#index-file-input")!;
    this.relinkFileInputEl = this.root.querySelector<HTMLInputElement>("#relink-file-input")!;
    this.indexPersistCheckboxEl = this.root.querySelector<HTMLInputElement>("#index-persist-checkbox")!;
    this.indexGpuBannerEl = this.root.querySelector<HTMLElement>("#index-gpu-banner")!;
    this.indexStagedWrapEl = this.root.querySelector<HTMLElement>("#index-staged-wrap")!;
    this.indexStagedListEl = this.root.querySelector<HTMLElement>("#index-staged-list")!;
    this.indexStagedSummaryEl = this.root.querySelector<HTMLElement>("#index-staged-summary")!;
    this.indexStartBtnEl = this.root.querySelector<HTMLButtonElement>("#index-start-btn")!;
    this.indexProgressWrapEl = this.root.querySelector<HTMLElement>("#index-progress-wrap")!;
    this.indexOverallWrapEl = this.root.querySelector<HTMLElement>("#index-overall-wrap")!;
    this.indexOverallTextEl = this.root.querySelector<HTMLElement>("#index-overall-text")!;
    this.indexOverallFillEl = this.root.querySelector<HTMLElement>("#index-overall-fill")!;
    this.indexQueueListEl = this.root.querySelector<HTMLElement>("#index-queue-list")!;
    this.indexStageTextEl = this.root.querySelector<HTMLElement>("#index-stage-text")!;
    this.indexProgressFillEl = this.root.querySelector<HTMLElement>("#index-progress-fill")!;
    this.indexStatFpsEl = this.root.querySelector<HTMLElement>("#index-stat-fps")!;
    this.indexStatFramesEl = this.root.querySelector<HTMLElement>("#index-stat-frames")!;
    this.indexStatEtaEl = this.root.querySelector<HTMLElement>("#index-stat-eta")!;
    this.indexCancelBtn = this.root.querySelector<HTMLButtonElement>("#index-cancel-btn")!;
    this.indexPickBtn = this.root.querySelector<HTMLButtonElement>("#index-pick-btn")!;

    this.cacheModalEl = this.root.querySelector<HTMLElement>("#cache-modal")!;
    this.cacheListEl = this.root.querySelector<HTMLElement>("#cache-list")!;
    this.cacheSummaryEl = this.root.querySelector<HTMLElement>("#cache-summary")!;
    this.privacyModalEl = this.root.querySelector<HTMLElement>("#privacy-modal")!;
    this.toggleLlmEl = this.root.querySelector<HTMLInputElement>("#toggle-llm-expansion")!;
    this.toggleTelemetryEl = this.root.querySelector<HTMLInputElement>("#toggle-telemetry")!;
    this.privacyApiNoticeEl = this.root.querySelector<HTMLElement>("#privacy-api-notice")!;
    this.contactModalEl = this.root.querySelector<HTMLElement>("#contact-modal")!;
    this.copyEmailBtnEl = this.root.querySelector<HTMLButtonElement>("#copy-email-btn")!;

    this.heatmap = new TimelineHeatmap(
      this.root.querySelector<HTMLElement>("#heatmap-wrap")!,
      this.root.querySelector<HTMLCanvasElement>("#heatmap-canvas")!,
      this.root.querySelector<HTMLElement>("#heatmap-tooltip")!,
      (sec) => this.seekVideo(sec, false),
    );
  }

  private bindEvents(): void {
    // Search form
    this.root.querySelector("#search-form")!.addEventListener("submit", (e) => {
      e.preventDefault();
      void this.executeSearch(this.searchInput.value);
    });

    this.clearBtn.addEventListener("click", () => {
      this.pendingSearch = null;
      this.searchAbortController?.abort();
      this.searchInput.value = "";
      this.currentResult = null;
      this.displayedHits = [];
      this.activeHitIdx = -1;
      this.renderExpansionPills();
      this.renderStarterChips();
      this.renderResults();
      this.syncHeatmap();
    });

    // Scope toggle
    const scopeBtns = this.root.querySelectorAll<HTMLButtonElement>(".scope-btn");
    scopeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.scope as "all" | "current";
        if (next === this.searchScope) return;
        this.searchScope = next;
        scopeBtns.forEach((b) => b.classList.toggle("active", b === btn));
        if (this.currentResult) {
          void this.executeSearch(this.currentResult.query);
        }
      });
    });

    // Video playhead sync
    this.videoEl.addEventListener("timeupdate", () => {
      this.heatmap.setCurrentTime(this.videoEl.currentTime);
      this.updateActivePhaseReadout();
    });
    this.videoEl.addEventListener("seeked", () => {
      this.heatmap.setCurrentTime(this.videoEl.currentTime);
      this.updateActivePhaseReadout();
    });

    // Hit navigation & playback controls
    this.prevHitBtn.addEventListener("click", () => this.stepHit(-1));
    this.nextHitBtn.addEventListener("click", () => this.stepHit(1));
    this.root.querySelector("#skip-back-btn")!.addEventListener("click", () => {
      this.seekVideo((this.videoEl.currentTime || 0) - 5, !this.videoEl.paused);
    });
    this.root.querySelector("#skip-fwd-btn")!.addEventListener("click", () => {
      this.seekVideo((this.videoEl.currentTime || 0) + 5, !this.videoEl.paused);
    });
    this.root
      .querySelector<HTMLSelectElement>("#playback-rate-select")!
      .addEventListener("change", (e) => {
        const rate = Number((e.target as HTMLSelectElement).value) || 1;
        this.videoEl.playbackRate = rate;
      });
    this.clearSavedVideosBtn.addEventListener("click", () => {
      void this.clearAllSavedLocalCases();
    });

    // Exports
    this.exportCsvBtn.addEventListener("click", () => {
      if (!this.currentResult) return;
      const exportPayload: SearchResult = {
        ...this.currentResult,
        hits: this.displayedHits,
      };
      const csv = buildHitsCsv(exportPayload, this.getActivePhaseChaptersMap());
      const slug = slugifyFilename(this.currentResult.query);
      triggerFileDownload(csv, `surgical-hits-${slug}.csv`, "text/csv;charset=utf-8");
    });

    this.exportJsonBtn.addEventListener("click", () => {
      if (!this.currentResult) return;
      const exportPayload: SearchResult = {
        ...this.currentResult,
        hits: this.displayedHits,
      };
      const json = buildHitsJson(exportPayload, this.getActivePhaseChaptersMap());
      const slug = slugifyFilename(this.currentResult.query);
      triggerFileDownload(
        json,
        `surgical-hits-${slug}.json`,
        "application/json;charset=utf-8",
      );
    });

    // Keyboard shortcuts: / (focus search), J/] (next hit), K/[ (prev hit), Space (play/pause)
    window.addEventListener("keydown", (e) => {
      const target = e.target as HTMLElement | null;
      const isTyping =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable;

      if (e.key === "/" && !isTyping) {
        e.preventDefault();
        this.searchInput.focus();
        this.searchInput.select();
        return;
      }

      if (e.key === "Escape") {
        if (!this.indexModalEl.classList.contains("hidden") && !this.activeIndexer) {
          this.indexModalEl.classList.add("hidden");
        }
        if (!this.cacheModalEl.classList.contains("hidden")) {
          this.cacheModalEl.classList.add("hidden");
        }
        if (!this.privacyModalEl.classList.contains("hidden")) {
          this.privacyModalEl.classList.add("hidden");
        }
        if (!this.contactModalEl.classList.contains("hidden")) {
          this.contactModalEl.classList.add("hidden");
        }
        return;
      }

      if (isTyping) return;

      if (e.key === "j" || e.key === "J" || e.key === "]") {
        e.preventDefault();
        this.stepHit(1);
      } else if (e.key === "k" || e.key === "K" || e.key === "[") {
        e.preventDefault();
        this.stepHit(-1);
      } else if (e.key === " " && this.videoEl.src) {
        e.preventDefault();
        if (this.videoEl.paused) void this.videoEl.play();
        else this.videoEl.pause();
      }
    });

    // Local indexing modal controls
    this.root.querySelector("#open-index-btn")!.addEventListener("click", () => {
      this.indexModalEl.classList.remove("hidden");
    });
    this.sidebarBatchBarEl.addEventListener("click", () => {
      this.indexModalEl.classList.remove("hidden");
    });
    this.root.querySelector("#close-index-modal-btn")!.addEventListener("click", () => {
      // Closing hides the modal without killing an in-progress batch; use Cancel to abort.
      this.indexModalEl.classList.add("hidden");
    });

    this.indexPickBtn.addEventListener("click", () => {
      void this.promptPickLocalVideos();
    });

    this.indexFileInputEl.addEventListener("change", () => {
      const files = Array.from(this.indexFileInputEl.files ?? []);
      this.indexFileInputEl.value = "";
      if (files.length > 0) {
        void this.stageLocalVideos(files.map((file) => ({ file })));
      }
    });

    // Drag & drop onto modal dropzone
    this.indexDropzoneEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.indexDropzoneEl.classList.add("dragover");
    });
    this.indexDropzoneEl.addEventListener("dragleave", () => {
      this.indexDropzoneEl.classList.remove("dragover");
    });
    this.indexDropzoneEl.addEventListener("drop", (e) => {
      e.preventDefault();
      this.indexDropzoneEl.classList.remove("dragover");
      const files = Array.from(e.dataTransfer?.files ?? []);
      if (files.length > 0) {
        void this.stageLocalVideos(files.map((file) => ({ file })));
      }
    });

    this.root.querySelector("#index-clear-staged-btn")!.addEventListener("click", () => {
      this.stagedVideos = [];
      this.renderStagedVideos();
    });

    this.indexStartBtnEl.addEventListener("click", () => {
      if (this.stagedVideos.length === 0 || this.activeIndexer) return;
      const toRun = this.stagedVideos.map(({ file, fileHandle, procedure }) => ({
        file,
        fileHandle,
        procedure: procedure.trim() || undefined,
      }));
      this.stagedVideos = [];
      this.renderStagedVideos();
      void this.startBatchLocalIndexing(toRun);
    });

    this.indexCancelBtn.addEventListener("click", () => {
      this.batchCancelled = true;
      this.activeIndexer?.cancel();
    });

    // Relink local video
    this.root.querySelector("#overlay-relink-btn")!.addEventListener("click", () => {
      if (this.activeCaseId) {
        void this.triggerRelinkLocalVideo(this.activeCaseId);
      }
    });

    this.relinkFileInputEl.addEventListener("change", () => {
      const file = this.relinkFileInputEl.files?.[0];
      this.relinkFileInputEl.value = "";
      const targetId = this.pendingRelinkCaseId;
      this.pendingRelinkCaseId = null;
      if (file && targetId) {
        void this.attachRelinkedFile(targetId, file);
      }
    });

    // Cache modal
    this.root.querySelector("#open-cache-btn")!.addEventListener("click", () => {
      void this.openCacheModal();
    });
    this.root.querySelector("#close-cache-modal-btn")!.addEventListener("click", () => {
      this.cacheModalEl.classList.add("hidden");
    });
    this.root.querySelector("#clear-cache-btn")!.addEventListener("click", async () => {
      await clearAssetCache();
      await this.refreshCacheModal();
    });

    // Privacy & AI Settings modal
    this.root.querySelector("#open-privacy-btn")!.addEventListener("click", () => {
      this.openPrivacyModal();
    });
    this.root.querySelector("#close-privacy-modal-btn")!.addEventListener("click", () => {
      this.privacyModalEl.classList.add("hidden");
    });
    this.root.querySelector("#save-privacy-done-btn")!.addEventListener("click", () => {
      this.privacyModalEl.classList.add("hidden");
    });
    this.toggleLlmEl.addEventListener("change", () => {
      this.setPrivacySettings({
        ...this.privacySettings,
        llmExpansionEnabled: this.toggleLlmEl.checked,
      });
    });
    this.toggleTelemetryEl.addEventListener("change", () => {
      this.setPrivacySettings({
        ...this.privacySettings,
        telemetryEnabled: this.toggleTelemetryEl.checked,
      });
    });
    this.root.querySelector("#opt-out-all-btn")!.addEventListener("click", () => {
      this.setPrivacySettings({
        llmExpansionEnabled: false,
        telemetryEnabled: false,
      });
    });

    // Contact / About SKA Labs modal
    const openContact = () => {
      this.copyEmailBtnEl.textContent = "Copy Email";
      this.contactModalEl.classList.remove("hidden");
    };
    this.root.querySelector("#open-contact-btn")!.addEventListener("click", openContact);
    this.root.querySelector("#brand-contact-btn")!.addEventListener("click", openContact);
    this.root.querySelector("#footer-contact-btn")!.addEventListener("click", openContact);
    this.root.querySelector("#close-contact-modal-btn")!.addEventListener("click", () => {
      this.contactModalEl.classList.add("hidden");
    });
    this.contactModalEl.addEventListener("click", (e) => {
      if (e.target === this.contactModalEl) this.contactModalEl.classList.add("hidden");
    });
    this.copyEmailBtnEl.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText("kiran.bhattacharyya@ska-labs.com");
        this.copyEmailBtnEl.textContent = "Copied!";
      } catch {
        this.copyEmailBtnEl.textContent = "Select email to copy";
      }
    });
  }

  private updateGpuStatusUI(): void {
    if (this.gpuCap.supported && this.gpuCap.shaderF16) {
      this.gpuPillEl.className = "pill pill-gpu-ok";
      this.gpuPillEl.innerHTML = `<span class="dot"></span> WebGPU FP16 Ready`;
      this.gpuPillEl.title = this.gpuCap.gpuName ?? "WebGPU shader-f16 supported";
      this.sidebarGpuNoticeEl.innerHTML = "";
      const hourEst = estimateIndexingTime(3600, this.gpuCap);
      const speedText =
        hourEst.basis === "measured"
          ? `<strong>${escapeHtml(hourEst.tierLabel)}:</strong> ${formatEstimateRange(hourEst)} per 1 hr of video.`
          : `<strong>${escapeHtml(hourEst.tierLabel)}</strong> (<code>shader-f16</code>): est. <strong>${formatEstimateRange(hourEst)}</strong> per 1 hr of video (refines to your exact hardware speed once indexing starts).`;
      this.indexGpuBannerEl.innerHTML = `
        <div class="notice-box">
          ${speedText}
        </div>
      `;
      this.indexPickBtn.disabled = false;
    } else {
      this.gpuPillEl.className = "pill pill-gpu-warn";
      this.gpuPillEl.innerHTML = `<span class="dot"></span> Demo Mode (No WebGPU FP16)`;
      this.gpuPillEl.title = this.gpuCap.reason ?? "WebGPU unavailable";
      this.sidebarGpuNoticeEl.innerHTML = `
        <div class="notice-box warn">
          <strong>Demo search works here</strong> (starter cache + WASM text). Local video indexing requires desktop Chrome, Edge, or Safari 18+ with WebGPU <code>shader-f16</code>.
        </div>
      `;
      this.indexGpuBannerEl.innerHTML = `
        <div class="notice-box warn">
          <strong>Local WebGPU Indexing Unavailable:</strong> ${escapeHtml(
            this.gpuCap.reason ??
              "This browser lacks WebGPU shader-f16 support. Please use desktop Chrome, Edge, or Safari 18+ to index local recordings.",
          )}
        </div>
      `;
      this.indexPickBtn.disabled = true;
    }
  }

  private updateFooterAttribution(): void {
    if (!this.manifest) return;
    const dsLink = this.manifest.datasetUrl
      ? `<a href="${escapeHtml(this.manifest.datasetUrl)}" target="_blank" rel="noopener noreferrer">Open-H-Embodiment</a>`
      : "Open-H-Embodiment";
    const licLink = `<a href="${escapeHtml(this.manifest.licenseUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(this.manifest.license ?? "CC BY 4.0")}</a>`;
    const modelLink = `<a href="https://github.com/MiningMyBusiness/light-adapter-surgvideo-text" target="_blank" rel="noopener noreferrer">light-adapter-surgvideo-text</a>`;
    this.footerAttributionEl.innerHTML = `Demo clips from ${dsLink} (NVIDIA / CMR Surgical), licensed under ${licLink}. Model repo: ${modelLink}.`;
  }

  private renderSidebarCases(): void {
    const renderCaseButton = (c: VideoCase) => {
      const isActive = c.id === this.activeCaseId;
      const hitCount = this.currentResult
        ? this.currentResult.hits.filter((h) => h.caseId === c.id).length
        : 0;
      const hitPill =
        hitCount > 0
          ? `<span style="color: var(--accent); font-weight: 700;">${hitCount} hit${hitCount === 1 ? "" : "s"}</span>`
          : `<span>${c.frameCount} f</span>`;

      const el = document.createElement("div");
      el.className = `case-item${isActive ? " active" : ""}`;
      el.dataset.caseId = c.id;
      el.innerHTML = `
        <div class="case-item-top">
          <span class="case-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</span>
          ${hitPill}
        </div>
        <div class="case-meta-row">
          <span class="proc-badge proc-${escapeHtml(c.procedure)}">${escapeHtml(formatProcedureLabel(c.procedure))}</span>
          <span>${formatTimestamp(c.durationSec)}</span>
        </div>
      `;

      el.addEventListener("click", () => this.selectCase(c.id, false));

      if (c.source === "local") {
        const actions = document.createElement("div");
        actions.className = "local-case-actions";
        const storageTag = document.createElement("span");
        const isPersisted = c.localMeta?.persisted ?? false;
        storageTag.className = `storage-tag ${isPersisted ? "storage-saved" : "storage-session"}`;
        storageTag.textContent = isPersisted ? "Saved locally" : "Session only";
        storageTag.title = isPersisted
          ? "Embeddings & thumbnails are saved in this browser's IndexedDB."
          : "In memory only — will be cleared when this tab closes.";
        actions.appendChild(storageTag);
        if (c.requiresRelink) {
          const relinkBtn = document.createElement("button");
          relinkBtn.type = "button";
          relinkBtn.className = "btn btn-ghost btn-sm";
          relinkBtn.textContent = "Relink file";
          relinkBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            void this.triggerRelinkLocalVideo(c.id);
          });
          actions.appendChild(relinkBtn);
        }
        const procBtn = document.createElement("button");
        procBtn.type = "button";
        procBtn.className = "btn btn-ghost btn-sm";
        procBtn.textContent = c.procedure === "local_video" ? "Set procedure" : "Edit procedure";
        procBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          this.selectCase(c.id, true);
          const input = this.playerTitleEl.querySelector<HTMLInputElement>("#player-proc-input");
          if (input) {
            input.focus();
            input.select();
          }
        });
        actions.appendChild(procBtn);
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger btn-sm";
        delBtn.textContent = "Remove";
        delBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          await this.removeLocalCase(c.id);
        });
        actions.appendChild(delBtn);
        el.appendChild(actions);
      }

      return el;
    };

    this.demoCaseListEl.replaceChildren(...this.demoCases.map(renderCaseButton));

    const hasPersistedLocal = this.localCases.some((c) => c.localMeta?.persisted);
    this.clearSavedVideosBtn.classList.toggle("hidden", !hasPersistedLocal);

    if (this.localCases.length === 0) {
      this.localCaseListEl.innerHTML = `
        <div class="notice-box" style="color: var(--text-muted);">
          No local videos indexed yet. Click <strong>+ Index Local Videos</strong> to index one or more recordings privately on your machine.
        </div>
      `;
    } else {
      this.localCaseListEl.replaceChildren(...this.localCases.map(renderCaseButton));
    }
  }

  private renderStarterChips(): void {
    const categories = ["All", ...new Set(this.starterQueries.map((q) => q.category))];
    this.starterTabsEl.replaceChildren(
      ...categories.map((cat) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `tab-btn${cat === this.activeCategory ? " active" : ""}`;
        btn.textContent = cat;
        btn.addEventListener("click", () => {
          this.activeCategory = cat;
          this.renderStarterChips();
        });
        return btn;
      }),
    );

    const hint = document.createElement("span");
    hint.className = "starter-hint";
    hint.textContent = "Instant starter queries (0 MB download) · Or type any surgical phrase";
    this.starterTabsEl.appendChild(hint);

    const activeCase = this.getCaseById(this.activeCaseId);
    const filtered = this.starterQueries.filter(
      (q) => this.activeCategory === "All" || q.category === this.activeCategory,
    );

    // Prioritize chips relevant to the active procedure (demo or user-labeled local video)
    const activeProcKey = activeCase ? matchStarterProcedureKey(activeCase.procedure) : null;
    const sorted = [...filtered].sort((a, b) => {
      if (!activeProcKey || activeProcKey === "local_video") return 0;
      const aMatch = a.procedures.includes(activeProcKey) ? 0 : 1;
      const bMatch = b.procedures.includes(activeProcKey) ? 0 : 1;
      return aMatch - bMatch;
    });

    const activeQueryNorm = this.currentResult?.query.trim().toLowerCase() ?? "";

    this.chipListEl.replaceChildren(
      ...sorted.map((q) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = `query-chip${q.text.toLowerCase() === activeQueryNorm ? " active" : ""}`;
        chip.textContent = q.text;
        chip.dataset.query = q.text;
        chip.addEventListener("click", () => {
          this.searchInput.value = q.text;
          void this.executeSearch(q.text);
        });
        return chip;
      }),
    );
  }

  private selectCase(caseId: string, preserveTime = false): void {
    const videoCase = this.getCaseById(caseId);
    if (!videoCase) return;

    const changed = this.activeCaseId !== caseId;
    this.activeCaseId = caseId;

    if (videoCase.source === "local") {
      const currentVal = videoCase.procedure === "local_video" ? "" : videoCase.procedure;
      this.playerTitleEl.innerHTML = `
        <span>${escapeHtml(videoCase.title)}</span>
        <span class="player-proc-editor">
          <span class="phase-muted" style="font-weight: 500;">Procedure:</span>
          <input
            type="text"
            id="player-proc-input"
            data-testid="player-proc-input"
            class="player-proc-input"
            list="procedure-datalist"
            placeholder="Optional — pick or type any procedure"
            value="${escapeHtml(currentVal)}"
            aria-label="Procedure type for ${escapeHtml(videoCase.title)}"
          />
          <span class="player-proc-saved hidden" id="player-proc-saved">Saved</span>
        </span>
      `;
      const procInput = this.playerTitleEl.querySelector<HTMLInputElement>("#player-proc-input")!;
      const savedBadge = this.playerTitleEl.querySelector<HTMLElement>("#player-proc-saved")!;
      const commitProcedure = () => {
        const nextRaw = procInput.value.trim();
        const nextProc = nextRaw || "local_video";
        if (nextProc === videoCase.procedure) return;
        void this.updateCaseProcedure(videoCase.id, nextRaw, savedBadge);
      };
      procInput.addEventListener("change", commitProcedure);
      procInput.addEventListener("blur", commitProcedure);
      procInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          commitProcedure();
          procInput.blur();
        }
      });
    } else {
      this.playerTitleEl.innerHTML = `
        ${escapeHtml(videoCase.title)}
        <span class="proc-badge proc-${escapeHtml(videoCase.procedure)}">${escapeHtml(formatProcedureLabel(videoCase.procedure))}</span>
      `;
    }
    const metaParts = [
      `Duration ${formatTimestamp(videoCase.durationSec)}`,
      `${videoCase.frameCount} indexed frames`,
    ];
    if (videoCase.localMeta) {
      metaParts.push(
        `${videoCase.localMeta.width}×${videoCase.localMeta.height}`,
        `${videoCase.localMeta.droppedBlackFrames} black frames filtered`,
      );
    }
    this.playerMetaEl.textContent = metaParts.join(" · ");

    if (videoCase.videoUrl) {
      this.relinkOverlayEl.classList.add("hidden");
      if (changed || this.videoEl.src !== videoCase.videoUrl) {
        const prevT = preserveTime ? this.videoEl.currentTime : 0;
        this.videoEl.src = videoCase.videoUrl;
        if (prevT > 0) {
          this.videoEl.currentTime = prevT;
        }
      }
    } else {
      this.videoEl.removeAttribute("src");
      this.videoEl.load();
      this.relinkOverlayEl.classList.remove("hidden");
    }

    // Chapter jump pills
    if (videoCase.chapterStartsSec.length > 1) {
      this.chapterPillsEl.replaceChildren(
        ...videoCase.chapterStartsSec.map((sec, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn btn-ghost btn-sm";
          btn.textContent = `Seg ${idx + 1} (${formatTimestamp(sec)})`;
          btn.addEventListener("click", () => this.seekVideo(sec, false));
          return btn;
        }),
      );
    } else {
      this.chapterPillsEl.innerHTML = `<span style="font-size: 11.5px; color: var(--text-muted);">Shortcuts: <code>J</code>/<code>K</code> next/prev hit · <code>Space</code> play/pause</span>`;
    }

    // Heatmap axis ticks (5 evenly spaced timestamps)
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) =>
      formatTimestamp(f * videoCase.durationSec),
    );
    this.heatmapAxisEl.innerHTML = ticks.map((t) => `<span>${t}</span>`).join("");

    this.renderSidebarCases();
    this.renderPhasePanel();
    this.renderResults();
    this.syncHeatmap();

    // If scope is "current", re-run active query on the newly selected case
    if (changed && this.searchScope === "current" && this.currentResult) {
      void this.executeSearch(this.currentResult.query);
    }
  }

  private syncHeatmap(): void {
    const c = this.getCaseById(this.activeCaseId);
    const tl = c && this.currentResult ? this.currentResult.timelines.get(c.id) ?? null : null;
    this.heatmap.setData(c, tl, this.currentResult ? this.displayedHits : []);
    this.heatmap.setCurrentTime(this.videoEl.currentTime || 0);
  }

  private seekVideo(sec: number, autoPlay: boolean): void {
    const c = this.getCaseById(this.activeCaseId);
    if (!c || !c.videoUrl) return;
    const clamped = Math.max(0, Math.min(c.durationSec, sec));

    const applySeek = () => {
      this.videoEl.currentTime = clamped;
      this.heatmap.setCurrentTime(clamped);
      if (autoPlay) {
        void this.videoEl.play().catch(() => {
          // Autoplay may be blocked by browser policy if not direct click
        });
      }
    };

    if (this.videoEl.readyState >= 1) {
      applySeek();
    } else {
      this.videoEl.addEventListener("loadedmetadata", applySeek, { once: true });
    }
  }

  private setSearchStatus(message: string, progress?: number): void {
    this.searchStatusBar.classList.remove("hidden");
    this.searchStatusText.textContent = message;
    if (progress !== undefined) {
      this.searchProgressFill.style.width = `${Math.round(progress * 100)}%`;
    }
  }

  private clearSearchStatus(): void {
    this.searchStatusBar.classList.add("hidden");
  }

  async executeSearch(
    rawQuery: string,
    options?: { skipLlmExpansion?: boolean },
  ): Promise<void> {
    if (!this.meta || !this.queryEncoder) return;
    const trimmed = rawQuery.trim();
    if (!trimmed) return;

    if (this.isSearching) {
      this.pendingSearch = { rawQuery: trimmed, options };
      this.searchAbortController?.abort();
      return;
    }

    this.isSearching = true;
    this.searchBtn.disabled = true;

    let nextReq: {
      rawQuery: string;
      options?: { skipLlmExpansion?: boolean };
    } | null = { rawQuery: trimmed, options };

    try {
      while (nextReq) {
        const req = nextReq;
        nextReq = null;
        this.pendingSearch = null;

        const controller = new AbortController();
        this.searchAbortController = controller;

        try {
          const encoding = await this.queryEncoder.encode(
            req.rawQuery,
            (status) => {
              if (controller.signal.aborted) return;
              if (status.stage === "ready") {
                this.clearSearchStatus();
              } else {
                this.setSearchStatus(status.message, status.progress ?? 0.5);
              }
            },
            { ...req.options, signal: controller.signal },
          );

          if (controller.signal.aborted || this.pendingSearch) {
            nextReq = this.pendingSearch;
            continue;
          }

          const targetCases =
            this.searchScope === "current"
              ? [this.getCaseById(this.activeCaseId)].filter(
                  (c): c is VideoCase => c !== null,
                )
              : this.allCases();

          const result = searchVideoCases(targetCases, encoding, this.meta, 15);
          this.currentResult = result;
          this.activeHitIdx = -1;

          // Fire-and-forget anonymous telemetry (respects user opt-out; never sends video/filenames)
          sendSearchTelemetry(result, targetCases, this.meta.version, this.privacySettings);

          this.clearSearchStatus();
          this.renderExpansionPills();
          this.renderStarterChips();
          this.renderSidebarCases();
          this.renderResults();
          this.syncHeatmap();

          // If searching across all cases and the current case has no hits while another case does, switch view to top hit's case (without forcing autoplay)
          if (result.hits.length > 0 && this.searchScope === "all") {
            const activeHasHits = result.hits.some((h) => h.caseId === this.activeCaseId);
            if (!activeHasHits) {
              this.selectCase(result.hits[0].caseId, false);
            }
          }
        } catch (err) {
          if (
            controller.signal.aborted ||
            this.pendingSearch ||
            (err instanceof DOMException && err.name === "AbortError")
          ) {
            nextReq = this.pendingSearch;
            continue;
          }
          this.setSearchStatus(
            `Search failed: ${err instanceof Error ? err.message : String(err)}`,
            0,
          );
        }

        if (!nextReq && this.pendingSearch) {
          nextReq = this.pendingSearch;
        }
      }
    } finally {
      this.searchAbortController = null;
      this.isSearching = false;
      this.searchBtn.disabled = false;
    }
  }

  private renderResults(): void {
    const res = this.currentResult;
    if (!res) {
      this.displayedHits = [];
      this.resultsHeaderTitleEl.textContent = "Ranked Moments";
      this.resultsMetaEl.textContent = "Select a starter query or enter text above";
      this.exportCsvBtn.disabled = true;
      this.exportJsonBtn.disabled = true;
      this.prevHitBtn.disabled = true;
      this.nextHitBtn.disabled = true;
      this.resultsListEl.innerHTML = `
        <div class="results-empty">
          Click any clinical starter chip above for instant (&lt;50 ms) search across 5 Open-H surgical cases, or type any free-text surgical query.
        </div>
      `;
      return;
    }

    const totalMs = (res.encodeMs + res.searchMs).toFixed(1);
    const encLabel =
      res.encoderSource === "starter-cache" ? "starter cache" : "on-device MedCPT";

    // Optional phase filter restricted to the active case's selected phase
    const activePhaseState = this.activeCaseId
      ? this.phaseStates.get(this.activeCaseId)
      : undefined;
    const activeFilterKey = activePhaseState?.enabled
      ? activePhaseState.filterPhaseKey
      : null;

    let displayedHits: SearchHit[] = res.hits;
    if (activeFilterKey && this.activeCaseId) {
      const activeCase = this.getCaseById(this.activeCaseId);
      const timeline = res.timelines.get(this.activeCaseId);
      const chapters = this.getActiveChapters(this.activeCaseId);
      if (activeCase && timeline && chapters.length > 0) {
        displayedHits = computePhaseFilteredHits(
          activeCase,
          timeline,
          chapters,
          activeFilterKey,
          this.meta?.hitWindowSeconds ?? 5,
          15,
        );
      } else {
        displayedHits = [];
      }
    }
    this.displayedHits = displayedHits;
    if (this.activeHitIdx >= displayedHits.length) {
      this.activeHitIdx = -1;
    }

    this.resultsHeaderTitleEl.textContent = activeFilterKey
      ? `Ranked Moments (${displayedHits.length} in phase)`
      : `Ranked Moments (${res.hits.length})`;
    this.resultsMetaEl.textContent = `${totalMs} ms (${encLabel}) · ${res.wordings.length > 1 ? `${res.wordings.length} weighted phrasings` : `"${res.query}"`}`;

    const hasAnyHits = res.hits.length > 0;
    const hasDisplayedHits = displayedHits.length > 0;
    this.exportCsvBtn.disabled = !hasDisplayedHits;
    this.exportJsonBtn.disabled = !hasDisplayedHits;
    this.prevHitBtn.disabled = !hasDisplayedHits;
    this.nextHitBtn.disabled = !hasDisplayedHits;

    if (!hasAnyHits && !activeFilterKey) {
      this.resultsListEl.innerHTML = `<div class="results-empty">No matching frames found in the selected scope.</div>`;
      return;
    }

    const nodes: HTMLElement[] = [];

    if (activeFilterKey && activePhaseState && this.activeCaseId) {
      const chapters = this.getActiveChapters(this.activeCaseId);
      const matchCh = chapters.find((c) => c.phaseKey === activeFilterKey);
      const filterBanner = document.createElement("div");
      filterBanner.className = "phase-filter-banner";
      filterBanner.innerHTML = `
        <span>Filtered to phase: <strong style="color: ${escapeHtml(matchCh?.color ?? "var(--ska-lime)")};">${escapeHtml(matchCh?.phaseLabel ?? activeFilterKey)}</strong></span>
        <button type="button" class="link-btn" id="clear-phase-filter-btn">Show all</button>
      `;
      filterBanner
        .querySelector("#clear-phase-filter-btn")!
        .addEventListener("click", () => {
          activePhaseState.filterPhaseKey = null;
          this.activeHitIdx = -1;
          this.renderPhasePanel();
          this.renderResults();
          this.syncHeatmap();
        });
      nodes.push(filterBanner);
    }

    const topConfidence = (hasDisplayedHits ? displayedHits[0] : res.hits[0])?.confidence ?? 0;
    if (hasDisplayedHits && topConfidence < 0.2) {
      const warn = document.createElement("div");
      warn.className = "low-conf-banner";
      warn.dataset.testid = "low-conf-banner";
      warn.innerHTML = `<strong>Low match confidence (top match ${Math.round(topConfidence * 100)}%)</strong> — this concept may not appear in the selected ${activeFilterKey ? "surgical phase" : "video(s)"}, or may be outside the model's current training scope.`;
      nodes.push(warn);
    }

    if (displayedHits.length === 0) {
      const empty = document.createElement("div");
      empty.className = "results-empty";
      empty.textContent = activeFilterKey
        ? this.searchScope === "current" && !res.timelines.has(this.activeCaseId ?? "")
          ? "Re-run search on the current case to score frames in this surgical phase."
          : "No indexed frames fall inside the selected surgical phase. Click 'Show all' above to see all hits."
        : "No matching frames found in the selected scope.";
      nodes.push(empty);
    } else {
      for (let i = 0; i < displayedHits.length; i++) {
        nodes.push(this.buildHitCard(displayedHits[i], i));
      }
    }
    this.resultsListEl.replaceChildren(...nodes);
  }

  private buildHitCard(hit: SearchHit, idx: number): HTMLElement {
    const videoCase = this.getCaseById(hit.caseId);
    const pct = Math.round(hit.confidence * 100);
    const confClass = pct >= 55 ? "conf-high" : pct >= 25 ? "conf-med" : "conf-low";

    const voteKey = `${this.currentResult?.query ?? ""}::${hit.caseId}::${hit.timestampSec}`;
    const existingVote = this.clipVotes.get(voteKey);

    const card = document.createElement("div");
    card.setAttribute("role", "button");
    card.tabIndex = 0;
    card.className = `hit-card${idx === this.activeHitIdx ? " active" : ""}${pct < 15 ? " hit-card-low" : ""}`;
    card.dataset.hitIndex = String(idx);
    card.dataset.timestampSec = String(hit.timestampSec);
    card.dataset.caseId = hit.caseId;

    const hitChapters = this.getActiveChapters(hit.caseId);
    const hitPhase = hitChapters.length > 0
      ? findChapterAtTimestamp(hitChapters, hit.timestampSec)
      : null;
    const hitPhaseBadge = hitPhase
      ? `<span class="hit-phase-pill" style="border-color: ${escapeHtml(hitPhase.color ?? "#0090d0")}66; color: ${escapeHtml(hitPhase.color ?? "#0090d0")};"><span class="phase-swatch" style="background: ${escapeHtml(hitPhase.color ?? "#0090d0")};"></span>${escapeHtml(hitPhase.phaseLabel)}</span>`
      : "";

    card.innerHTML = `
      <div class="hit-card-top">
        <div class="hit-left">
          <span class="hit-rank">#${hit.rank}</span>
          <span class="hit-case-name" title="${escapeHtml(hit.caseTitle)}">${escapeHtml(hit.caseTitle)}</span>
        </div>
        <div class="hit-right">
          <span class="hit-time">${formatTimestamp(hit.timestampSec)}</span>
          <span class="conf-badge ${confClass}" title="Calibrated ${this.meta?.numSeeds ?? 6}-seed match probability (raw cosine: ${hit.score.toFixed(4)})">${pct}%</span>
        </div>
      </div>
      ${hitPhaseBadge ? `<div class="hit-phase-row">${hitPhaseBadge}</div>` : ""}
      <div class="hit-strip"></div>
      <div class="hit-card-footer">
        <span class="hit-feedback-label">${existingVote ? (this.privacySettings.telemetryEnabled ? "Feedback recorded — thank you" : "Marked locally (telemetry off)") : "Relevant match?"}</span>
        <div class="hit-feedback-btns">
          <button type="button" class="vote-btn vote-up${existingVote === 1 ? " voted" : ""}" data-vote="1" aria-label="Thumbs up — relevant clip" title="Relevant clip">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>
          </button>
          <button type="button" class="vote-btn vote-down${existingVote === -1 ? " voted" : ""}" data-vote="-1" aria-label="Thumbs down — not relevant" title="Not relevant">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>
          </button>
        </div>
      </div>
    `;

    const stripEl = card.querySelector<HTMLElement>(".hit-strip")!;
    if (videoCase) {
      for (const localIdx of hit.stripLocalIndices) {
        const frameWrap = document.createElement("div");
        const isCenter = localIdx === hit.localFrameIdx;
        frameWrap.className = `strip-frame${isCenter ? " center" : ""}`;

        const spriteDiv = document.createElement("div");
        spriteDiv.className = "strip-sprite";
        applySpriteStyle(spriteDiv, videoCase, localIdx);

        const tsLabel = document.createElement("span");
        tsLabel.className = "strip-ts-label";
        tsLabel.textContent = formatTimestamp(videoCase.timestampsSec[localIdx]);

        frameWrap.append(spriteDiv, tsLabel);
        stripEl.appendChild(frameWrap);
      }
    }

    const labelEl = card.querySelector<HTMLElement>(".hit-feedback-label")!;
    const upBtn = card.querySelector<HTMLButtonElement>(".vote-up")!;
    const downBtn = card.querySelector<HTMLButtonElement>(".vote-down")!;

    const handleVote = (ev: MouseEvent, vote: 1 | -1) => {
      ev.stopPropagation();
      this.clipVotes.set(voteKey, vote);
      upBtn.classList.toggle("voted", vote === 1);
      downBtn.classList.toggle("voted", vote === -1);
      if (this.currentResult && this.meta) {
        const sent = sendClipFeedback(
          this.currentResult,
          hit,
          vote,
          this.meta.version,
          this.privacySettings,
        );
        labelEl.textContent = sent
          ? "Feedback recorded — thank you"
          : "Marked locally (telemetry off)";
      }
    };

    upBtn.addEventListener("click", (ev) => handleVote(ev, 1));
    downBtn.addEventListener("click", (ev) => handleVote(ev, -1));

    card.addEventListener("click", () => this.activateHit(idx));
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        this.activateHit(idx);
      }
    });
    return card;
  }

  private activateHit(idx: number): void {
    const hits = this.displayedHits;
    if (idx < 0 || idx >= hits.length) return;

    this.activeHitIdx = idx;
    const hit = hits[idx];

    if (this.activeCaseId !== hit.caseId) {
      this.selectCase(hit.caseId, false);
    }

    // Pre-roll 2 seconds before peak moment so the surgeon sees context unfold
    const seekSec = Math.max(0, hit.timestampSec - 2);
    this.seekVideo(seekSec, true);

    // Update active highlight card styling via data-hit-index & scroll into view
    const cards = this.resultsListEl.querySelectorAll<HTMLElement>(".hit-card");
    cards.forEach((c) => {
      const isMatch = Number(c.dataset.hitIndex) === idx;
      c.classList.toggle("active", isMatch);
      if (isMatch) {
        c.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  }

  private stepHit(delta: number): void {
    const hits = this.displayedHits;
    if (hits.length === 0) return;
    const next =
      this.activeHitIdx < 0
        ? delta > 0
          ? 0
          : hits.length - 1
        : (this.activeHitIdx + delta + hits.length) % hits.length;
    this.activateHit(next);
  }

  // --- Local Video Batch Indexing & Relinking ---

  private async promptPickLocalVideos(): Promise<void> {
    if (typeof window.showOpenFilePicker === "function") {
      try {
        const handles = await window.showOpenFilePicker({
          multiple: true,
          types: [
            {
              description: "Surgical Video Files",
              accept: { "video/*": [".mp4", ".mov", ".mkv", ".webm", ".m4v"] },
            },
          ],
        });
        if (handles.length === 0) return;
        const items = await Promise.all(
          handles.map(async (fileHandle) => ({
            file: await fileHandle.getFile(),
            fileHandle,
          })),
        );
        await this.stageLocalVideos(items);
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        // Fall through to standard <input type="file" multiple>
      }
    }
    this.indexFileInputEl.click();
  }

  private async stageLocalVideos(
    items: Array<{ file: File; fileHandle?: FileSystemFileHandleLike }>,
  ): Promise<void> {
    if (items.length === 0) return;
    this.indexModalEl.classList.remove("hidden");

    const newlyAdded = items.map(({ file, fileHandle }) => ({
      id: `${file.name}::${file.size}::${file.lastModified}`,
      file,
      fileHandle,
      durationSec: null as number | null,
      procedure: "",
    }));

    for (const entry of newlyAdded) {
      if (!this.stagedVideos.some((s) => s.id === entry.id)) {
        this.stagedVideos.push(entry);
      }
    }
    this.renderStagedVideos();

    // Probe each video's metadata duration in parallel (~50 ms, zero decoding)
    await Promise.all(
      newlyAdded.map(async (entry) => {
        const dur = await probeVideoDuration(entry.file);
        const target = this.stagedVideos.find((s) => s.id === entry.id);
        if (target) target.durationSec = dur;
      }),
    );
    this.renderStagedVideos();
  }

  private renderStagedVideos(): void {
    if (this.stagedVideos.length === 0) {
      this.indexStagedWrapEl.classList.add("hidden");
      this.indexStagedListEl.innerHTML = "";
      this.indexStagedSummaryEl.textContent = "";
      return;
    }

    this.indexStagedWrapEl.classList.remove("hidden");
    const showApplyAll = this.stagedVideos.length > 1;

    const rows = this.stagedVideos.map((entry, idx) => {
      const row = document.createElement("div");
      row.className = "staged-row";

      const durText =
        entry.durationSec !== null ? formatTimestamp(entry.durationSec) : "Probing...";
      const estText =
        entry.durationSec !== null
          ? formatEstimateRange(estimateIndexingTime(entry.durationSec, this.gpuCap))
          : "estimating...";

      const top = document.createElement("div");
      top.className = "staged-row-top";
      top.innerHTML = `
        <span class="staged-name" title="${escapeHtml(entry.file.name)}">${escapeHtml(entry.file.name)}</span>
        <span class="staged-meta">${durText} · Est. <strong>${estText}</strong></span>
        <button type="button" class="staged-remove-btn" aria-label="Remove ${escapeHtml(entry.file.name)}" title="Remove">×</button>
      `;
      top.querySelector(".staged-remove-btn")!.addEventListener("click", () => {
        this.stagedVideos.splice(idx, 1);
        this.renderStagedVideos();
      });

      const procWrap = document.createElement("div");
      procWrap.className = "staged-proc-row";

      const input = document.createElement("input");
      input.type = "text";
      input.className = "staged-proc-input";
      input.setAttribute("list", "procedure-datalist");
      input.placeholder = "Procedure type (optional — pick or type, e.g. Cholecystectomy)";
      input.value = entry.procedure;
      input.addEventListener("input", () => {
        entry.procedure = input.value;
      });
      procWrap.appendChild(input);

      if (showApplyAll && idx === 0) {
        const applyBtn = document.createElement("button");
        applyBtn.type = "button";
        applyBtn.className = "btn btn-ghost btn-sm";
        applyBtn.textContent = "Apply to all";
        applyBtn.title = "Copy this procedure label to all staged videos";
        applyBtn.addEventListener("click", () => {
          for (const s of this.stagedVideos) s.procedure = entry.procedure;
          this.renderStagedVideos();
        });
        procWrap.appendChild(applyBtn);
      }

      row.append(top, procWrap);
      return row;
    });

    this.indexStagedListEl.replaceChildren(...rows);

    const knownDurations = this.stagedVideos
      .map((s) => s.durationSec)
      .filter((d): d is number => d !== null);
    const totalDur = knownDurations.reduce((a, b) => a + b, 0);
    const count = this.stagedVideos.length;

    if (knownDurations.length === count && totalDur > 0) {
      const totalEst = estimateIndexingTime(totalDur, this.gpuCap);
      this.indexStagedSummaryEl.innerHTML = `${count} video${count === 1 ? "" : "s"} (${formatHumanDuration(totalDur)}) · Est. <strong>${formatEstimateRange(totalEst)}</strong>`;
    } else {
      this.indexStagedSummaryEl.textContent = `${count} video${count === 1 ? "" : "s"} queued`;
    }

    this.indexStartBtnEl.textContent =
      count === 1 ? "Start Indexing" : `Start Indexing (${count} videos)`;
    this.indexStartBtnEl.disabled =
      Boolean(this.activeIndexer) || !(this.gpuCap.supported && this.gpuCap.shaderF16);
  }

  private async startBatchLocalIndexing(
    items: Array<{ file: File; fileHandle?: FileSystemFileHandleLike; procedure?: string }>,
  ): Promise<void> {
    if (!this.meta || items.length === 0) return;

    this.batchCancelled = false;
    this.indexModalEl.classList.remove("hidden");
    this.indexProgressWrapEl.style.display = "flex";
    this.indexOverallWrapEl.style.display = "flex";
    this.indexPickBtn.disabled = true;
    this.indexCancelBtn.disabled = false;
    this.sidebarBatchBarEl.classList.remove("hidden");

    type QueueItemState = {
      name: string;
      status: "queued" | "indexing" | "done" | "cached" | "error" | "cancelled";
      detail: string;
    };

    const queue: QueueItemState[] = items.map(({ file }) => ({
      name: file.name,
      status: "queued",
      detail: formatBytes(file.size),
    }));

    const renderQueue = () => {
      this.indexQueueListEl.innerHTML = queue
        .map(
          (q) => `
          <div class="queue-row queue-${q.status}">
            <span class="queue-name" title="${escapeHtml(q.name)}">${escapeHtml(q.name)}</span>
            <span class="queue-status">${escapeHtml(q.detail)}</span>
          </div>
        `,
        )
        .join("");
    };

    const updateOverall = (completedCount: number, currentProgress: number, activeName: string) => {
      const total = items.length;
      const overall = Math.min(1, (completedCount + currentProgress) / total);
      const pct = Math.round(overall * 100);
      const label =
        total === 1
          ? `Indexing ${activeName} (${pct}%)`
          : `Video ${Math.min(completedCount + 1, total)} of ${total}: ${activeName} (${pct}%)`;
      this.indexOverallTextEl.textContent = label;
      this.indexOverallFillEl.style.width = `${pct}%`;
      this.sidebarBatchTextEl.textContent = label;
      this.sidebarBatchFillEl.style.width = `${pct}%`;
    };

    renderQueue();

    const persistIndex = this.indexPersistCheckboxEl.checked;
    let wakeLock: { release(): Promise<void> } | null = null;
    try {
      const navWithWake = navigator as Navigator & {
        wakeLock?: { request(type: "screen"): Promise<{ release(): Promise<void> }> };
      };
      wakeLock = (await navWithWake.wakeLock?.request("screen")) ?? null;
    } catch {
      // Wake Lock optional — ignore if unsupported or denied
    }

    let lastIndexedCase: VideoCase | null = null;
    let hadError = false;

    try {
      for (let i = 0; i < items.length; i++) {
        if (this.batchCancelled) {
          queue[i].status = "cancelled";
          queue[i].detail = "Cancelled";
          renderQueue();
          continue;
        }

        const { file, fileHandle, procedure } = items[i];
        queue[i].status = "indexing";
        queue[i].detail = "Starting...";
        renderQueue();

        this.indexStatFpsEl.textContent = "—";
        this.indexStatFramesEl.textContent = "—";
        this.indexStatEtaEl.textContent = "—";
        this.indexProgressFillEl.style.width = "0%";
        updateOverall(i, 0, file.name);

        const indexer = new LocalVideoIndexer();
        this.activeIndexer = indexer;

        const fingerprint = makeFileFingerprint(
          file,
          this.meta.models.chest.sha256,
        );
        const existingSessionCase = this.localCases.find(
          (c) => c.localMeta?.fingerprint === fingerprint,
        );

        try {
          const result = await indexer.indexFile(
            file,
            this.meta,
            (u: IndexingProgress) => {
              this.indexStageTextEl.textContent = `${file.name}: ${u.message}`;
              this.indexProgressFillEl.style.width = `${Math.round(u.progress * 100)}%`;
              queue[i].detail = `${Math.round(u.progress * 100)}%`;
              updateOverall(i, u.progress, file.name);

              if (u.fps !== undefined) {
                this.indexStatFpsEl.textContent = `${u.fps.toFixed(1)} fps`;
              }
              if (u.validFrames !== undefined) {
                this.indexStatFramesEl.textContent = `${u.validFrames} / ${u.droppedBlackFrames ?? 0}`;
              }
              if (u.etaSec !== undefined) {
                this.indexStatEtaEl.textContent =
                  u.etaSec < 60
                    ? `${Math.ceil(u.etaSec)} s`
                    : `${(u.etaSec / 60).toFixed(1)} min`;
              }
              renderQueue();
            },
            { fileHandle, persistIndex, procedure, existingSessionCase },
          );

          if (fileHandle) {
            this.localFileHandles.set(result.videoCase.id, fileHandle);
          }

          queue[i].status = result.fromStoredIndex ? "cached" : "done";
          queue[i].detail = result.fromStoredIndex
            ? `Saved (${result.videoCase.frameCount} f)`
            : `${persistIndex ? "Saved" : "Ready"} (${result.videoCase.frameCount} f)`;
          renderQueue();

          // Replace if already present (revoking old blob URLs), otherwise prepend
          const existingIdx = this.localCases.findIndex((c) => c.id === result.videoCase.id);
          if (existingIdx >= 0) {
            const prev = this.localCases[existingIdx];
            if (prev !== result.videoCase) {
              if (prev.videoUrl) URL.revokeObjectURL(prev.videoUrl);
              prev.localSprites?.forEach((s) => URL.revokeObjectURL(s.objectUrl));
            }
            this.localCases[existingIdx] = result.videoCase;
          } else {
            this.localCases.unshift(result.videoCase);
          }
          lastIndexedCase = result.videoCase;
          this.renderSidebarCases();
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          if (this.batchCancelled || message === "Indexing cancelled.") {
            queue[i].status = "cancelled";
            queue[i].detail = "Cancelled";
            this.indexStageTextEl.textContent = "Indexing cancelled.";
          } else {
            hadError = true;
            queue[i].status = "error";
            queue[i].detail = "Failed";
            this.indexStageTextEl.textContent = `${file.name}: ${message}`;
          }
          renderQueue();
        } finally {
          this.activeIndexer = null;
        }
      }
    } finally {
      await wakeLock?.release().catch(() => {});
    }

    this.indexPickBtn.disabled = !(this.gpuCap.supported && this.gpuCap.shaderF16);
    this.indexCancelBtn.disabled = true;
    this.sidebarBatchBarEl.classList.add("hidden");
    this.updateGpuStatusUI();

    if (lastIndexedCase) {
      this.selectCase(lastIndexedCase.id, false);
      if (this.currentResult) {
        void this.executeSearch(this.currentResult.query);
      }
    }

    const doneCount = queue.filter((q) => q.status === "done" || q.status === "cached").length;
    if (!this.batchCancelled && !hadError) {
      this.indexOverallFillEl.style.width = "100%";
      this.indexOverallTextEl.textContent = `Finished indexing ${doneCount} of ${items.length} video${items.length === 1 ? "" : "s"}`;
      window.setTimeout(() => {
        if (!this.activeIndexer) {
          this.indexModalEl.classList.add("hidden");
        }
      }, 900);
    }
  }

  private async updateCaseProcedure(
    caseId: string,
    rawProcedure: string,
    savedBadgeEl?: HTMLElement,
  ): Promise<void> {
    const target = this.localCases.find((c) => c.id === caseId);
    if (!target) return;
    const trimmed = rawProcedure.trim();
    const nextProc = trimmed || "local_video";
    target.procedure = nextProc;

    if (target.localMeta?.persisted) {
      await updateLocalVideoProcedure(caseId, trimmed || undefined).catch(() => {});
    }

    // Update any active search hits for this case so exports & clip feedback reflect the new label
    if (this.currentResult) {
      for (const h of this.currentResult.hits) {
        if (h.caseId === caseId) {
          h.procedure = nextProc;
        }
      }
      for (const h of this.displayedHits) {
        if (h.caseId === caseId) {
          h.procedure = nextProc;
        }
      }
    }

    this.renderSidebarCases();
    this.renderStarterChips();

    if (this.activeCaseId === caseId) {
      const input = this.playerTitleEl.querySelector<HTMLInputElement>("#player-proc-input");
      if (input && input.value.trim() !== trimmed) {
        input.value = trimmed;
      }
      this.renderPhasePanel();
    }

    if (savedBadgeEl) {
      savedBadgeEl.classList.remove("hidden");
      window.setTimeout(() => savedBadgeEl.classList.add("hidden"), 1500);
    }
  }

  private async triggerRelinkLocalVideo(caseId: string): Promise<void> {
    const handle = this.localFileHandles.get(caseId);
    if (handle && typeof handle.requestPermission === "function") {
      try {
        const perm = await handle.requestPermission({ mode: "read" });
        if (perm === "granted") {
          const file = await handle.getFile();
          await this.attachRelinkedFile(caseId, file);
          return;
        }
      } catch {
        // Fall through to file input
      }
    }
    this.pendingRelinkCaseId = caseId;
    this.relinkFileInputEl.click();
  }

  private async attachRelinkedFile(caseId: string, file: File): Promise<void> {
    const target = this.localCases.find((c) => c.id === caseId);
    if (!target) return;

    // Guard against accidentally attaching a different patient/surgery video file
    if (target.localMeta) {
      const sizeMismatch = file.size !== target.localMeta.fileSize;
      const nameMismatch = file.name !== target.localMeta.fileName;
      let durationMismatch = false;
      if (sizeMismatch || nameMismatch) {
        const probedDur = await probeVideoDuration(file);
        if (probedDur !== null && Math.abs(probedDur - target.durationSec) > 1.5) {
          durationMismatch = true;
        }
      }
      if (sizeMismatch || durationMismatch) {
        const ok = window.confirm(
          `Selected file "${file.name}" (${formatBytes(file.size)}) does not match the indexed recording "${target.localMeta.fileName}" (${formatBytes(target.localMeta.fileSize)}).\n\nAttach this video file anyway?`,
        );
        if (!ok) return;
      }
    }

    if (target.videoUrl) URL.revokeObjectURL(target.videoUrl);
    target.videoUrl = URL.createObjectURL(file);
    target.requiresRelink = false;
    this.renderSidebarCases();
    if (this.activeCaseId === caseId) {
      this.selectCase(caseId, false);
    }
  }

  private async removeLocalCase(caseId: string): Promise<void> {
    const idx = this.localCases.findIndex((c) => c.id === caseId);
    if (idx < 0) return;
    const [removed] = this.localCases.splice(idx, 1);
    if (removed.videoUrl) URL.revokeObjectURL(removed.videoUrl);
    removed.localSprites?.forEach((s) => URL.revokeObjectURL(s.objectUrl));
    this.localFileHandles.delete(caseId);
    this.phaseDetectSeq.delete(caseId);
    this.phaseStates.delete(caseId);
    if (removed.localMeta?.persisted) {
      await deleteLocalVideo(caseId).catch(() => {});
    }

    if (this.activeCaseId === caseId) {
      const fallback = this.allCases()[0];
      if (fallback) this.selectCase(fallback.id, false);
      else this.activeCaseId = null;
    }
    this.renderSidebarCases();
    if (this.currentResult) {
      void this.executeSearch(this.currentResult.query);
    }
  }

  private async clearAllSavedLocalCases(): Promise<void> {
    await clearAllLocalVideos().catch(() => {});
    const remaining: VideoCase[] = [];
    for (const c of this.localCases) {
      if (c.localMeta?.persisted) {
        if (c.videoUrl) URL.revokeObjectURL(c.videoUrl);
        c.localSprites?.forEach((s) => URL.revokeObjectURL(s.objectUrl));
        this.localFileHandles.delete(c.id);
        this.phaseDetectSeq.delete(c.id);
        this.phaseStates.delete(c.id);
      } else {
        remaining.push(c);
      }
    }
    this.localCases = remaining;

    if (!this.getCaseById(this.activeCaseId)) {
      const fallback = this.allCases()[0];
      if (fallback) this.selectCase(fallback.id, false);
      else this.activeCaseId = null;
    }
    this.renderSidebarCases();
    if (this.currentResult) {
      void this.executeSearch(this.currentResult.query);
    }
  }

  // --- Procedure Detection & Surgical Phase Recognition ---

  private getProcedureMetaByKey(key: string | null): ProcedurePhaseMeta | null {
    if (!key || !this.phaseMeta) return null;
    return this.phaseMeta.procedures.find((p) => p.key === key) ?? null;
  }

  private initDemoPhaseStates(phaseMeta: PhaseMeta): void {
    for (const [caseId, dc] of Object.entries(phaseMeta.demoCases)) {
      const isSupported = dc.detectedProcedure !== "other";
      const procMeta = isSupported
        ? this.getProcedureMetaByKey(dc.detectedProcedure)
        : null;
      const chaptersDefault = procMeta
        ? hydrateChapterColors(dc.chaptersDefault, procMeta.phases)
        : [];
      const chaptersCompleteSurgery = procMeta
        ? hydrateChapterColors(dc.chaptersCompleteSurgery, procMeta.phases)
        : [];

      this.phaseStates.set(caseId, {
        enabled: true,
        loading: false,
        detection: {
          detectedProcedure: dc.detectedProcedure,
          isSupported,
          confidence: dc.confidence,
          probs: dc.procedureProbs,
        },
        activeProcedureKey: isSupported ? dc.detectedProcedure : null,
        manualOverride: false,
        completeSurgeryMode: false,
        chaptersDefault,
        chaptersCompleteSurgery,
        filterPhaseKey: null,
      });
    }
  }

  private getActiveChapters(caseId: string): PhaseChapter[] {
    const st = this.phaseStates.get(caseId);
    if (!st || !st.enabled || !st.activeProcedureKey) return [];
    return st.completeSurgeryMode ? st.chaptersCompleteSurgery : st.chaptersDefault;
  }

  private getActivePhaseChaptersMap(): Map<string, PhaseChapter[]> {
    const map = new Map<string, PhaseChapter[]>();
    for (const c of this.allCases()) {
      const ch = this.getActiveChapters(c.id);
      if (ch.length > 0) map.set(c.id, ch);
    }
    return map;
  }

  private async runLocalPhaseDetection(
    videoCase: VideoCase,
    forcedProcedureKey?: string,
  ): Promise<void> {
    if (!this.phaseMeta) return;
    if (!videoCase.binned3s || videoCase.binned3s.length === 0) {
      this.phaseStates.set(videoCase.id, {
        enabled: true,
        loading: false,
        error: "No 3-second binned features available for this video.",
        detection: null,
        activeProcedureKey: null,
        manualOverride: false,
        completeSurgeryMode: false,
        chaptersDefault: [],
        chaptersCompleteSurgery: [],
        filterPhaseKey: null,
      });
      this.renderPhasePanel();
      return;
    }

    const seq = (this.phaseDetectSeq.get(videoCase.id) ?? 0) + 1;
    this.phaseDetectSeq.set(videoCase.id, seq);
    const isStale = () => this.phaseDetectSeq.get(videoCase.id) !== seq;

    const prev = this.phaseStates.get(videoCase.id);
    const state: CasePhaseState = {
      enabled: true,
      loading: true,
      loadingMessage: forcedProcedureKey
        ? `Running ${this.getProcedureMetaByKey(forcedProcedureKey)?.shortTitle ?? forcedProcedureKey} phase model...`
        : "Detecting procedure type (WASM)...",
      detection: prev?.detection ?? null,
      activeProcedureKey: prev?.activeProcedureKey ?? null,
      manualOverride: Boolean(forcedProcedureKey),
      completeSurgeryMode: prev?.completeSurgeryMode ?? false,
      chaptersDefault: [],
      chaptersCompleteSurgery: [],
      filterPhaseKey: null,
    };
    this.phaseStates.set(videoCase.id, state);
    this.renderPhasePanel();

    try {
      let detection = state.detection;
      if (!forcedProcedureKey) {
        detection = await this.phaseEngine.detectProcedure(
          videoCase.binned3s,
          this.phaseMeta,
          (msg) => {
            if (isStale()) return;
            state.loadingMessage = msg;
            this.renderPhasePanel();
          },
        );
        if (isStale()) return;
        state.detection = detection;
      }

      const targetProcKey = forcedProcedureKey
        ? forcedProcedureKey
        : detection?.isSupported
          ? detection.detectedProcedure
          : null;

      state.activeProcedureKey = targetProcKey;

      if (targetProcKey) {
        const procMeta = this.getProcedureMetaByKey(targetProcKey);
        if (procMeta) {
          const { chaptersDefault, chaptersCompleteSurgery } =
            await this.phaseEngine.recognizePhases(
              videoCase.binned3s,
              procMeta,
              this.phaseMeta,
              (msg) => {
                if (isStale()) return;
                state.loadingMessage = msg;
                this.renderPhasePanel();
              },
            );
          if (isStale()) return;
          state.chaptersDefault = chaptersDefault;
          state.chaptersCompleteSurgery = chaptersCompleteSurgery;

          // If user left the local video unlabeled, fill in the detected procedure name
          if (videoCase.procedure === "local_video" && !forcedProcedureKey) {
            void this.updateCaseProcedure(videoCase.id, procMeta.shortTitle);
          }
        }
      }

      state.loading = false;
      state.loadingMessage = undefined;
      state.error = undefined;
    } catch (err) {
      if (isStale()) return;
      state.loading = false;
      state.loadingMessage = undefined;
      state.error = err instanceof Error ? err.message : String(err);
    }

    if (isStale()) return;
    this.renderPhasePanel();
    this.renderResults();
    this.syncHeatmap();
  }

  private renderPhasePanel(): void {
    const videoCase = this.getCaseById(this.activeCaseId);
    if (!videoCase || !this.phaseMeta) {
      this.phasePanelEl.innerHTML = "";
      return;
    }

    const st = this.phaseStates.get(videoCase.id);
    const isDemo = videoCase.source === "demo";

    // Opt-in state for local videos before user clicks "Detect Procedure & Phases"
    if (!st || !st.enabled) {
      if (isDemo) {
        const demoMeta = this.phaseMeta.demoCases[videoCase.id];
        if (!demoMeta) {
          this.phasePanelEl.innerHTML = "";
          return;
        }
        this.phasePanelEl.innerHTML = `
          <div class="phase-controls-row">
            <span class="phase-muted">Surgical phase timeline is off (search only).</span>
            <button type="button" class="btn btn-ghost btn-sm" id="enable-phase-btn" data-testid="enable-phase-btn">Show Surgical Phases</button>
          </div>
        `;
        this.phasePanelEl
          .querySelector("#enable-phase-btn")!
          .addEventListener("click", () => {
            if (st) st.enabled = true;
            this.renderPhasePanel();
            this.renderResults();
          });
        return;
      }

      this.phasePanelEl.innerHTML = `
        <div class="phase-controls-row">
          <div class="phase-optin-copy">
            <strong>Surgical Phase Timeline</strong>
            <span class="phase-muted">Optional · Detects 6 supported procedures &amp; color-codes surgical phases locally on CPU WASM (~2.7–6.7 MB, &lt;300 ms).</span>
          </div>
          <button type="button" class="btn btn-ghost btn-sm" id="enable-phase-btn" data-testid="enable-phase-btn">Detect Procedure &amp; Phases</button>
        </div>
      `;
      this.phasePanelEl
        .querySelector("#enable-phase-btn")!
        .addEventListener("click", () => {
          void this.runLocalPhaseDetection(videoCase);
        });
      return;
    }

    // Loading state
    if (st.loading) {
      this.phasePanelEl.innerHTML = `
        <div class="phase-controls-row">
          <span class="phase-status-pill phase-status-loading">
            <span class="dot"></span> ${escapeHtml(st.loadingMessage ?? "Running phase recognition...")}
          </span>
        </div>
      `;
      return;
    }

    const procMeta = this.getProcedureMetaByKey(st.activeProcedureKey);
    const chapters = this.getActiveChapters(videoCase.id);

    // Status badge
    let statusBadgeHtml: string;
    if (st.error) {
      statusBadgeHtml = `<span class="phase-status-pill phase-status-ood">Phase detection failed: ${escapeHtml(st.error)}</span>`;
    } else if (st.manualOverride && procMeta) {
      statusBadgeHtml = `<span class="phase-status-pill phase-status-ok"><span class="dot"></span> Manual: ${escapeHtml(procMeta.shortTitle)}</span>`;
    } else if (st.detection?.isSupported && procMeta) {
      const confPct = Math.round(st.detection.confidence * 100);
      statusBadgeHtml = `<span class="phase-status-pill phase-status-ok"><span class="dot"></span> ${escapeHtml(procMeta.shortTitle)} (${confPct}%)</span>`;
    } else {
      const customLabel =
        !isDemo && videoCase.procedure !== "local_video"
          ? ` (${escapeHtml(formatProcedureLabel(videoCase.procedure))})`
          : "";
      const setLabelLink = !isDemo
        ? ` <button type="button" class="link-btn" id="phase-set-label-btn">${videoCase.procedure === "local_video" ? "Set procedure label" : "Edit procedure label"}</button>`
        : "";
      statusBadgeHtml = `<span class="phase-status-pill phase-status-ood">Phase model not recognized${customLabel} — Keyword search active</span>${setLabelLink}`;
    }

    // Override dropdown
    let selectHtml = "";
    if (!isDemo) {
      const options = [
        `<option value="__auto__"${!st.manualOverride ? " selected" : ""}>Phase model: Auto-detect (6 supported)</option>`,
        ...this.phaseMeta.procedures.map(
          (p) =>
            `<option value="${escapeHtml(p.key)}"${st.manualOverride && st.activeProcedureKey === p.key ? " selected" : ""}>Phase model: ${escapeHtml(p.title)}</option>`,
        ),
        `<option value="__off__">Phase model: Off (Search Only)</option>`,
      ];
      selectHtml = `<select class="phase-select" id="phase-proc-select" data-testid="phase-proc-select" aria-label="Phase recognition model override">${options.join("")}</select>`;
    } else if (procMeta) {
      selectHtml = `<button type="button" class="btn btn-ghost btn-sm" id="phase-hide-demo-btn">Hide Phases</button>`;
    }

    // Optional Complete Surgery Mode toggle (Soft-Viterbi, off by default)
    let viterbiHtml = "";
    if (procMeta && chapters.length > 0) {
      const suggest = procMeta.viterbiRecommended && videoCase.durationSec > 1200;
      viterbiHtml = `
        <label class="phase-viterbi-toggle" title="Applies Soft-Viterbi phase ordering for complete start-to-finish surgeries. Keep off for short clips.">
          <input type="checkbox" id="phase-viterbi-checkbox" data-testid="phase-viterbi-checkbox"${st.completeSurgeryMode ? " checked" : ""} />
          <span>Complete Surgery Mode${suggest ? ' <em style="color: var(--ska-lime);">(recommended)</em>' : ""}</span>
        </label>
      `;
    }

    // Color-coded phase chapter bar
    let barHtml = "";
    let chipsHtml = "";
    if (chapters.length > 0 && videoCase.durationSec > 0) {
      const dur = videoCase.durationSec;
      const segsHtml = chapters
        .map((ch, idx) => {
          const leftPct = Math.max(0, Math.min(100, (ch.startSec / dur) * 100));
          const widthPct = Math.max(
            0.35,
            Math.min(100 - leftPct, ((ch.endSec - ch.startSec) / dur) * 100),
          );
          const color = ch.color ?? "#0090d0";
          const dimmed =
            st.filterPhaseKey && st.filterPhaseKey !== ch.phaseKey ? " dimmed" : "";
          const tip = `${ch.phaseLabel} · ${formatTimestamp(ch.startSec)}–${formatTimestamp(ch.endSec)} (${Math.round(ch.confidence * 100)}%)`;
          return `<button type="button" class="phase-seg${dimmed}" data-chapter-idx="${idx}" style="left:${leftPct.toFixed(3)}%; width:${widthPct.toFixed(3)}%; background:${escapeHtml(color)};" title="${escapeHtml(tip)}" aria-label="${escapeHtml(tip)}"></button>`;
        })
        .join("");

      barHtml = `
        <div class="phase-bar-header">
          <span><strong>Surgical Phases</strong> <span id="phase-current-readout" class="phase-current-readout"></span></span>
          <span class="phase-muted">Click any segment to jump · Click a phase below to filter hits</span>
        </div>
        <div class="phase-bar" id="phase-bar" data-testid="phase-bar">${segsHtml}</div>
      `;

      // Unique phases present in the video for clickable filter chips
      const seen = new Map<string, PhaseChapter>();
      for (const ch of chapters) {
        if (!seen.has(ch.phaseKey)) seen.set(ch.phaseKey, ch);
      }
      const chipBtns = [
        `<button type="button" class="phase-chip${st.filterPhaseKey === null ? " active" : ""}" data-phase-key="">All phases</button>`,
        ...Array.from(seen.values()).map((ch) => {
          const active = st.filterPhaseKey === ch.phaseKey ? " active" : "";
          return `<button type="button" class="phase-chip${active}" data-phase-key="${escapeHtml(ch.phaseKey)}"><span class="phase-swatch" style="background:${escapeHtml(ch.color ?? "#0090d0")};"></span>${escapeHtml(ch.phaseLabel)}</button>`;
        }),
      ];
      chipsHtml = `<div class="phase-chip-list" data-testid="phase-filter-chips">${chipBtns.join("")}</div>`;
    }

    this.phasePanelEl.innerHTML = `
      <div class="phase-controls-row">
        <div class="phase-controls-left">
          ${statusBadgeHtml}
          ${viterbiHtml}
        </div>
        <div class="phase-controls-right">
          ${selectHtml}
        </div>
      </div>
      ${barHtml}
      ${chipsHtml}
    `;

    // Bind events
    this.phasePanelEl
      .querySelector("#phase-set-label-btn")
      ?.addEventListener("click", () => {
        const input = this.playerTitleEl.querySelector<HTMLInputElement>("#player-proc-input");
        if (input) {
          input.focus();
          input.select();
        }
      });

    this.phasePanelEl
      .querySelector<HTMLSelectElement>("#phase-proc-select")
      ?.addEventListener("change", (ev) => {
        const val = (ev.target as HTMLSelectElement).value;
        if (val === "__off__") {
          this.phaseDetectSeq.set(
            videoCase.id,
            (this.phaseDetectSeq.get(videoCase.id) ?? 0) + 1,
          );
          st.enabled = false;
          st.filterPhaseKey = null;
          this.activeHitIdx = -1;
          this.renderPhasePanel();
          this.renderResults();
          this.syncHeatmap();
        } else if (val === "__auto__") {
          void this.runLocalPhaseDetection(videoCase);
        } else {
          void this.runLocalPhaseDetection(videoCase, val);
        }
      });

    this.phasePanelEl
      .querySelector("#phase-hide-demo-btn")
      ?.addEventListener("click", () => {
        st.enabled = false;
        st.filterPhaseKey = null;
        this.activeHitIdx = -1;
        this.renderPhasePanel();
        this.renderResults();
        this.syncHeatmap();
      });

    this.phasePanelEl
      .querySelector<HTMLInputElement>("#phase-viterbi-checkbox")
      ?.addEventListener("change", (ev) => {
        st.completeSurgeryMode = (ev.target as HTMLInputElement).checked;
        st.filterPhaseKey = null;
        this.activeHitIdx = -1;
        this.renderPhasePanel();
        this.renderResults();
        this.syncHeatmap();
      });

    this.phasePanelEl
      .querySelectorAll<HTMLButtonElement>(".phase-seg")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.chapterIdx);
          const ch = chapters[idx];
          if (ch) this.seekVideo(ch.startSec, false);
        });
      });

    this.phasePanelEl
      .querySelectorAll<HTMLButtonElement>(".phase-chip")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const key = btn.dataset.phaseKey || null;
          st.filterPhaseKey = st.filterPhaseKey === key ? null : key;
          this.activeHitIdx = -1;
          this.renderPhasePanel();
          this.renderResults();
          this.syncHeatmap();
        });
      });

    this.updateActivePhaseReadout();
  }

  private updateActivePhaseReadout(): void {
    const readout = this.phasePanelEl.querySelector<HTMLElement>("#phase-current-readout");
    if (!readout || !this.activeCaseId) return;
    const chapters = this.getActiveChapters(this.activeCaseId);
    if (chapters.length === 0) {
      readout.textContent = "";
      return;
    }
    const ch = findChapterAtTimestamp(chapters, this.videoEl.currentTime || 0);
    if (ch) {
      readout.innerHTML = `· <span class="phase-swatch" style="background:${escapeHtml(ch.color ?? "#0090d0")};"></span><span style="color: var(--text-primary);">${escapeHtml(ch.phaseLabel)}</span>`;
    } else {
      readout.textContent = "";
    }
  }

  // --- Privacy & AI Settings + Generated Synonym Pills ---

  private openPrivacyModal(): void {
    const configured = isRemoteApiConfigured();
    this.toggleLlmEl.disabled = !configured;
    this.toggleTelemetryEl.disabled = !configured;
    this.toggleLlmEl.checked = configured && this.privacySettings.llmExpansionEnabled;
    this.toggleTelemetryEl.checked = configured && this.privacySettings.telemetryEnabled;

    const optOutAllBtn =
      this.privacyModalEl.querySelector<HTMLButtonElement>("#opt-out-all-btn");
    if (optOutAllBtn) {
      optOutAllBtn.disabled = !configured;
    }

    if (!configured) {
      this.privacyApiNoticeEl.innerHTML = `
        <div class="notice-box warn">
          <strong>Remote Worker endpoint not configured in this build:</strong> Both AI query expansion and telemetry are inactive. All search runs 100% locally.
        </div>
      `;
    } else {
      this.privacyApiNoticeEl.innerHTML = "";
    }
    this.privacyModalEl.classList.remove("hidden");
  }

  private setPrivacySettings(next: PrivacySettings): void {
    this.privacySettings = next;
    this.toggleLlmEl.checked = next.llmExpansionEnabled;
    this.toggleTelemetryEl.checked = next.telemetryEnabled;
    savePrivacySettings(next);
    this.updatePrivacyDisclosureUI();
  }

  private updatePrivacyDisclosureUI(): void {
    const configured = isRemoteApiConfigured();
    const { llmExpansionEnabled, telemetryEnabled } = this.privacySettings;
    const remoteActive = configured && (llmExpansionEnabled || telemetryEnabled);

    this.privacyDisclosureBarEl.classList.toggle("disclosure-remote-active", remoteActive);
    this.privacyDisclosureBarEl.classList.toggle("disclosure-local-only", !remoteActive);

    let textHtml: string;
    let actionsHtml: string;

    if (!configured) {
      textHtml = `
        <span class="privacy-disclosure-main">
          <span class="local-only-badge" data-testid="local-only-badge"><span class="dot"></span> Local-only search</span>
          <span>No search text or video leaves your computer (remote API disabled in this environment).</span>
        </span>
      `;
      actionsHtml = `
        <span class="privacy-disclosure-actions">
          <button type="button" class="link-btn" id="inline-privacy-btn" data-testid="inline-privacy-btn">Settings</button>
        </span>
      `;
    } else if (remoteActive) {
      const summary =
        llmExpansionEnabled && telemetryEnabled
          ? "AI query expansion (Together AI ZDR) &amp; anonymous search telemetry are <strong>ON</strong>"
          : llmExpansionEnabled
            ? "AI query expansion (Together AI ZDR) is <strong>ON</strong> (telemetry OFF)"
            : "Anonymous search telemetry is <strong>ON</strong> (AI expansion OFF)";
      textHtml = `
        <span class="privacy-disclosure-main">
          <span class="no-phi-badge" data-testid="no-phi-badge">Do not enter PHI in search</span>
          <span>${summary} — video never leaves your computer.</span>
        </span>
      `;
      actionsHtml = `
        <span class="privacy-disclosure-actions">
          <button
            type="button"
            class="inline-opt-out-btn"
            id="inline-opt-out-btn"
            data-testid="inline-opt-out-btn"
            title="Immediately turn off AI query expansion and anonymous search telemetry"
          >Opt out (Local-only)</button>
          <button type="button" class="link-btn" id="inline-privacy-btn" data-testid="inline-privacy-btn">Settings</button>
        </span>
      `;
    } else {
      textHtml = `
        <span class="privacy-disclosure-main">
          <span class="local-only-badge" data-testid="local-only-badge"><span class="dot"></span> Opted out · Strict local-only</span>
          <span>Neither video nor search text leaves your computer.</span>
        </span>
      `;
      actionsHtml = `
        <span class="privacy-disclosure-actions">
          <button
            type="button"
            class="inline-opt-in-btn"
            id="inline-opt-in-btn"
            data-testid="inline-opt-in-btn"
            title="Re-enable AI query expansion and anonymous search telemetry"
          >Opt back in</button>
          <button type="button" class="link-btn" id="inline-privacy-btn" data-testid="inline-privacy-btn">Settings</button>
        </span>
      `;
    }

    this.privacyDisclosureBarEl.innerHTML = `${textHtml}${actionsHtml}`;

    this.privacyDisclosureBarEl
      .querySelector("#inline-opt-out-btn")
      ?.addEventListener("click", () => {
        this.setPrivacySettings({
          llmExpansionEnabled: false,
          telemetryEnabled: false,
        });
      });

    this.privacyDisclosureBarEl
      .querySelector("#inline-opt-in-btn")
      ?.addEventListener("click", () => {
        this.setPrivacySettings({
          llmExpansionEnabled: true,
          telemetryEnabled: true,
        });
      });

    this.privacyDisclosureBarEl
      .querySelector("#inline-privacy-btn")
      ?.addEventListener("click", () => this.openPrivacyModal());
  }

  private renderExpansionPills(): void {
    const res = this.currentResult;
    if (!res || !res.usedLlmExpansion || res.llmVariants.length === 0) {
      this.expansionRowEl.classList.add("hidden");
      this.expansionRowEl.innerHTML = "";
      return;
    }

    this.expansionRowEl.classList.remove("hidden");
    const pillsHtml = res.llmVariants
      .map((v) => `<span class="expansion-pill">${escapeHtml(v)}</span>`)
      .join("");
    this.expansionRowEl.innerHTML = `
      <span class="expansion-label">AI synonyms (30% weight · 70% your query):</span>
      <div class="expansion-pills">${pillsHtml}</div>
      <button type="button" class="link-btn" id="retry-exact-query-btn">Search exact phrase only</button>
    `;
    this.expansionRowEl
      .querySelector("#retry-exact-query-btn")
      ?.addEventListener("click", () => {
        void this.executeSearch(res.query, { skipLlmExpansion: true });
      });
  }

  // --- Cache Inspector ---

  private async openCacheModal(): Promise<void> {
    this.cacheModalEl.classList.remove("hidden");
    await this.refreshCacheModal();
  }

  private async refreshCacheModal(): Promise<void> {
    const items = await listCachedAssets();
    const totalBytes = items.reduce((acc, it) => acc + it.bytes, 0);
    this.cacheSummaryEl.textContent =
      items.length === 0
        ? "No assets cached yet."
        : `${items.length} cached file${items.length === 1 ? "" : "s"} · ${formatBytes(totalBytes)} total`;

    if (items.length === 0) {
      this.cacheListEl.innerHTML = `<div class="notice-box" style="color: var(--text-muted);">Models are downloaded lazily on first use and cached here for offline access.</div>`;
    } else {
      this.cacheListEl.innerHTML = items
        .map(
          (it) => `
          <div class="cache-row">
            <span>${escapeHtml(it.label)}</span>
            <span style="color: var(--accent);">${formatBytes(it.bytes)}</span>
          </div>
        `,
        )
        .join("");
    }
  }
}
