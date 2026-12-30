import { formatTimestamp } from "../core/export.ts";
import type { CaseTimelineScores, SearchHit, VideoCase } from "../core/types.ts";
import { applySpriteStyle } from "./sprite.ts";

/** Map calibrated confidence [0..1] to SKA Labs duotone Ink -> SKA Blue -> SKA Lime color scale. */
function confidenceColor(c: number, alpha = 1): string {
  const v = Math.max(0, Math.min(1, c));
  let r: number;
  let g: number;
  let b: number;
  if (v < 0.45) {
    // Ink 700 (#003a52) -> SKA Blue (#0090d0)
    const t = v / 0.45;
    r = 0;
    g = Math.round(58 + (144 - 58) * t);
    b = Math.round(82 + (208 - 82) * t);
  } else if (v < 0.8) {
    // SKA Blue (#0090d0) -> SKA Lime (#c9e74a)
    const t = (v - 0.45) / 0.35;
    r = Math.round(0 + (201 - 0) * t);
    g = Math.round(144 + (231 - 144) * t);
    b = Math.round(208 + (74 - 208) * t);
  } else {
    // SKA Lime (#c9e74a) -> Bright Lime (#e4fa82)
    const t = (v - 0.8) / 0.2;
    r = Math.round(201 + (228 - 201) * t);
    g = Math.round(231 + (250 - 231) * t);
    b = Math.round(74 + (130 - 74) * t);
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export class TimelineHeatmap {
  private readonly wrap: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly tooltip: HTMLElement;
  private readonly tooltipThumb: HTMLElement;
  private readonly tooltipTime: HTMLElement;
  private readonly tooltipConf: HTMLElement;
  private readonly onSeek: (sec: number) => void;

  private activeCase: VideoCase | null = null;
  private timeline: CaseTimelineScores | null = null;
  private caseHits: SearchHit[] = [];
  private currentTimeSec = 0;
  private hoverSec: number | null = null;
  private isDragging = false;
  private resizeObserver: ResizeObserver;

  constructor(
    wrap: HTMLElement,
    canvas: HTMLCanvasElement,
    tooltip: HTMLElement,
    onSeek: (sec: number) => void,
  ) {
    this.wrap = wrap;
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.tooltipThumb = tooltip.querySelector<HTMLElement>(".tooltip-thumb")!;
    this.tooltipTime = tooltip.querySelector<HTMLElement>(".tooltip-time")!;
    this.tooltipConf = tooltip.querySelector<HTMLElement>(".tooltip-conf")!;
    this.onSeek = onSeek;

    this.resizeObserver = new ResizeObserver(() => this.render());
    this.resizeObserver.observe(this.wrap);

    this.bindPointerEvents();
  }

  setData(
    videoCase: VideoCase | null,
    timeline: CaseTimelineScores | null,
    hits: readonly SearchHit[],
  ): void {
    this.activeCase = videoCase;
    this.timeline = timeline;
    this.caseHits = videoCase
      ? hits.filter((h) => h.caseId === videoCase.id)
      : [];
    this.render();
  }

  setCurrentTime(sec: number): void {
    this.currentTimeSec = Math.max(0, sec);
    this.render();
  }

  private secFromClientX(clientX: number): number {
    if (!this.activeCase || this.activeCase.durationSec <= 0) return 0;
    const rect = this.canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return frac * this.activeCase.durationSec;
  }

  private nearestFrameIndex(sec: number): number {
    const c = this.activeCase;
    if (!c || c.frameCount === 0) return -1;
    // Binary search on sorted timestampsSec
    const ts = c.timestampsSec;
    let lo = 0;
    let hi = c.frameCount - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] < sec) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(ts[lo - 1] - sec) < Math.abs(ts[lo] - sec)) {
      return lo - 1;
    }
    return lo;
  }

  private updateHover(clientX: number): void {
    const c = this.activeCase;
    if (!c || c.durationSec <= 0) {
      this.tooltip.classList.add("hidden");
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    const relX = Math.max(0, Math.min(rect.width, clientX - rect.left));
    const sec = (relX / Math.max(1, rect.width)) * c.durationSec;
    this.hoverSec = sec;

    const frameIdx = this.nearestFrameIndex(sec);
    if (frameIdx >= 0) {
      applySpriteStyle(this.tooltipThumb, c, frameIdx);
      const conf = this.timeline ? this.timeline.confidences[frameIdx] : null;
      this.tooltipTime.textContent = formatTimestamp(c.timestampsSec[frameIdx]);
      this.tooltipConf.textContent =
        conf !== null ? `${Math.round(conf * 100)}% match` : "No query";
    } else {
      this.tooltipTime.textContent = formatTimestamp(sec);
      this.tooltipConf.textContent = "";
    }

    const clampedLeft = Math.max(90, Math.min(rect.width - 90, relX));
    this.tooltip.style.left = `${clampedLeft}px`;
    this.tooltip.classList.remove("hidden");
    this.render();
  }

  private bindPointerEvents(): void {
    this.wrap.addEventListener("pointerdown", (e) => {
      if (!this.activeCase) return;
      this.isDragging = true;
      this.wrap.setPointerCapture(e.pointerId);
      const sec = this.secFromClientX(e.clientX);
      this.onSeek(sec);
      this.updateHover(e.clientX);
    });

    this.wrap.addEventListener("pointermove", (e) => {
      if (!this.activeCase) return;
      this.updateHover(e.clientX);
      if (this.isDragging) {
        this.onSeek(this.secFromClientX(e.clientX));
      }
    });

    this.wrap.addEventListener("pointerup", (e) => {
      if (this.isDragging) {
        this.isDragging = false;
        this.wrap.releasePointerCapture(e.pointerId);
      }
    });

    this.wrap.addEventListener("pointerleave", () => {
      this.isDragging = false;
      this.hoverSec = null;
      this.tooltip.classList.add("hidden");
      this.render();
    });
  }

  render(): void {
    const rect = this.wrap.getBoundingClientRect();
    const cssW = Math.max(100, Math.floor(rect.width));
    const cssH = Math.max(50, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;

    if (this.canvas.width !== cssW * dpr || this.canvas.height !== cssH * dpr) {
      this.canvas.width = cssW * dpr;
      this.canvas.height = cssH * dpr;
    }

    const ctx = this.canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    // Subtle horizontal grid lines (25%, 50%, 75%)
    ctx.strokeStyle = "rgba(148, 175, 212, 0.08)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = Math.round(cssH * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cssW, y);
      ctx.stroke();
    }

    const c = this.activeCase;
    if (!c || c.durationSec <= 0) {
      ctx.restore();
      return;
    }

    const dur = c.durationSec;

    // 1. Draw episode cut boundary ticks where segmentIds change
    ctx.save();
    ctx.strokeStyle = "rgba(148, 175, 212, 0.28)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    for (let i = 1; i < c.frameCount; i++) {
      if (c.segmentIds[i] !== c.segmentIds[i - 1]) {
        const x = Math.round((c.timestampsSec[i] / dur) * cssW) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, cssH);
        ctx.stroke();
      }
    }
    ctx.restore();

    // 2. Draw calibrated confidence thermal bars & curve
    if (this.timeline && this.timeline.confidences.length > 0) {
      const { timestampsSec, confidences } = this.timeline;
      const n = confidences.length;
      const padTop = 14;
      const plotH = cssH - padTop - 4;
      const barW = Math.max(1.5, cssW / Math.max(1, dur));

      // Vertical thermal bars (fast, crisp across 700-3600 frames)
      for (let i = 0; i < n; i++) {
        const conf = confidences[i];
        const x = (timestampsSec[i] / dur) * cssW;
        const h = Math.max(2, conf * plotH);
        ctx.fillStyle = confidenceColor(conf, 0.72);
        ctx.fillRect(x, cssH - h - 2, Math.ceil(barW), h);
      }

      // Bright top ridge line for readability
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = (timestampsSec[i] / dur) * cssW;
        const y = cssH - 2 - confidences[i] * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "rgba(237, 242, 247, 0.55)";
      ctx.lineWidth = 1.25;
      ctx.stroke();
    } else {
      ctx.fillStyle = "rgba(159, 176, 199, 0.55)";
      ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Select a clinical query or type a phrase to view match confidence across the surgery",
        cssW / 2,
        cssH / 2 + 4,
      );
    }

    // 3. Draw top hit pins along the top edge
    for (const hit of this.caseHits) {
      const x = (hit.timestampSec / dur) * cssW;
      ctx.fillStyle = hit.rank <= 3 ? "#c9e74a" : "#00a0e8";
      ctx.beginPath();
      ctx.moveTo(x, 11);
      ctx.lineTo(x - 4.5, 3);
      ctx.lineTo(x + 4.5, 3);
      ctx.closePath();
      ctx.fill();
    }

    // 4. Hover cursor line
    if (this.hoverSec !== null) {
      const hx = Math.round((this.hoverSec / dur) * cssW) + 0.5;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, cssH);
      ctx.stroke();
    }

    // 5. Active playback playhead
    const px = Math.max(1, Math.min(cssW - 1, (this.currentTimeSec / dur) * cssW));
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(px, 5, 3.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  destroy(): void {
    this.resizeObserver.disconnect();
  }
}
