import type { GpuCapability } from "./ortLoader.ts";

export interface StoredDeviceBenchmark {
  measuredFps: number;
  samples: number;
  gpuName: string | null;
  updatedAt: number;
}

export interface IndexingTimeEstimate {
  lowSec: number;
  midSec: number;
  highSec: number;
  fpsEstimate: number;
  basis: "measured" | "gpu-tier";
  tierLabel: string;
}

const BENCHMARK_STORAGE_KEY = "svs_device_benchmark_v1";

/**
 * Curated common laparoscopic / robotic surgical procedures for the optional
 * procedure combo-box (users can select one or type any custom procedure).
 */
export const COMMON_PROCEDURES: readonly string[] = [
  "Hysterectomy",
  "Inguinal Hernia Repair",
  "Cholecystectomy",
  "Appendectomy",
  "Colectomy",
  "Low Anterior Resection",
  "Prostatectomy",
  "Partial Nephrectomy",
  "Nephrectomy",
  "Sleeve Gastrectomy",
  "Gastric Bypass",
  "Myomectomy",
  "Sacrocolpopexy",
  "Ventral Hernia Repair",
  "Nissen Fundoplication",
  "Liver Resection",
  "Lobectomy",
];

/**
 * Normalize a procedure display string into a slug for chip matching
 * (e.g. "Inguinal Hernia Repair" -> "inguinal_hernia").
 */
export function matchStarterProcedureKey(procedure: string): string {
  const lower = procedure.trim().toLowerCase();
  if (lower.includes("hysterectom")) return "hysterectomy";
  if (lower.includes("inguinal") || lower.includes("hernia")) return "inguinal_hernia";
  return lower.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "local_video";
}

export function loadDeviceBenchmark(): StoredDeviceBenchmark | null {
  try {
    const raw = localStorage.getItem(BENCHMARK_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredDeviceBenchmark>;
    if (typeof parsed.measuredFps === "number" && parsed.measuredFps > 0.5 && parsed.measuredFps < 500) {
      return {
        measuredFps: parsed.measuredFps,
        samples: typeof parsed.samples === "number" ? parsed.samples : 1,
        gpuName: typeof parsed.gpuName === "string" ? parsed.gpuName : null,
        updatedAt: typeof parsed.updatedAt === "number" ? parsed.updatedAt : Date.now(),
      };
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Record an observed end-to-end indexing rate (video seconds processed per wall second)
 * so subsequent pre-run time estimates calibrate automatically to this exact computer.
 */
export function recordDeviceBenchmark(fps: number, gpuName: string | null): void {
  if (!Number.isFinite(fps) || fps < 0.5 || fps > 500) return;
  try {
    const prev = loadDeviceBenchmark();
    const blended = prev ? prev.measuredFps * 0.4 + fps * 0.6 : fps;
    const next: StoredDeviceBenchmark = {
      measuredFps: Number(blended.toFixed(2)),
      samples: (prev?.samples ?? 0) + 1,
      gpuName,
      updatedAt: Date.now(),
    };
    localStorage.setItem(BENCHMARK_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors in private browsing
  }
}

interface GpuTierSpec {
  tierLabel: string;
  lowFps: number;
  midFps: number;
  highFps: number;
}

/**
 * Estimate end-to-end indexing throughput (1 fps video frames per wall-clock second)
 * anchored to real benchmark (~48 fps = ~1 min 15 sec per 1 hr video on Apple Silicon).
 * Because browsers restrict GPU strings for fingerprinting privacy (e.g., macOS Chrome
 * reports Apple Silicon without M1 vs M4 tier), estimates give an honest range until
 * the first video measures this specific computer's actual speed.
 */
function classifyGpuTier(gpuCap: GpuCapability): GpuTierSpec {
  const name = (gpuCap.gpuName ?? "").toLowerCase();

  if (name.includes("apple")) {
    return {
      tierLabel: "Apple Silicon GPU",
      lowFps: 32,
      midFps: 48,
      highFps: 60,
    };
  }
  if (name.includes("nvidia") || name.includes("geforce") || name.includes("rtx") || name.includes("quadro")) {
    return {
      tierLabel: "NVIDIA WebGPU",
      lowFps: 35,
      midFps: 52,
      highFps: 75,
    };
  }
  if (name.includes("amd") || name.includes("radeon")) {
    const integrated = name.includes("radeon(tm) graphics") || name.includes("vega");
    return integrated
      ? { tierLabel: "AMD Integrated GPU", lowFps: 14, midFps: 22, highFps: 32 }
      : { tierLabel: "AMD Radeon GPU", lowFps: 28, midFps: 42, highFps: 58 };
  }
  if (name.includes("intel") || name.includes("iris") || name.includes("uhd") || name.includes("arc")) {
    const arc = name.includes("arc");
    return arc
      ? { tierLabel: "Intel Arc GPU", lowFps: 24, midFps: 36, highFps: 48 }
      : { tierLabel: "Intel Integrated GPU", lowFps: 10, midFps: 16, highFps: 24 };
  }
  return {
    tierLabel: gpuCap.gpuName || "WebGPU Hardware",
    lowFps: 18,
    midFps: 36,
    highFps: 52,
  };
}

export function estimateIndexingTime(
  durationSec: number,
  gpuCap: GpuCapability,
): IndexingTimeEstimate {
  const dur = Math.max(1, durationSec);
  const saved = loadDeviceBenchmark();

  if (saved) {
    const midSec = dur / saved.measuredFps;
    return {
      lowSec: Math.max(1, midSec * 0.85),
      midSec: Math.max(1, midSec),
      highSec: Math.max(1, midSec * 1.15),
      fpsEstimate: saved.measuredFps,
      basis: "measured",
      tierLabel: `Measured on this device (~${Math.round(saved.measuredFps)} fps)`,
    };
  }

  const tier = classifyGpuTier(gpuCap);
  return {
    lowSec: Math.max(1, dur / tier.highFps),
    midSec: Math.max(1, dur / tier.midFps),
    highSec: Math.max(1, dur / tier.lowFps),
    fpsEstimate: tier.midFps,
    basis: "gpu-tier",
    tierLabel: tier.tierLabel,
  };
}

/** Format a duration in seconds as concise human text (e.g. "1 min 15 sec", "45 sec"). */
export function formatHumanDuration(seconds: number): string {
  const s = Math.max(1, Math.round(seconds));
  if (s < 60) return `${s} sec`;
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  if (mins >= 60) {
    const hrs = Math.floor(mins / 60);
    const remMins = mins % 60;
    return remMins > 0 ? `${hrs} hr ${remMins} min` : `${hrs} hr`;
  }
  return rem > 0 ? `${mins} min ${rem} sec` : `${mins} min`;
}

export function formatEstimateRange(est: IndexingTimeEstimate): string {
  if (est.basis === "measured") {
    return `~${formatHumanDuration(est.midSec)}`;
  }
  const lo = Math.round(est.lowSec);
  const hi = Math.round(est.highSec);
  if (hi - lo <= 8 || hi < 20) {
    return `~${formatHumanDuration(est.midSec)}`;
  }
  if (hi < 60) {
    return `~${lo}–${hi} sec`;
  }
  const loMin = (est.lowSec / 60).toFixed(1).replace(/\.0$/, "");
  const hiMin = (est.highSec / 60).toFixed(1).replace(/\.0$/, "");
  return loMin === hiMin ? `~${loMin} min` : `~${loMin}–${hiMin} min`;
}

/**
 * Quickly read a local video file's duration using HTML5 metadata probing (~30-80 ms,
 * zero frame decoding) so we can display pre-indexing time estimates before starting.
 */
export function probeVideoDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const video = document.createElement("video");
    video.preload = "metadata";
    video.muted = true;

    let done = false;
    const finish = (val: number | null) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(url);
      resolve(val);
    };

    const timer = window.setTimeout(() => finish(null), 4000);
    video.addEventListener(
      "loadedmetadata",
      () => {
        const d = video.duration;
        finish(Number.isFinite(d) && d > 0 ? d : null);
      },
      { once: true },
    );
    video.addEventListener("error", () => finish(null), { once: true });
    video.src = url;
  });
}
