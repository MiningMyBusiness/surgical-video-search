/**
 * User-controlled privacy preferences for optional text-only remote features
 * (Together AI ZDR query expansion & anonymous search telemetry).
 * Video files, frames, thumbnails, and local filenames NEVER leave the browser
 * regardless of these settings.
 */

export interface PrivacySettings {
  llmExpansionEnabled: boolean;
  telemetryEnabled: boolean;
}

const STORAGE_KEY = "svs_privacy_settings_v1";

const DEFAULT_SETTINGS: PrivacySettings = {
  llmExpansionEnabled: true,
  telemetryEnabled: true,
};

export function getApiBaseUrl(): string {
  const raw = import.meta.env.VITE_API_BASE_URL ?? "";
  return raw.trim().replace(/\/+$/, "");
}

export function isRemoteApiConfigured(): boolean {
  return getApiBaseUrl().length > 0;
}

export function loadPrivacySettings(): PrivacySettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<PrivacySettings>;
    return {
      llmExpansionEnabled:
        typeof parsed.llmExpansionEnabled === "boolean"
          ? parsed.llmExpansionEnabled
          : DEFAULT_SETTINGS.llmExpansionEnabled,
      telemetryEnabled:
        typeof parsed.telemetryEnabled === "boolean"
          ? parsed.telemetryEnabled
          : DEFAULT_SETTINGS.telemetryEnabled,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function savePrivacySettings(next: PrivacySettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Private browsing or storage blocked — keep in-memory only
  }
}
