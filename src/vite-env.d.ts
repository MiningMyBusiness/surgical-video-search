/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_ASSET_BASE_URL: string;
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

interface GPUAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

interface GPUAdapterLike {
  readonly features: ReadonlySet<string>;
  readonly info?: GPUAdapterInfoLike;
}

interface GPULike {
  requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<GPUAdapterLike | null>;
}

interface Navigator {
  readonly gpu?: GPULike;
}

interface FileSystemFileHandleLike {
  name: string;
  kind: "file";
  getFile(): Promise<File>;
  queryPermission?(desc?: { mode?: "read" | "readwrite" }): Promise<"granted" | "denied" | "prompt">;
  requestPermission?(desc?: { mode?: "read" | "readwrite" }): Promise<"granted" | "denied" | "prompt">;
}

interface Window {
  showOpenFilePicker?(options?: {
    multiple?: boolean;
    types?: Array<{ description?: string; accept: Record<string, string[]> }>;
  }): Promise<FileSystemFileHandleLike[]>;
}
