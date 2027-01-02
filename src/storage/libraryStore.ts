import type { StoredBinned3sSegment } from "../core/phaseTypes.ts";

/**
 * Persistent IndexedDB store for locally indexed surgical videos.
 * Stores raw 1536-d FP16 `chest` features (~11 MB/hr), 3-second binned FP16 features
 * (~3.7 MB/hr for instant procedure & phase detection), timestamps, segment IDs,
 * chunked 160x90 WebP sprite sheets, and optional FileSystemFileHandle references.
 */

export interface StoredSpriteChunk {
  blob: Blob;
  tileWidth: number;
  tileHeight: number;
  columns: number;
  rows: number;
  startFrameIdx: number;
  frameCount: number;
}

export interface StoredLocalVideo {
  id: string;
  fingerprint: string;
  title: string;
  procedure?: string;
  fileName: string;
  fileSize: number;
  lastModified: number;
  chestSha256: string;
  durationSec: number;
  width: number;
  height: number;
  codec: string;
  frameCount: number;
  droppedBlackFrames: number;
  timestampsSec: ArrayBuffer;
  segmentIds: ArrayBuffer;
  rawFeaturesFp16: ArrayBuffer;
  binned3s?: StoredBinned3sSegment[];
  spriteChunks: StoredSpriteChunk[];
  fileHandle?: FileSystemFileHandleLike;
  createdAt: number;
}

const DB_NAME = "surgical-video-search-db";
const DB_VERSION = 1;
const STORE_NAME = "local_videos";

export function makeFileFingerprint(
  file: Pick<File, "name" | "size" | "lastModified">,
  chestSha256: string,
): string {
  return `${file.name}::${file.size}::${file.lastModified}::${chestSha256}`;
}

export function titleFromFilename(fileName: string): string {
  return fileName.replace(/\.[^/.]+$/, "").replace(/[_-]+/g, " ").trim() || fileName;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is not available in this browser."));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex("fingerprint", "fingerprint", { unique: true });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB."));
  });
}

export async function listLocalVideoIds(): Promise<string[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.getAllKeys();
    req.onsuccess = () => {
      const keys = (req.result ?? []).map((k) => String(k));
      resolve(keys);
    };
    req.onerror = () => reject(req.error ?? new Error("Failed to read local video keys."));
    tx.oncomplete = () => db.close();
  });
}

export async function getLocalVideoById(id: string): Promise<StoredLocalVideo | null> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.get(id);
    req.onsuccess = () => resolve((req.result as StoredLocalVideo) ?? null);
    req.onerror = () => reject(req.error ?? new Error("Failed to read local video."));
    tx.oncomplete = () => db.close();
  });
}

export async function listLocalVideos(): Promise<StoredLocalVideo[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.getAll();
    req.onsuccess = () => {
      const items = (req.result as StoredLocalVideo[]) ?? [];
      items.sort((a, b) => b.createdAt - a.createdAt);
      resolve(items);
    };
    req.onerror = () => reject(req.error ?? new Error("Failed to read local videos."));
    tx.oncomplete = () => db.close();
  });
}

export async function getLocalVideoByFingerprint(
  fingerprint: string,
): Promise<StoredLocalVideo | null> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const index = store.index("fingerprint");
    const req = index.get(fingerprint);
    req.onsuccess = () => resolve((req.result as StoredLocalVideo) ?? null);
    req.onerror = () => reject(req.error ?? new Error("Failed to look up local video."));
    tx.oncomplete = () => db.close();
  });
}

export async function saveLocalVideo(record: StoredLocalVideo): Promise<void> {
  const db = await openDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(record);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error ?? new Error("Failed to save local video."));
    });
  } catch (err) {
    // Some browsers cannot structured-clone FileSystemFileHandle into IndexedDB; retry without it.
    if (record.fileHandle) {
      const { fileHandle: _ignored, ...withoutHandle } = record;
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, "readwrite");
        const store = tx.objectStore(STORE_NAME);
        const req = store.put(withoutHandle);
        req.onsuccess = () => resolve();
        req.onerror = () => reject(req.error ?? err);
      });
    } else {
      throw err;
    }
  } finally {
    db.close();
  }
}

export async function deleteLocalVideo(id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.delete(id);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error ?? new Error("Failed to delete local video."));
    tx.oncomplete = () => db.close();
  });
}

export async function updateLocalVideoProcedure(
  id: string,
  procedure: string | undefined,
): Promise<void> {
  const db = await openDb();
  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const getReq = store.get(id);
      getReq.onsuccess = () => {
        const rec = getReq.result as StoredLocalVideo | undefined;
        if (!rec) {
          resolve();
          return;
        }
        rec.procedure = procedure?.trim() || undefined;
        const putReq = store.put(rec);
        putReq.onsuccess = () => resolve();
        putReq.onerror = () =>
          reject(putReq.error ?? new Error("Failed to update local video procedure."));
      };
      getReq.onerror = () =>
        reject(getReq.error ?? new Error("Failed to read local video for update."));
    });
  } finally {
    db.close();
  }
}

export async function clearAllLocalVideos(): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.clear();
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error ?? new Error("Failed to clear local videos."));
    tx.oncomplete = () => db.close();
  });
}
