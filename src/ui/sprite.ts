import type { VideoCase } from "../core/types.ts";

export interface SpriteTileStyle {
  backgroundImage: string;
  backgroundSize: string;
  backgroundPosition: string;
}

/**
 * Compute responsive percentage-based CSS background positioning to display frame
 * `localFrameIdx` from either a Demo single sprite sheet or a Local chunked sprite sheet.
 * Scales smoothly to any container size with zero extra HTTP requests.
 */
export function getSpriteTileStyle(
  videoCase: VideoCase,
  localFrameIdx: number,
): SpriteTileStyle | null {
  if (localFrameIdx < 0 || localFrameIdx >= videoCase.frameCount) {
    return null;
  }

  if (videoCase.demoSprite) {
    const { url, columns, rows } = videoCase.demoSprite;
    const col = localFrameIdx % columns;
    const row = Math.floor(localFrameIdx / columns);
    const xPct = columns > 1 ? (col / (columns - 1)) * 100 : 0;
    const yPct = rows > 1 ? (row / (rows - 1)) * 100 : 0;
    return {
      backgroundImage: `url("${url}")`,
      backgroundSize: `${columns * 100}% ${rows * 100}%`,
      backgroundPosition: `${xPct}% ${yPct}%`,
    };
  }

  if (videoCase.localSprites && videoCase.localSprites.length > 0) {
    const chunk = videoCase.localSprites.find(
      (c) =>
        localFrameIdx >= c.startFrameIdx &&
        localFrameIdx < c.startFrameIdx + c.frameCount,
    );
    if (!chunk) return null;
    const relIdx = localFrameIdx - chunk.startFrameIdx;
    const col = relIdx % chunk.columns;
    const row = Math.floor(relIdx / chunk.columns);
    const xPct = chunk.columns > 1 ? (col / (chunk.columns - 1)) * 100 : 0;
    const yPct = chunk.rows > 1 ? (row / (chunk.rows - 1)) * 100 : 0;
    return {
      backgroundImage: `url("${chunk.objectUrl}")`,
      backgroundSize: `${chunk.columns * 100}% ${chunk.rows * 100}%`,
      backgroundPosition: `${xPct}% ${yPct}%`,
    };
  }

  return null;
}

export function applySpriteStyle(
  el: HTMLElement,
  videoCase: VideoCase,
  localFrameIdx: number,
): void {
  const style = getSpriteTileStyle(videoCase, localFrameIdx);
  if (!style) {
    el.style.backgroundImage = "none";
    return;
  }
  el.style.backgroundImage = style.backgroundImage;
  el.style.backgroundSize = style.backgroundSize;
  el.style.backgroundPosition = style.backgroundPosition;
}
