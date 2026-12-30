import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const __dirname = dirname(fileURLToPath(import.meta.url));

const SAMPLE_CLIP_PATH = resolve(__dirname, "fixtures/sample_clip.mp4");
const SAMPLE_PARITY = JSON.parse(
  readFileSync(resolve(__dirname, "fixtures/sample_clip_parity.json"), "utf8"),
) as {
  frameCount: number;
  timestampsSec: number[];
  queryResults: Record<
    string,
    {
      top5Rows: number[];
      top5TimestampsSec: number[];
      top5Scores: number[];
      top5Confidences: number[];
    }
  >;
};

test.describe("WebGPU Local Video Indexing E2E Parity", () => {
  test("indexes sample_clip.mp4 on-device via WebGPU and matches Python top-5 hits", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.locator('[data-testid="demo-case-list"] .case-item')).toHaveCount(5, {
      timeout: 20_000,
    });

    // Skip gracefully if the CI/test GPU lacks WebGPU shader-f16
    const gpuCap = await page.evaluate(() => {
      return (
        window as unknown as {
          __SURG_SEARCH_APP__?: {
            getState: () => { gpuCap: { supported: boolean; shaderF16: boolean } };
          };
        }
      ).__SURG_SEARCH_APP__?.getState().gpuCap;
    });

    test.skip(
      !gpuCap?.supported || !gpuCap?.shaderF16,
      "Skipping WebGPU local indexing test: browser/GPU lacks WebGPU shader-f16.",
    );

    // Feed local sample_clip.mp4 into hidden file input (never uploaded)
    const uploadedRequests: string[] = [];
    page.on("request", (req) => {
      if (req.method() !== "GET" && req.method() !== "HEAD") {
        uploadedRequests.push(`${req.method()} ${req.url()}`);
      }
    });

    await page.locator('[data-testid="index-file-input"]').setInputFiles(SAMPLE_CLIP_PATH);
    await page.locator('[data-testid="start-indexing-btn"]').click();

    // Wait for local video to appear in "My Local Videos"
    const localItem = page.locator('[data-testid="local-case-list"] .case-item').first();
    await expect(localItem).toBeVisible({ timeout: 90_000 });
    expect(uploadedRequests).toEqual([]);

    // Switch scope to Current Case (the newly indexed local clip)
    await page.locator("#scope-current-btn").click();

    // Run a starter query from sample_clip_parity.json and check top-5 overlap
    const testQuery = "suturing the vaginal cuff";
    const expectedTs = new Set(SAMPLE_PARITY.queryResults[testQuery].top5TimestampsSec);

    await page.locator('[data-testid="search-input"]').fill(testQuery);
    await page.locator('[data-testid="search-btn"]').click();

    await expect(page.locator('[data-testid="results-list"] .hit-card').first()).toBeVisible({
      timeout: 15_000,
    });

    const actualTop5 = await page.evaluate(() => {
      const state = (
        window as unknown as {
          __SURG_SEARCH_APP__?: {
            getState: () => {
              lastResult: { hits: Array<{ timestampSec: number }> } | null;
            };
          };
        }
      ).__SURG_SEARCH_APP__?.getState();
      return (state?.lastResult?.hits ?? []).slice(0, 5).map((h) => h.timestampSec);
    });

    const overlap = actualTop5.filter((t) => expectedTs.has(t)).length;
    expect(overlap).toBeGreaterThanOrEqual(4);
  });
});
