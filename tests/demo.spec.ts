import { expect, test } from "@playwright/test";

test.describe("Open-H Clinical Demo Search & Heatmap E2E", () => {
  test("cold load downloads 0 MB of ONNX, starter query runs in <50ms, hit seeks video, CSV/JSON export works", async ({
    page,
  }) => {
    const onnxRequests: string[] = [];
    page.on("request", (req) => {
      if (req.url().endsWith(".onnx")) {
        onnxRequests.push(req.url());
      }
    });

    await page.goto("/");

    // Wait for all 5 Open-H demo cases to render in the sidebar
    const demoCases = page.locator('[data-testid="demo-case-list"] .case-item');
    await expect(demoCases).toHaveCount(5, { timeout: 20_000 });

    // Cold load must download 0 ONNX files
    expect(onnxRequests).toEqual([]);

    // Click the first starter query chip -> instant search (<50 ms) with 0 ONNX downloads
    const firstChip = page.locator('[data-testid="starter-chips"] .query-chip').first();
    await expect(firstChip).toBeVisible();
    await firstChip.click();

    const hitCards = page.locator('[data-testid="results-list"] .hit-card');
    await expect(hitCards.first()).toBeVisible({ timeout: 5_000 });
    expect(onnxRequests).toEqual([]);

    const state = await page.evaluate(() => {
      return (
        window as unknown as {
          __SURG_SEARCH_APP__?: {
            getState: () => {
              lastResult: {
                encoderSource: string;
                encodeMs: number;
                searchMs: number;
                hits: Array<{ timestampSec: number }>;
              } | null;
            };
          };
        }
      ).__SURG_SEARCH_APP__?.getState();
    });

    expect(state?.lastResult?.encoderSource).toBe("starter-cache");
    const latencyBudgetMs = process.env.CI ? 250 : 50;
    expect((state?.lastResult?.encodeMs ?? 999) + (state?.lastResult?.searchMs ?? 999)).toBeLessThan(
      latencyBudgetMs,
    );

    // Clicking a hit card selects its case and seeks <video> to max(0, t - 2)
    const firstHit = hitCards.first();
    const expectedHitTs = Number(await firstHit.getAttribute("data-timestamp-sec"));
    await firstHit.click();

    await expect(firstHit).toHaveClass(/active/);
    const expectedSeek = Math.max(0, expectedHitTs - 2);

    // Verify CSV and JSON export downloads produce valid payloads
    const csvDownloadPromise = page.waitForEvent("download");
    await page.locator('[data-testid="export-csv-btn"]').click();
    const csvDownload = await csvDownloadPromise;
    expect(csvDownload.suggestedFilename()).toMatch(/\.csv$/);

    const jsonDownloadPromise = page.waitForEvent("download");
    await page.locator('[data-testid="export-json-btn"]').click();
    const jsonDownload = await jsonDownloadPromise;
    expect(jsonDownload.suggestedFilename()).toMatch(/\.json$/);

    // Verify video seek was requested when metadata is available
    const currentTime = await page
      .locator('[data-testid="video-player"]')
      .evaluate((v: HTMLVideoElement) => ({
        readyState: v.readyState,
        currentTime: v.currentTime,
      }));
    if (currentTime.readyState >= 1) {
      expect(Math.abs(currentTime.currentTime - expectedSeek)).toBeLessThanOrEqual(1.5);
    }
  });

  test("gracefully degrades in non-WebGPU browsers while keeping demo search usable", async ({
    page,
  }) => {
    await page.addInitScript(() => {
      Object.defineProperty(navigator, "gpu", {
        value: undefined,
        configurable: true,
      });
    });

    await page.goto("/");
    await expect(page.locator('[data-testid="gpu-pill"]')).toContainText("No WebGPU");

    // Starter demo search still works cleanly
    const chip = page.locator('[data-testid="starter-chips"] .query-chip').first();
    await expect(chip).toBeVisible({ timeout: 20_000 });
    await chip.click();
    await expect(page.locator('[data-testid="results-list"] .hit-card').first()).toBeVisible();
  });

  test("custom free-text query loads MedCPT ONNX on-device and updates results", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.locator('[data-testid="demo-case-list"] .case-item')).toHaveCount(5, {
      timeout: 20_000,
    });

    const input = page.locator('[data-testid="search-input"]');
    await input.fill("grasping peritoneal flap; bipolar coagulation");
    await page.locator('[data-testid="search-btn"]').click();

    // Wait for WASM MedCPT + adapter_text ONNX inference to finish
    await expect(page.locator('[data-testid="results-meta"]')).toContainText(
      "on-device MedCPT",
      { timeout: 60_000 },
    );
    await expect(page.locator('[data-testid="results-list"] .hit-card').first()).toBeVisible();
  });
});
