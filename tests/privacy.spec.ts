import { expect, test } from "@playwright/test";

test.describe("Zero-Upload Privacy & Offline Audit", () => {
  test("executes starter queries offline with 0 outbound network requests after asset warm-up", async ({
    page,
    context,
  }) => {
    await page.goto("/");
    await expect(page.locator('[data-testid="demo-case-list"] .case-item')).toHaveCount(5, {
      timeout: 20_000,
    });

    // If a reused dev server has VITE_API_BASE_URL configured, click the inline Opt-Out button first
    const inlineOptOut = page.locator('[data-testid="inline-opt-out-btn"]');
    if (await inlineOptOut.isVisible()) {
      await inlineOptOut.click();
      await expect(page.locator('[data-testid="local-only-badge"]')).toBeVisible();
    }

    // Cut all network connectivity and verify 0 outbound requests occur during search
    await context.setOffline(true);

    const outboundRequests: Array<{ url: string; resourceType: string }> = [];
    page.on("request", (req) => {
      const url = req.url();
      if (!url.startsWith("blob:") && !url.startsWith("data:")) {
        outboundRequests.push({ url, resourceType: req.resourceType() });
      }
    });

    const chips = page.locator('[data-testid="starter-chips"] .query-chip');
    const count = Math.min(3, await chips.count());
    for (let i = 0; i < count; i++) {
      await chips.nth(i).click();
      await expect(page.locator('[data-testid="results-list"] .hit-card').first()).toBeVisible();
    }

    // Filter out passive video/sprite media fetches (including HF CDN redirects) triggered solely by demo case switching
    const nonDemoMediaRequests = outboundRequests
      .filter(({ url, resourceType }) => {
        const isPassiveMedia = resourceType === "media" || resourceType === "image";
        const isDemoHost =
          url.includes("/demo/cases/") ||
          url.includes(".hf.co/") ||
          url.includes("huggingface.co/");
        return !(isPassiveMedia && isDemoHost);
      })
      .map((r) => `${r.resourceType}: ${r.url}`);
    expect(nonDemoMediaRequests).toEqual([]);
  });

  test("surfaces privacy disclosure bar beside search input and persists strict local-only opt-out", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.locator('[data-testid="demo-case-list"] .case-item')).toHaveCount(5, {
      timeout: 20_000,
    });

    const disclosureBar = page.locator('[data-testid="privacy-disclosure-bar"]');
    await expect(disclosureBar).toBeVisible();

    const inlineOptOut = page.locator('[data-testid="inline-opt-out-btn"]');
    if (await inlineOptOut.isVisible()) {
      await inlineOptOut.click();
      await expect(page.locator('[data-testid="local-only-badge"]')).toBeVisible();
      const storedAfterOut = await page.evaluate(() =>
        JSON.parse(localStorage.getItem("svs_privacy_settings_v1") ?? "null"),
      );
      expect(storedAfterOut).toEqual({
        llmExpansionEnabled: false,
        telemetryEnabled: false,
      });

      // Verify one-click opt-back-in also updates UI & storage immediately
      await page.locator('[data-testid="inline-opt-in-btn"]').click();
      await expect(page.locator('[data-testid="inline-opt-out-btn"]')).toBeVisible();
      const storedAfterIn = await page.evaluate(() =>
        JSON.parse(localStorage.getItem("svs_privacy_settings_v1") ?? "null"),
      );
      expect(storedAfterIn).toEqual({
        llmExpansionEnabled: true,
        telemetryEnabled: true,
      });
    } else {
      await expect(page.locator('[data-testid="local-only-badge"]')).toBeVisible();
      await page.locator('[data-testid="inline-privacy-btn"]').click();
      await expect(page.locator('[data-testid="privacy-modal"]')).toBeVisible();
      // When remote API is unconfigured, modal toggles must accurately reflect disabled/unchecked state
      await expect(page.locator('[data-testid="toggle-llm-expansion"]')).toBeDisabled();
      await expect(page.locator('[data-testid="toggle-llm-expansion"]')).not.toBeChecked();
      await expect(page.locator('[data-testid="toggle-telemetry"]')).toBeDisabled();
      await expect(page.locator('[data-testid="toggle-telemetry"]')).not.toBeChecked();
      await page.locator("#save-privacy-done-btn").click();
    }
  });
});
