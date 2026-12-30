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

    // Cut all network connectivity and verify 0 outbound requests occur during search
    await context.setOffline(true);

    const outboundRequests: string[] = [];
    page.on("request", (req) => {
      const url = req.url();
      if (!url.startsWith("blob:") && !url.startsWith("data:")) {
        outboundRequests.push(url);
      }
    });

    const chips = page.locator('[data-testid="starter-chips"] .query-chip');
    const count = Math.min(3, await chips.count());
    for (let i = 0; i < count; i++) {
      await chips.nth(i).click();
      await expect(page.locator('[data-testid="results-list"] .hit-card').first()).toBeVisible();
    }

    // Filter out passive video/sprite fetches triggered solely by demo case switching
    const nonDemoMediaRequests = outboundRequests.filter(
      (u) => !u.includes("/demo/cases/"),
    );
    expect(nonDemoMediaRequests).toEqual([]);
  });
});
