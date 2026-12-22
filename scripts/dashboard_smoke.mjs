#!/usr/bin/env node
/**
 * Real-browser Playwright Chromium smoke check for the bundled read-only
 * AlphaKiln dashboard (`tools/dashboard/static/`).
 *
 * Usage:
 *   DASHBOARD_URL=http://127.0.0.1:18765 node scripts/dashboard_smoke.mjs
 */
import { createRequire } from "node:module";
import path from "node:path";

function loadPlaywright() {
  const roots = [process.env.PLAYWRIGHT_DIR, process.env.NODE_PATH, process.cwd()].filter(Boolean);
  for (const root of roots) {
    for (const dir of root.split(path.delimiter).filter(Boolean)) {
      try {
        return createRequire(path.join(path.resolve(dir), "package.json"))("playwright");
      } catch {
        // Fall through to the next candidate resolution root.
      }
    }
  }
  return createRequire(import.meta.url)("playwright");
}

function assert(condition, message) {
  if (!condition) {
    throw new Error(`Dashboard smoke assertion failed: ${message}`);
  }
}

async function main() {
  const baseUrl = (process.env.DASHBOARD_URL || "http://127.0.0.1:18765").replace(/\/+$/, "");
  const factorSpaceResp = await fetch(`${baseUrl}/api/factor-space`);
  assert(factorSpaceResp.ok, `/api/factor-space returned HTTP ${factorSpaceResp.status}`);
  const factorSpace = await factorSpaceResp.json();
  assert(Array.isArray(factorSpace.factors) && factorSpace.factors.length > 0, "expected >= 1 demo factor");
  const expectedFactor = factorSpace.factors[0].display_name || factorSpace.factors[0].factor_id;
  assert(typeof expectedFactor === "string" && expectedFactor.length > 0, "missing demo factor name");

  const { chromium } = loadPlaywright();
  const launchOptions = {
    headless: true,
    ...(process.env.PLAYWRIGHT_EXECUTABLE_PATH
      ? { executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH }
      : {}),
  };
  const browser = await chromium.launch(launchOptions);
  const pageErrors = [];
  const consoleErrors = [];
  const apiErrors = [];

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();
    page.setDefaultTimeout(15000);

    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("response", (res) => {
      if (res.url().includes("/api/") && res.status() >= 400) {
        apiErrors.push(`${res.status()} ${res.url()}`);
      }
    });

    // 1. Open dashboard home page and verify Factor Space renders demo factor row.
    const navResp = await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });
    assert(navResp && navResp.ok(), `homepage returned HTTP ${navResp ? navResp.status() : "null"}`);
    await page.getByRole("button", { name: "Factor Space", exact: true }).waitFor({ state: "visible" });
    const tableSection = page.locator("section", {
      has: page.getByRole("heading", { name: "Factor Screening Table" }),
    });
    const factorRow = tableSection
      .locator("div.grid", { hasText: expectedFactor })
      .filter({ has: page.locator('button[title="Open Tear Sheet"]') })
      .first();
    await factorRow.waitFor({ state: "visible" });

    // 2. Open TearSheet view for the demo factor and verify KPIs & chart containers render.
    await factorRow.locator('button[title="Open Tear Sheet"]').click();
    await page.getByRole("heading", { name: /Quantile Monotonicity/i }).waitFor({ state: "visible" });
    await page.getByText("Rank IC").first().waitFor({ state: "visible" });
    await page.waitForFunction(() => {
      const canvases = Array.from(document.querySelectorAll("canvas"));
      return canvases.some((canvas) => {
        const rect = canvas.getBoundingClientRect();
        return rect.width > 50 && rect.height > 50;
      });
    });
    const canvasCount = await page.evaluate(
      () => Array.from(document.querySelectorAll("canvas")).filter((c) => c.getBoundingClientRect().width > 50).length,
    );
    assert(canvasCount >= 1, `expected >= 1 rendered chart canvas, got ${canvasCount}`);

    // 3. Toggle EN <-> ZH language switcher and verify translated UI labels render cleanly.
    const langList = page.locator('[role="tablist"][aria-label="Language"], [role="tablist"][aria-label="语言切换"]');
    const zhTab = langList.getByRole("tab", { name: "中文" });
    await zhTab.click();
    assert((await zhTab.getAttribute("aria-selected")) === "true", "ZH tab did not become selected");
    await page.getByRole("button", { name: "因子空间", exact: true }).waitFor({ state: "visible" });
    await page.getByRole("button", { name: "因子详情", exact: true }).waitFor({ state: "visible" });

    const enTab = langList.getByRole("tab", { name: "EN" });
    await enTab.click();
    assert((await enTab.getAttribute("aria-selected")) === "true", "EN tab did not become selected");
    await page.getByRole("button", { name: "Factor Space", exact: true }).waitFor({ state: "visible" });
    await page.getByRole("button", { name: "Tear Sheet", exact: true }).waitFor({ state: "visible" });

    assert(pageErrors.length === 0, `pageerror(s): ${pageErrors.join(" | ")}`);
    assert(consoleErrors.length === 0, `console.error(s): ${consoleErrors.join(" | ")}`);
    assert(apiErrors.length === 0, `API error(s): ${apiErrors.join(" | ")}`);

    console.log(
      JSON.stringify({
        ok: true,
        url: baseUrl,
        factor: expectedFactor,
        canvas_count: canvasCount,
        languages_verified: ["zh", "en"],
        page_errors: 0,
        console_errors: 0,
      }),
    );
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack || err.message : String(err));
  process.exit(1);
});
