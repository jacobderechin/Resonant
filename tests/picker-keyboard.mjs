import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { startServer } from "../desktop/server.mjs";

const { chromium } = createRequire(import.meta.url)("playwright-core");
const browser = await chromium.launch({
  channel: "msedge", headless: true, chromiumSandbox: true,
  args: ["--disable-background-networking", "--disable-component-update",
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
});
try {
  const server = await startServer({ port: 0, token: "" });
  try {
    const origin = "http://127.0.0.1:" + server.address().port;
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(5000);
    await page.route("**/*", route => new URL(route.request().url()).origin === origin
      ? route.continue() : route.abort());
    await page.goto(origin + "/");
    for (const [name, before] of [["Choose reference audio", ".search-box input"], ["Choose a song", ".stem-mode select"]]) {
      if (name === "Choose a song") {
        await page.locator("nav button").filter({ hasText: "Stem match" }).click();
      }
      await page.locator(before).first().focus();
      await page.keyboard.press("Tab");
      const picker = page.locator('input[type=file]:focus');
      assert.equal(await picker.getAttribute("aria-label"), name);
      assert.ok(await picker.evaluate(el =>
        parseFloat(el.ownerDocument.defaultView.getComputedStyle(el.closest("label")).outlineWidth) >= 2
      ));
      for (const key of ["Enter", "Space"]) {
        const [dialog] = await Promise.all([page.waitForEvent("filechooser"), page.keyboard.press(key)]);
        assert.equal(await dialog.element().getAttribute("aria-label"), name);
        await dialog.setFiles([]);
        console.log(name, "Tab, visible focus and", key, "passed");
      }
    }
  } finally {
    server.close();
  }
} finally {
  await browser.close();
}
