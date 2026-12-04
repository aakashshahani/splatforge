// Capture a smooth fly-through along a scene's capture path, frame by frame.
//
//   node scripts/record.mjs http://localhost:5173/viewer.html truck out_dir [frames] [w] [h] [span] [start]
//
// Needs Chrome with WebGPU and `npm i -D puppeteer-core`. Set CHROME to the browser path.
// The page is opened with ?record, which disables the animation loop; each frame renders
// an exact tour position and waits for the GPU, so playback is perfectly even.

import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const [base, scene, outDir, frames = "150", w = "1280", h = "720", span = "0.35", start = "0"] =
  process.argv.slice(2);
// SEARCH="umbrella,tree" switches the highlighted word evenly across the clip
const searches = (process.env.SEARCH ?? "").split(",").filter(Boolean);
const chrome =
  process.env.CHROME ??
  (process.platform === "win32"
    ? "C:/Program Files/Google/Chrome/Application/chrome.exe"
    : "/usr/bin/google-chrome");

fs.mkdirSync(outDir, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: "new",
  args: ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist", `--window-size=${w},${h}`],
  defaultViewport: { width: +w, height: +h },
});
const page = await browser.newPage();
page.on("pageerror", (e) => console.error("page:", e.message));
await page.goto(`${base}?record#${scene}`);
await page.waitForFunction(() => window.__splatforge?.ready(), { timeout: 180_000, polling: 250 });

const n = +frames;
for (let i = 0; i < n; i++) {
  // ease in and out along part of the loop
  const t = i / (n - 1);
  const eased = 0.5 - 0.5 * Math.cos(Math.PI * t);
  if (searches.length) {
    const word = searches[Math.min(searches.length - 1, Math.floor(t * searches.length))];
    await page.evaluate((s) => window.__splatforge.search(s), word);
  }
  await page.evaluate((f, W, H) => window.__splatforge.renderTour(f, W, H), +start + eased * +span, +w, +h);
  await page.screenshot({ path: path.join(outDir, `${String(i).padStart(4, "0")}.png`) });
}
await browser.close();
console.log(`${n} frames -> ${outDir}`);
