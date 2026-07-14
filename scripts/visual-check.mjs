import { mkdir } from "node:fs/promises";
import { chromium } from "playwright-core";

const url = process.env.DASHBOARD_URL || "http://127.0.0.1:4173/";
const executablePath = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const outputDir = "artifacts/ui-qa";
await mkdir(outputDir, { recursive: true });

const browser = await chromium.launch({ executablePath, headless: true });
const results = [];

async function inspectPage(name, viewport, actions) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  await page.goto(url, { waitUntil: "networkidle" });
  await page.locator(".app-shell").waitFor({ state: "visible" });
  if (actions) await actions(page);
  await page.waitForTimeout(650);

  const measurements = await page.evaluate(() => ({
    title: document.title,
    textLength: document.body.innerText.length,
    chartCount: document.querySelectorAll(".recharts-wrapper svg").length,
    bodyWidth: document.body.scrollWidth,
    viewportWidth: window.innerWidth,
    appClass: document.querySelector(".app-shell")?.className,
    sidebarClass: document.querySelector(".sidebar")?.className,
    sidebarWidth: document.querySelector(".sidebar")?.getBoundingClientRect().width,
    sidebarClientHeight: document.querySelector(".sidebar-body")?.clientHeight,
    sidebarScrollHeight: document.querySelector(".sidebar-body")?.scrollHeight,
    mainMarginLeft: getComputedStyle(document.querySelector(".main-canvas")).marginLeft,
    activeTab: document.querySelector(".tab-bar button.active")?.textContent?.trim(),
    theme: document.documentElement.dataset.theme,
  }));
  await page.screenshot({ path: `${outputDir}/${name}.png`, fullPage: true });
  results.push({ name, errors, ...measurements });
  await page.close();
}

await inspectPage("desktop-light-overview", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Light theme").click({ force: true });
});
await inspectPage("desktop-light-readiness", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Light theme").click({ force: true });
  await page.locator(".tab-bar button", { hasText: "Data Readiness" }).click();
});
await inspectPage("desktop-dark-validation", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Dark theme").click({ force: true });
  await page.locator(".tab-bar button", { hasText: "Validation" }).click();
});
await inspectPage("desktop-dark-patient-risk", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Dark theme").click({ force: true });
  await page.locator(".tab-bar button", { hasText: "Patient Risk" }).click();
  await page.locator(".sample-control input").fill("12");
});
await inspectPage("desktop-dark-calibration", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Dark theme").click({ force: true });
  await page.locator(".tab-bar button", { hasText: "Calibration" }).click();
  await page.locator(".threshold-slider input").fill("32");
});
await inspectPage("desktop-dark-explainability", { width: 1440, height: 1000 }, async (page) => {
  await page.getByTitle("Dark theme").click({ force: true });
  await page.locator(".tab-bar button", { hasText: "Explainability" }).click();
});
await inspectPage("mobile-light-navigation", { width: 390, height: 844 }, async (page) => {
  await page.getByTitle("Open navigation").click();
  await page.getByTitle("Light theme").click({ force: true });
});

await browser.close();

const failures = results.filter((result) =>
  result.errors.length > 0 ||
  result.textLength < 500 ||
  result.bodyWidth > result.viewportWidth + 2 ||
  (!result.name.includes("mobile") && !result.name.includes("readiness") && result.chartCount < 1)
);

console.log(JSON.stringify(results, null, 2));
if (failures.length) process.exitCode = 1;
