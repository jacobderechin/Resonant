import { appendFile, mkdirSync } from "node:fs";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { app, BrowserWindow, ipcMain, nativeImage } from "electron";
import { isAllowedOrigin } from "./security.mjs";
import { claimDesktopInstance, showWindowWhenReady } from "./lifecycle.mjs";
import { startSampleDrag } from "./drag.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.join(here, "..");
const appUrl = "http://127.0.0.1:3000/";
const allowedOrigin = new URL(appUrl).origin;
const dragIcon = path.join(here, "..", "public", "og.png");

app.setName("Resonant");
const userData = path.join(app.getPath("appData"), "Resonant");
mkdirSync(userData, { recursive: true });
app.setPath("userData", userData);

function isAllowed(url) {
  return isAllowedOrigin(url, allowedOrigin);
}

let window;
const launchToken = process.env.RESONANT_LAUNCH_TOKEN;
const startupEpochMs = Number(process.env.RESONANT_STARTUP_EPOCH_MS);
delete process.env.RESONANT_LAUNCH_TOKEN;
delete process.env.RESONANT_STARTUP_EPOCH_MS;
const ownsDesktop = claimDesktopInstance(app, () => window, () => {
  if (!launchToken || !/^[a-f0-9]{32}$/.test(launchToken)) return;
  const shell = path.join(process.env.SystemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const shutdown = spawnSync(shell, [
    "-NoProfile", "-NonInteractive",
    "-ExecutionPolicy", "Bypass",
    "-File", path.join(projectRoot, "stop.ps1"),
    "-ExpectedLaunchToken", launchToken,
  ], { cwd: projectRoot, encoding: "utf8", windowsHide: true, timeout: 10000 });
  if (shutdown.status !== 0) console.error("Resonant shutdown failed", shutdown.error ?? shutdown.stderr);
});

if (ownsDesktop) app.whenReady().then(() => {
  window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 980,
    minHeight: 640,
    title: "Resonant",
    backgroundColor: "#f7f6f1",
    show: false,
    webPreferences: {
      preload: path.join(here, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event, url) => {
    if (!isAllowed(url)) event.preventDefault();
  });
  showWindowWhenReady(window, startupEpochMs, event => {
    appendFile(path.join(projectRoot, ".data", "logs", "startup.log"), JSON.stringify(event) + "\n", () => {});
  });
  window.loadURL(appUrl).catch(error => {
    console.error("Could not load the local interface", error);
    app.quit();
  });
});

ipcMain.handle("resonant:start-drag", (event, sampleId) =>
  startSampleDrag(event, sampleId, {
    window, launchToken, allowedOrigin,
    icon: () => nativeImage.createFromPath(dragIcon).resize({ width: 32, height: 32 }),
  }));
