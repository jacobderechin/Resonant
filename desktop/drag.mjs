import { lstat } from "node:fs/promises";
import path from "node:path";
import { isAllowedOrigin } from "./security.mjs";

const sampleIdPattern = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i;
const audioSuffix = /\.(?:wav|wave|aif|aiff|flac|mp3|m4a|aac|ogg)$/i;

export async function startSampleDrag(event, sampleId, {
  window, launchToken, allowedOrigin, icon, request = fetch,
}) {
  if (typeof sampleId !== "string" || !sampleIdPattern.test(sampleId) ||
      typeof launchToken !== "string" || !/^[a-f0-9]{32}$/.test(launchToken)) return false;
  try {
    const frame = event.senderFrame;
    const trusted = () => window && !window.isDestroyed() && frame &&
      event.sender === window.webContents && event.senderFrame === frame &&
      frame === window.webContents.mainFrame && isAllowedOrigin(frame.url, allowedOrigin);
    if (!trusted()) return false;
    const response = await request(`http://127.0.0.1:8765/api/samples/${sampleId}/drag-path`, {
      redirect: "error", cache: "no-store", signal: AbortSignal.timeout(2000),
    });
    if (response.status !== 200 || response.headers.get("X-Resonant-Instance") !== launchToken) {
      await response.body?.cancel();
      return false;
    }
    const { path: file } = await response.json();
    if (typeof file !== "string" || !path.isAbsolute(file) || !audioSuffix.test(file) ||
        !(await lstat(file)).isFile() || !trusted()) return false;
    event.sender.startDrag({ file, icon: icon() });
    return true;
  } catch {
    return false;
  }
}
