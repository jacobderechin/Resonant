export function showWindowWhenReady(window, startupEpochMs, record) {
  window.once("ready-to-show", () => {
    const elapsed = Date.now() - startupEpochMs;
    window.show();
    if (Number.isSafeInteger(elapsed) && elapsed >= 0 && elapsed < 300_000) {
      record({ stage: "ready_to_show", elapsed_ms: elapsed });
    }
  });
}

export function claimDesktopInstance(app, getWindow, shutdown) {
  if (!app.requestSingleInstanceLock()) {
    app.quit();
    return false;
  }

  app.on("second-instance", () => {
    const window = getWindow();
    if (!window || window.isDestroyed()) return;
    if (window.isMinimized()) window.restore();
    window.show();
    window.focus();
  });
  app.once("before-quit", shutdown);
  app.on("window-all-closed", () => app.quit());
  return true;
}
