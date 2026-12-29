import assert from "node:assert/strict";
import test from "node:test";
import { EventEmitter } from "node:events";
import { isAllowedOrigin } from "../desktop/security.mjs";
import { claimDesktopInstance, showWindowWhenReady } from "../desktop/lifecycle.mjs";

test("the first desktop frame is shown immediately and timed only for a fresh launch", t => {
  t.mock.method(Date, "now", () => 1_800_000_000_000);
  for (const elapsed of [1544, NaN, -1, 300_001]) {
    const window = new EventEmitter();
    const actions = [];
    window.show = () => actions.push("show");
    showWindowWhenReady(window, Date.now() - elapsed, event => actions.push(event));
    assert.deepEqual(actions, []);
    window.emit("ready-to-show");
    window.emit("ready-to-show");
    assert.deepEqual(actions, elapsed === 1544 ? ["show", { stage: "ready_to_show", elapsed_ms: 1544 }] : ["show"]);
  }
});

test("desktop IPC accepts only the configured app origin", () => {
  const origin = "http://127.0.0.1:3000";
  assert.equal(isAllowedOrigin(`${origin}/search`, origin), true);
  assert.equal(isAllowedOrigin("http://localhost:3000/search", origin), false);
  assert.equal(isAllowedOrigin("not a url", origin), false);
});

test("a secondary desktop launch cannot shut down the primary app", () => {
  const app = new EventEmitter();
  let quits = 0;
  let shutdowns = 0;
  app.requestSingleInstanceLock = () => false;
  app.quit = () => { quits += 1; app.emit("before-quit"); };
  assert.equal(claimDesktopInstance(app, () => null, () => { shutdowns += 1; }), false);
  assert.equal(quits, 1);
  assert.equal(shutdowns, 0);
  app.emit("before-quit");
  assert.equal(shutdowns, 0);
});

test("a repeated launch focuses the existing window and only its owner shuts down", () => {
  const app = new EventEmitter();
  const actions = [];
  const window = {
    isDestroyed: () => false,
    isMinimized: () => true,
    restore: () => actions.push("restore"),
    show: () => actions.push("show"),
    focus: () => actions.push("focus"),
  };
  app.requestSingleInstanceLock = () => true;
  app.quit = () => app.emit("before-quit");
  assert.equal(claimDesktopInstance(app, () => window, () => actions.push("shutdown")), true);
  app.emit("second-instance");
  assert.deepEqual(actions, ["restore", "show", "focus"]);
  app.emit("window-all-closed");
  app.emit("before-quit");
  assert.deepEqual(actions, ["restore", "show", "focus", "shutdown"]);
});
