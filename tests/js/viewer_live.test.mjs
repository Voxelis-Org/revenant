// The live 3D viewer (web/viewer.js) through its entry points, showCommit and showDiff, on a fake
// DOM, fetch, three.js and Spark: SOG first with the PLY as fallback, the full-PLY switch,
// cancellation of superseded loads, failures with Retry and check sheets, and focus. Synthetic
// fixtures only; nothing here talks to a server, a GPU or Modal.
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import {
  bytes,
  commitFile,
  commitFixture,
  diffFile,
  diffFixture,
  fetched,
  installFetch,
  mount,
  notFound,
  reset,
  routes,
  serverError,
  settle,
  shownView,
  slow,
  wasAborted,
  API,
} from "./helpers.mjs";

installFetch();
const { showCommit, showDiff } = await import("../../web/viewer.js");

beforeEach(reset);

const SOG = commitFile("a", "splat/clean.sog");
const PLY = commitFile("a", "splat/clean.ply");

// --- SOG first, the PLY as fallback -------------------------------------------------------------

test("a commit with a viewing copy draws the SOG and never downloads the PLY", async () => {
  commitFixture();
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  assert.equal(fetched(SOG).length, 1);
  assert.equal(fetched(PLY).length, 0);
  assert.ok(shownView());
  assert.equal(v.msg(), null);
  assert.match(v.hud(), /viewing copy \(clean\.sog/);
  assert.equal(v.qualityNote(), "Showing the compressed viewing copy (.sog, base colours only).");
  assert.equal(v.qualityButton().textContent, "Show the full PLY");
  assert.equal(v.busy(), "false");
  assert.match(v.live(), /^Showing trained splat \(viewing copy\)/);
});

test("a commit without a viewing copy draws the PLY and shows no quality switch", async () => {
  commitFixture({ hasView: false });
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  assert.equal(fetched(SOG).length, 0);
  assert.equal(fetched(PLY).length, 1);
  assert.equal(v.hud(), "trained splat");
  assert.equal(v.quality(), null);
});

for (const [why, answer] of [
  ["is missing (404)", notFound],
  ["fails on the server (500)", serverError],
  ["does not decode", () => bytes("BAD sog")],
]) {
  test(`when the viewing copy ${why}, the PLY is drawn and the panel says so`, async () => {
    commitFixture();
    routes.set(SOG, answer);
    const v = mount();
    await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
    await settle();
    assert.equal(fetched(PLY).length, 1);
    assert.ok(shownView());
    assert.equal(v.msg(), null);
    assert.equal(v.hud(), "trained splat");
    assert.equal(v.qualityNote(), "The viewing copy could not be loaded; showing the full PLY instead.");
    assert.equal(v.qualityButton().textContent, "Try the viewing copy again");
  });
}

test("Try the viewing copy again reloads the copy once it is back", async () => {
  commitFixture();
  routes.set(SOG, notFound);
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  routes.set(SOG, () => bytes("sog of a"));
  v.qualityButton().click();
  await settle();
  assert.equal(fetched(SOG).length, 2);
  assert.match(v.hud(), /viewing copy/);
  assert.equal(v.qualityButton().textContent, "Show the full PLY");
});

test("the full-PLY switch draws the PLY and keeps focus on the switch", async () => {
  commitFixture();
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  const button = v.qualityButton();
  button.focus();
  button.click();
  assert.equal(v.qualityNote(), "Loading the full PLY (view-dependent colour; a large download) …");
  await settle();
  assert.equal(fetched(PLY).length, 1);
  assert.equal(v.hud(), "trained splat");
  assert.equal(v.qualityNote(), "Showing the full PLY (view-dependent colour; a large download).");
  assert.ok(v.qualityButton() === button, "the switch is updated in place");
  assert.ok(document.activeElement === button);
  assert.equal(button.textContent, "Show the viewing copy");
});

test("when both files fail, Retry recovers and moves focus back to the stage", async () => {
  commitFixture();
  routes.set(SOG, serverError);
  routes.set(PLY, serverError);
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  assert.match(v.msg(), /Could not load clean\.sog .* or clean\.ply: the server failed/);
  assert.match(v.msg(), /then retry\.$/);
  assert.ok(v.isError());
  assert.deepEqual(v.actions(), ["Retry"]);
  assert.equal(v.hud(), "trained splat not shown");
  assert.equal(v.qualityNote(), "Neither the viewing copy nor the full PLY could be loaded.");
  assert.ok(shownView() === null);

  routes.set(SOG, () => bytes("sog of a"));
  const retry = v.action("Retry");
  retry.focus();
  retry.click();
  assert.equal(v.msg(), null, "the message goes as soon as the retry starts");
  assert.ok(document.activeElement === v.root(), "focus is not lost to the page body");
  await settle();
  assert.ok(shownView());
  assert.match(v.hud(), /viewing copy/);
});

test("a failed full PLY offers the viewing copy", async () => {
  commitFixture();
  routes.set(PLY, () => bytes("BAD ply"));
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  v.qualityButton().click();
  await settle();
  assert.match(v.msg(), /could not be read as a splat/);
  assert.match(v.msg(), /may be damaged/);
  assert.deepEqual(v.actions(), ["Retry", "Show the viewing copy"]);
  assert.equal(v.qualityNote(), "The full PLY could not be loaded.");
  const copy = v.action("Show the viewing copy");
  copy.focus();
  copy.click();
  await settle();
  assert.equal(v.msg(), null);
  assert.match(v.hud(), /viewing copy/);
  assert.ok(document.activeElement === v.root());
});

test("a cut-off download is a failure, a compressed one that streams more bytes is not", async () => {
  commitFixture();
  routes.set(SOG, () => bytes("sog", { "Content-Length": "100" }));
  routes.set(PLY, () => bytes("ply of a, gzip-decoded", { "Content-Length": "5", "Content-Encoding": "gzip" }));
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  assert.equal(v.msg(), null);
  assert.equal(v.hud(), "trained splat", "the cut-off copy fell back to the gzip PLY");
  assert.equal(globalThis.__spark.meshes.at(-1).text, "ply of a, gzip-decoded");
});

// --- cancellation -------------------------------------------------------------------------------

test("switching tabs during a slow download aborts it, and its late answer changes nothing", async () => {
  diffFixture();
  const late = slow({ ignoreAbort: true });
  routes.set(diffFile("o", "n", "diff.sog"), late.handler);
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.equal(v.busy(), "true");
  assert.match(v.hud(), /loading diff/);

  v.tabs()[1].click();
  await settle();
  assert.ok(wasAborted(diffFile("o", "n", "diff.sog")));
  assert.match(v.hud(), /^o \(older\) · viewing copy/);
  const older = shownView();
  assert.ok(older);

  late.release(serverError()); // the superseded answer arrives, and fails
  await settle();
  assert.ok(shownView() === older);
  assert.equal(v.msg(), null, "a stale failure writes no message");
  assert.match(v.hud(), /^o \(older\)/);
  assert.equal(fetched(diffFile("o", "n", "diff.ply")).length, 0, "a superseded copy does not fall back to its PLY");
  assert.equal(v.tabs()[1].getAttribute("aria-selected"), "true");
});

test("a superseded load that is still decoding is thrown away when it finishes", async () => {
  diffFixture();
  routes.set(diffFile("o", "n", "diff.sog"), () => bytes("HOLD diff"));
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  const held = globalThis.__spark.meshes[0];
  assert.equal(held.fileName, "diff.sog");

  v.tabs()[2].click();
  await settle();
  const newer = shownView();
  assert.match(v.hud(), /^n \(newer/);
  globalThis.__spark.release();
  await settle();
  assert.ok(held.disposed, "the late mesh is freed");
  assert.ok(shownView() === newer);
  assert.match(v.hud(), /^n \(newer/);
  assert.equal(v.msg(), null);
});

test("the full-PLY switch during a slow load cancels it and loads the PLY", async () => {
  diffFixture();
  const late = slow();
  routes.set(diffFile("o", "n", "diff.sog"), late.handler);
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.equal(v.qualityNote(), "Loading the compressed viewing copy (.sog, base colours only) …");
  const button = v.qualityButton();
  button.focus();
  button.click();
  await settle();
  assert.ok(wasAborted(diffFile("o", "n", "diff.sog")));
  assert.equal(fetched(diffFile("o", "n", "diff.ply")).length, 1);
  assert.equal(v.hud(), "diff (in the older commit's frame)");
  assert.equal(v.qualityNote(), "Showing the full PLY (view-dependent colour; a large download).");
  assert.ok(document.activeElement === button);
  late.release(bytes("sog of diff"));
  await settle();
  assert.equal(v.hud(), "diff (in the older commit's frame)");
  assert.equal(v.msg(), null);
});

test("a superseded view's own context loss shows no message", async () => {
  diffFixture();
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  v.tabs()[1].click(); // the Diff view is released with forceContextLoss
  await settle();
  assert.equal(globalThis.__gpu.renderers[0].disposed, true);
  assert.equal(v.msg(), null);
  assert.ok(shownView());
});

test("disposing during a load aborts it and leaves the stage empty", async () => {
  diffFixture();
  const late = slow({ ignoreAbort: true });
  routes.set(diffFile("o", "n", "diff.sog"), late.handler);
  const v = mount();
  const dispose = await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  dispose();
  late.release(bytes("sog of diff"));
  await settle();
  assert.ok(wasAborted(diffFile("o", "n", "diff.sog")));
  assert.equal(v.stage.childNodes.length, 0);
  assert.equal(globalThis.__spark.meshes.length, 0);
});

// --- failures: fetch, WebGL, context loss, the report -------------------------------------------

test("failed downloads on a diff offer Retry and the check sheets, with focus kept predictable", async () => {
  diffFixture();
  for (const name of ["diff.sog", "diff.ply"]) routes.set(diffFile("o", "n", name), serverError);
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.deepEqual(v.actions(), ["Retry", "Open the check sheets"]);
  assert.equal(v.live(), v.msg(), "the failure is announced");
  const open = v.action("Open the check sheets");
  open.focus();
  open.click();
  assert.equal(v.big().hidden, false);
  assert.equal(v.big().querySelector("img").src, diffFile("o", "n", "views/000010.png"));
  assert.ok(document.activeElement === v.big().querySelector(".rv-big-close"));
  v.big().querySelector(".rv-big-close").click();
  assert.equal(v.big().hidden, true);
  assert.ok(document.activeElement === open, "closing the sheet returns focus to its button");
});

test("check sheets in the panel open from the keyboard", async () => {
  diffFixture();
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  const sheet = v.panel.querySelector("img[data-big]");
  assert.equal(sheet.tabIndex, 0);
  assert.equal(sheet.getAttribute("role"), "button");
  sheet.focus();
  const enter = new (globalThis.__FakeEvent)("keydown", { key: "Enter", bubbles: true });
  sheet.dispatchEvent(enter);
  assert.ok(enter.defaultPrevented);
  assert.equal(v.big().hidden, false);
  window.dispatchEvent(new (globalThis.__FakeEvent)("keydown", { key: "Escape" }));
  assert.equal(v.big().hidden, true);
  assert.ok(document.activeElement === sheet);
});

test("no WebGL: the message says what to do, and Retry draws once WebGL works", async () => {
  diffFixture();
  globalThis.__gpu.fail = "Error creating WebGL context.";
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.match(v.msg(), /Could not start WebGL to draw diff .*Error creating WebGL context\..*hardware acceleration/);
  assert.deepEqual(v.actions(), ["Retry", "Open the check sheets"]);
  assert.equal(v.busy(), "false");
  v.action("Retry").click();
  await settle();
  assert.equal(v.msg(), null);
  assert.ok(shownView());
});

test("no WebGL for a camera solve offers Retry", async () => {
  routes.set(`${API}/commits/a`, () => {
    return new Response(JSON.stringify({ status: null, artifact: {} }), { status: 200 });
  });
  routes.set(`${API}/commits/a/sparse`, () =>
    new Response(
      JSON.stringify({
        points: [0, 0, 0],
        colors: [255, 255, 255],
        cameras: [0, 0, -1, 0, 0, -2],
        forward: [0, 0, 1, 0, 0, 1],
        names: ["000001.jpg", "000002.jpg"],
        total_points: 1,
      }),
      { status: 200 },
    ),
  );
  routes.set(`${API}/commits`, () => new Response(JSON.stringify({ commits: [{ name: "a", has_splat: false }] })));
  globalThis.__gpu.fail = "WebGL unavailable";
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  assert.match(v.msg(), /camera solve: WebGL unavailable/);
  assert.deepEqual(v.actions(), ["Retry"]);
  v.action("Retry").click();
  await settle();
  assert.equal(v.msg(), null);
  assert.match(v.hud(), /^camera solve:/);
});

test("a lost WebGL context drops the view and offers Retry", async () => {
  diffFixture();
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  const canvas = globalThis.__gpu.renderers.at(-1).domElement;
  const lost = new (globalThis.__FakeEvent)("webglcontextlost");
  canvas.dispatchEvent(lost);
  assert.ok(lost.defaultPrevented, "preventDefault lets the browser restore the context");
  assert.match(v.msg(), /lost the WebGL context while drawing diff/);
  assert.deepEqual(v.actions(), ["Retry", "Open the check sheets"]);
  assert.ok(shownView() === null);
  assert.equal(canvas.isConnected, false);
  v.action("Retry").click();
  await settle();
  assert.equal(v.msg(), null);
  assert.ok(shownView());
  assert.equal(globalThis.__gpu.renderers.length, 2);
});

test("a lost context while the full PLY is drawn also offers the viewing copy", async () => {
  commitFixture();
  const v = mount();
  await showCommit({ stage: v.stage, panel: v.panel, commit: "a" });
  await settle();
  v.qualityButton().click();
  await settle();
  globalThis.__gpu.renderers.at(-1).domElement.dispatchEvent(new (globalThis.__FakeEvent)("webglcontextlost"));
  assert.match(v.msg(), /or show the smaller viewing copy\.$/);
  assert.deepEqual(v.actions(), ["Retry", "Show the viewing copy"]);
});

test("a diff report that fails to load offers Retry, which rebuilds the page once", async () => {
  diffFixture();
  const report = routes.get(`${API}/diffs/o/n`);
  routes.set(`${API}/diffs/o/n`, serverError);
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.match(v.msg(), /^Could not show the diff o → n: the server failed/);
  assert.deepEqual(v.actions(), ["Retry"]);
  routes.set(`${API}/diffs/o/n`, report);
  v.action("Retry").click();
  await settle();
  assert.equal(v.msg(), null);
  assert.equal(v.panel.querySelectorAll(".rv-h").filter((h) => h.textContent === "Diff").length, 1);
  assert.equal(v.tabs().length, 3);
  assert.ok(shownView());
});

// --- keyboard -------------------------------------------------------------------------------------

test("arrow keys move between tabs without starting a download; a click opens one", async () => {
  diffFixture();
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  const tabs = v.tabs();
  assert.deepEqual(tabs.map((t) => t.tabIndex), [0, -1, -1], "one tab stop");
  tabs[0].focus();
  const key = (k) => {
    const e = new (globalThis.__FakeEvent)("keydown", { key: k, bubbles: true });
    document.activeElement.dispatchEvent(e);
    return e;
  };
  assert.ok(key("ArrowRight").defaultPrevented);
  assert.ok(document.activeElement === tabs[1]);
  key("End");
  assert.ok(document.activeElement === tabs[2]);
  key("ArrowRight");
  assert.ok(document.activeElement === tabs[0], "wraps around");
  key("ArrowLeft");
  await settle();
  assert.equal(fetched(diffFile("o", "n", "newer_aligned.sog")).length, 0);
  document.activeElement.click();
  await settle();
  assert.equal(fetched(diffFile("o", "n", "newer_aligned.sog")).length, 1);
  assert.deepEqual(tabs.map((t) => t.tabIndex), [-1, -1, 0]);
  assert.ok(document.activeElement === tabs[2]);
});
