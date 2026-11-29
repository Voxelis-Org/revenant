// The demo's 3D view of the desk diff draws the reviewed exports listed in desk-scene.json.
// GaussianSplats3D 0.4.7 is served on a static page for GitHub Pages:
// every path is relative (Pages serves under a subpath), and the viewer runs without
// SharedArrayBuffer, since Pages cannot send the COOP / COEP headers that would enable it.
// The tricks around GaussianSplats3D come from ../../viewer.js (the web app's viewer).
//
const ASSETS = "./assets/";
const MODES = {
  diff: { name: "the redacted diff", caption: "Diff · Owner-redacted view" },
  before: { name: "Before", caption: "Before · Owner-redacted view" },
  after: { name: "After", caption: "After · Owner-redacted view" },
};
const FLY_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
const MAX_FOV = 75; // degrees; a tall phone screen widens the view up to this
const FLY_MS = 750;
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const COARSE = matchMedia("(pointer: coarse)").matches;

const $ = (id) => document.getElementById(id);
const el = {
  host: $("canvas-host"),
  modes: $("modes"),
  caption: $("caption"),
  status: $("status"),
  statusText: $("status-text"),
  progress: $("progress"),
  bar: $("progress-bar"),
  notice: $("notice"),
  noticeText: $("notice-text"),
  noticeActions: $("notice-actions"),
  regions: $("regions"),
  viewpoints: $("viewpoints"),
  provenance: $("provenance"),
};

let THREE = null; // loaded in main(), so a CDN failure can be reported on the page
const state = {
  GS: null,
  scene: { viewpoints: [], files: {}, run: {} }, // desk-scene.json
  regions: [], // desk-regions.json
  mode: null,
  view: null, // {viewer, host, processing, loading}: the scene drawn now
  releasing: Promise.resolve(), // GPU release of earlier views, in order
  token: 0, // bumped by every load; a load whose token is stale stops quietly
  anim: 0,
  held: new Set(),
  flyFrame: 0,
  flyLast: 0,
  flySpeed: 1,
  fov: { x: 55, y: 32 }, // the phone's field of view, degrees (from the camera solve)
  up: [0, -1, 0], // the scene's up (desk-scene.json); COLMAP's -y until it loads
};

// --- small helpers -------------------------------------------------------------------------------

const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const fmt = (n) => (typeof n === "number" ? n.toLocaleString("en-US") : "—");
const mb = (bytes) => (bytes / 1e6).toFixed(1);
const message = (e) => String((e && e.message) || e || "unknown error");

/** An element with attributes and children (strings become text, never HTML). */
function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : String(c));
  return node;
}

async function getJSON(name) {
  const res = await fetch(ASSETS + name);
  if (!res.ok) throw new Error(`${name}: ${res.status} ${res.statusText}`);
  return res.json();
}

function hasWebGL2() {
  try {
    return Boolean(document.createElement("canvas").getContext("webgl2"));
  } catch {
    return false;
  }
}

/** True while the user types into a field, so keys belong to the field. */
function typing(e) {
  const t = e.target;
  if (e.isComposing || !t || t === window || t === document) return false;
  return Boolean(t.isContentEditable || (t.closest && t.closest("input, textarea, select")));
}

// --- status and notices --------------------------------------------------------------------------

/** The loading card: `percent` 0-100 fills the bar, null shows it busy. */
function setStatus(text, percent) {
  el.status.classList.remove("done");
  el.statusText.textContent = text;
  el.progress.classList.toggle("busy", percent == null);
  el.bar.style.width = percent == null ? "" : `${Math.max(0, Math.min(100, percent))}%`;
}

function hideStatus() {
  el.status.classList.add("done");
}

function showNotice(text, actions = []) {
  hideStatus();
  el.noticeText.textContent = text;
  el.noticeActions.replaceChildren(...actions);
  el.notice.hidden = false;
}

function hideNotice() {
  el.notice.hidden = true;
}

const demoLink = () => h("a", { href: "../index.html" }, "Open the demo page");
const retryButton = (fn) => h("button", { type: "button", onclick: fn }, "Try again");

function reviewedFile(mode) {
  const name = state.scene.files?.[mode]?.file;
  return name === `desk-${mode}-redacted.splat` ? name : null;
}

// --- the panel -----------------------------------------------------------------------------------

function renderPanel() {
  const { run = {}, viewpoints = [] } = state.scene;

  el.regions.replaceChildren(
    ...state.regions.map((r, i) => {
      const size = (r.size || []).map((v) => v.toFixed(1)).join(" × ");
      const button = h(
        "button",
        { type: "button", "data-region": i, title: "Fly to this region" },
        h("i", { class: `sw ${r.kind}` }),
        h("span", { class: "region-name" }, r.label),
        h("span", { class: `region-kind ${r.kind}` }, r.kind),
        h("span", { class: "region-meta" }, `${r.note ? r.note + " " : ""}${fmt(r.gaussians)} Gaussians · ${size} units`),
      );
      button.addEventListener("click", () => flyToRegion(i));
      return h("li", {}, button);
    }),
  );

  for (const [i, vp] of viewpoints.entries()) {
    const button = h("button", { type: "button", title: `Camera pose of ${vp.image} in the Before video` }, vp.label);
    button.addEventListener("click", () => flyToViewpoint(i));
    el.viewpoints.append(button);
  }
  el.viewpoints.querySelector('[data-fit="all"]').addEventListener("click", () => flyToAll());

  const rows = [
    ["Before", `${run.older ?? "test2-a"} · run ${run.older_run ?? "—"}`],
    ["After", `${run.newer ?? "test2-b"} · run ${run.newer_run ?? "—"}`],
    ["Diff", `Modal, November 21, 2026${run.diff_seconds ? ` · ${Math.round(run.diff_seconds)} s` : ""}`],
    [
      "Original run found",
      `${fmt(run.region_counts?.removed)} removed and ${fmt(run.region_counts?.added)} added regions · ` +
        `${fmt(run.removed)} removed, ${fmt(run.added)} added, ${fmt(run.unfilmed)} unfilmed Gaussians`,
    ],
    [
      "Unchanged",
      typeof run.same_share === "number" ? `${(100 * run.same_share).toFixed(0)} % of the surface both videos filmed` : "—",
    ],
    ["Shown now", h("span", { id: "shown-now" }, "loading …")],
  ];
  el.provenance.replaceChildren(...rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));
}

/** The provenance row about the file drawn now: its own splat count and size, never the export's. */
function setShown(text) {
  const node = document.getElementById("shown-now");
  if (node) node.textContent = text;
}

/** The size of a file from its headers (null when the server does not say). */
async function fileBytes(url) {
  try {
    const res = await fetch(url, { method: "HEAD" });
    const n = Number(res.headers.get("content-length"));
    return res.ok && n > 0 ? n : null;
  } catch {
    return null;
  }
}

function markMode(mode) {
  for (const b of el.modes.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  el.caption.textContent = MODES[mode].caption;
}

function markRegion(i) {
  for (const b of el.regions.querySelectorAll("button")) {
    if (Number(b.dataset.region) === i) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  }
}

// --- the 3D view ---------------------------------------------------------------------------------

/** A box (default: every changed region) in view, seen the way the first viewpoint's camera
 * looked at the desk. */
function startCamera(box = regionsBox(), margin = 1.05) {
  const vp = state.scene.viewpoints[0];
  const dir = vp ? vp.look.map((v, k) => v - vp.position[k]) : [0, 0, 1];
  const w = el.host.clientWidth || 1;
  const hgt = el.host.clientHeight || 1;
  return { p: framing(box.centre, box.size, dir, fovFor(w, hgt), w / hgt, margin), look: box.centre };
}

// Deep links: #diff, #before, #after, optionally with a region, e.g. #after:0 (the After view on
// region 0). The page keeps the hash up to date, so the address can be shared.
function readHash() {
  const m = /^#(diff|before|after)(?::(\d+))?$/.exec(location.hash);
  const region = m && m[2] != null && Number(m[2]) < state.regions.length ? Number(m[2]) : null;
  return { mode: m && reviewedFile(m[1]) ? m[1] : "diff", region };
}

function writeHash(region = null) {
  try {
    history.replaceState(null, "", `#${state.mode}${region == null ? "" : ":" + region}`);
  } catch {
    // a sandboxed frame may refuse; the page works without it
  }
}

function currentCamera() {
  const v = state.view && state.view.viewer;
  if (!v || !v.camera || !v.controls) return null;
  const p = v.camera.position;
  const t = v.controls.target;
  return { p: [p.x, p.y, p.z], look: [t.x, t.y, t.z] };
}

/** The phone's vertical field of view, widened so its horizontal one fits a narrow w x h view. */
function fovFor(w, hgt) {
  const keepX = deg(2 * Math.atan((Math.tan(rad(state.fov.x) / 2) * hgt) / w));
  return Math.min(MAX_FOV, Math.max(state.fov.y, keepX));
}

function fitFov() {
  const cam = state.view && state.view.viewer && state.view.viewer.camera;
  if (!cam) return;
  cam.fov = fovFor(el.host.clientWidth || 1, el.host.clientHeight || 1);
  cam.updateProjectionMatrix();
}

/** Stop drawing the current scene now; free its GPU memory after the scenes dropped before it. */
function dropView() {
  const v = state.view;
  state.view = null;
  stopMotion();
  if (v) {
    try {
      v.viewer.stop();
    } catch {
      // never started
    }
    v.host.remove();
    state.releasing = state.releasing.then(() => release(v)).catch((e) => console.warn("viewer: release failed", e));
  }
  return state.releasing;
}

async function release(v) {
  // A downloaded scene is being built in a worker; disposing under it throws inside the library.
  if (v.processing && v.loading) await v.loading.catch(() => {});
  const renderer = v.viewer.renderer;
  try {
    await v.viewer.dispose();
  } catch {
    // GaussianSplats3D 0.4.7 ends dispose() with document.body.removeChild(rootElement), which
    // throws for a root inside the page; everything it owns is freed before that line.
  }
  try {
    if (renderer) renderer.forceContextLoss();
  } catch {
    // the context is gone already
  }
}

/** Why a .splat failed: GaussianSplats3D replaces the HTTP error with "Could not load file". */
async function whyFailed(url) {
  try {
    const res = await fetch(url, { method: "HEAD" });
    return res.ok ? "the file downloaded but could not be drawn" : `${res.status} ${res.statusText}`;
  } catch (e) {
    return `the server did not answer (${message(e)})`;
  }
}

/** Show an available scene from `cam` (or wherever the camera is now); `region` only names
 * the region `cam` frames, for the address. */
async function show(mode, cam, region = null) {
  const GS = state.GS;
  const file = reviewedFile(mode);
  if (!GS || !file) return;
  const token = ++state.token;
  cam = cam || currentCamera() || startCamera();
  state.mode = mode;
  markMode(mode);
  writeHash(region);
  hideNotice();
  const info = MODES[mode];
  const url = ASSETS + file;
  setStatus(`Downloading ${info.name} …`, 0);
  setShown("loading …");
  const [bytes] = await Promise.all([fileBytes(url), dropView()]); // one scene in memory at a time (phones)
  if (token !== state.token) return;

  const host = h("div");
  el.host.append(host);
  let viewer;
  try {
    viewer = new GS.Viewer({
      rootElement: host,
      cameraUp: state.up,
      initialCameraPosition: cam.p,
      initialCameraLookAt: cam.look,
      sharedMemoryForWorkers: false, // no SharedArrayBuffer without COOP / COEP (GitHub Pages)
      gpuAcceleratedSort: false,
      ignoreDevicePixelRatio: COARSE, // phones draw at CSS pixels: 250,000 splats at 3x is slow
    });
  } catch (e) {
    host.remove();
    showNotice(`Could not start WebGL to draw ${info.name}: ${message(e)}.`, [demoLink()]);
    return;
  }
  // The viewer's own hotkeys (P points, O orthographic, I info …) would surprise a visitor; the
  // page's keys are listed in the panel.
  if (typeof viewer.keyDownListener === "function") window.removeEventListener("keydown", viewer.keyDownListener);
  const view = { viewer, host, processing: false, loading: null };
  state.view = view;
  fitFov();

  const Status = GS.LoaderStatus || { Downloading: 0, Processing: 1, Done: 2 };
  let shown = -1;
  const onProgress = (percent, _label, status) => {
    if (token !== state.token) return;
    if (status === Status.Processing) {
      if (!view.processing) setStatus(`Preparing the splats of ${info.name} …`, null);
      view.processing = true;
    } else if (status === Status.Downloading && typeof percent === "number") {
      const whole = Math.floor(percent);
      if (whole === shown) return;
      shown = whole;
      const of = bytes ? ` · ${mb((bytes * whole) / 100)} of ${mb(bytes)} MB` : ` · ${whole} %`;
      setStatus(`Downloading ${info.name}${of}`, whole);
    }
  };
  try {
    view.loading = viewer.addSplatScene(url, {
      format: GS.SceneFormat.Splat,
      showLoadingUI: false,
      progressiveLoad: false,
      onProgress,
    });
    await view.loading;
  } catch (e) {
    if (token !== state.token || state.view !== view) return; // replaced by another scene
    const why = await whyFailed(url);
    if (token !== state.token || state.view !== view) return;
    dropView();
    setShown("—");
    console.warn(`viewer: ${file}`, e);
    showNotice(`Could not load ${file}: ${why}.`, [retryButton(() => show(mode, cam)), demoLink()]);
    return;
  }
  if (token !== state.token || state.view !== view) return;
  view.processing = false;
  viewer.start();
  hideStatus();
  const count = viewer.splatMesh && viewer.splatMesh.getSplatCount ? viewer.splatMesh.getSplatCount() : null;
  setShown(`${file}: ${count == null ? "?" : fmt(count)} splats${bytes ? `, ${mb(bytes)} MB` : ""}`);
}

// --- camera moves --------------------------------------------------------------------------------

function stopMotion() {
  if (state.anim) cancelAnimationFrame(state.anim);
  state.anim = 0;
}

/** Glide the camera to `position`, looking at `target` (a jump with reduced motion). */
function flyTo(position, target) {
  const v = state.view && state.view.viewer;
  if (!v || !v.camera || !v.controls || !THREE) return false;
  const cam = v.camera;
  const ctl = v.controls;
  const p0 = cam.position.clone();
  const t0 = ctl.target.clone();
  const p1 = new THREE.Vector3(...position);
  const t1 = new THREE.Vector3(...target);
  stopMotion();
  const start = performance.now();
  const step = (now) => {
    const k = REDUCED_MOTION ? 1 : Math.min(1, (now - start) / FLY_MS);
    const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2; // ease in-out
    cam.position.lerpVectors(p0, p1, e);
    ctl.target.lerpVectors(t0, t1, e);
    state.anim = k < 1 ? requestAnimationFrame(step) : 0;
  };
  state.anim = requestAnimationFrame(step);
  return true;
}

/** The camera position that shows a box (centre, size) whole, looking along `dir`, for a
 * vertical field of view `fov` (degrees) and an `aspect` (width / height); `margin` widens the
 * view around it. */
function framing(centre, size, dir, fov, aspect, margin = 1.05) {
  const radius = 0.5 * margin * Math.hypot(...size);
  const halfY = rad(fov) / 2;
  const halfX = Math.atan(Math.tan(halfY) * aspect);
  const dist = Math.max(0.4, radius / Math.tan(Math.min(halfX, halfY)));
  const len = Math.hypot(...dir) || 1;
  return centre.map((c, k) => c - (dist * dir[k]) / len);
}

// A region is shown with what is around it: its 2-98 % box sits in the middle half of the view.
const REGION_MARGIN = 1.8;

function frameFromHere(centre, size, dir) {
  const cam = state.view.viewer.camera;
  return framing(centre, size, dir, cam.fov, cam.aspect, REGION_MARGIN);
}

function viewDirection() {
  const v = state.view.viewer;
  return new THREE.Vector3().subVectors(v.controls.target, v.camera.position).toArray();
}

function notReady() {
  el.caption.textContent = "The 3D view is still loading …";
}

function flyToRegion(i) {
  const r = state.regions[i];
  if (!r || !state.view || !state.view.viewer.camera || !state.view.viewer.controls) return notReady();
  markRegion(i);
  writeHash(i);
  flyTo(frameFromHere(r.centre, r.size, viewDirection()), r.centre);
}

function flyToViewpoint(i) {
  const vp = state.scene.viewpoints[i];
  if (!vp || !state.view) return notReady();
  markRegion(-1);
  writeHash();
  flyTo(vp.position, vp.look);
}

function regionsBox() {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const r of state.regions) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], r.box_min[k]);
      hi[k] = Math.max(hi[k], r.box_max[k]);
    }
  }
  if (!state.regions.length) return { centre: [0, 0, 0], size: [4, 4, 4] };
  return { centre: lo.map((v, k) => (v + hi[k]) / 2), size: lo.map((v, k) => hi[k] - v) };
}

function flyToAll() {
  if (!state.view || !state.view.viewer.camera || !state.view.viewer.controls) return notReady();
  const cam = startCamera();
  markRegion(-1);
  writeHash();
  flyTo(cam.p, cam.look);
}

// --- keys: modes, reset and W A S D fly ----------------------------------------------------------
// W/S forward and back, A/D sideways, Q/E down and up, Shift faster. The orbit target moves with
// the camera, so dragging still orbits around what is in front of you.

function onKeyDown(e) {
  if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Shift") state.held.add("Shift");
  const digit = { Digit1: "diff", Digit2: "before", Digit3: "after" }[e.code];
  if (digit && !e.repeat) {
    if (digit !== state.mode) show(digit);
    return;
  }
  if (e.code === "KeyR" && !e.repeat) {
    flyToAll();
    return;
  }
  if (!FLY_KEYS.has(e.code) || !state.view) return;
  state.held.add(e.code);
  e.preventDefault();
  stopMotion();
  if (!state.flyFrame) {
    state.flyLast = performance.now();
    state.flyFrame = requestAnimationFrame(flyStep);
  }
}

function flyStep(now) {
  state.flyFrame = 0;
  const dt = Math.min(0.1, (now - state.flyLast) / 1000);
  state.flyLast = now;
  const v = state.view && state.view.viewer;
  const flying = [...FLY_KEYS].some((k) => state.held.has(k));
  if (v && v.camera && v.controls && flying) {
    const cam = v.camera;
    const fwd = new THREE.Vector3();
    cam.getWorldDirection(fwd);
    const up = cam.up.clone().normalize();
    const right = new THREE.Vector3().crossVectors(fwd, up).normalize();
    const move = new THREE.Vector3();
    if (state.held.has("KeyW")) move.add(fwd);
    if (state.held.has("KeyS")) move.sub(fwd);
    if (state.held.has("KeyD")) move.add(right);
    if (state.held.has("KeyA")) move.sub(right);
    if (state.held.has("KeyE")) move.add(up);
    if (state.held.has("KeyQ")) move.sub(up);
    if (move.lengthSq() > 0) {
      move.normalize().multiplyScalar(state.flySpeed * (state.held.has("Shift") ? 3 : 1) * dt);
      cam.position.add(move);
      v.controls.target.add(move);
    }
  }
  if (flying && state.view) state.flyFrame = requestAnimationFrame(flyStep);
}

function wireControls() {
  for (const b of el.modes.querySelectorAll("button")) {
    b.addEventListener("click", () => {
      if (b.dataset.mode !== state.mode || !state.view) show(b.dataset.mode);
    });
  }
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", (e) => {
    state.held.delete(e.code);
    if (e.key === "Shift") state.held.delete("Shift");
  });
  window.addEventListener("blur", () => state.held.clear());
  new ResizeObserver(fitFov).observe(el.host);
}

// --- start ---------------------------------------------------------------------------------------

async function main() {
  wireControls();
  const [scene, regions] = await Promise.all([getJSON("desk-scene.json"), getJSON("desk-regions.json")]);
  state.scene = { viewpoints: [], files: {}, run: {}, ...scene };
  if (!reviewedFile("diff")) throw new Error("The reviewed diff is unavailable");
  for (const button of el.modes.querySelectorAll("button")) {
    button.hidden = button.disabled = !reviewedFile(button.dataset.mode);
  }
  $("layer-keys").hidden = !reviewedFile("before") && !reviewedFile("after");
  state.regions = Array.isArray(regions.regions) ? regions.regions : [];
  const vp = state.scene.viewpoints[0];
  if (vp && vp.fov_x_deg && vp.fov_y_deg) state.fov = { x: vp.fov_x_deg, y: vp.fov_y_deg };
  if (Array.isArray(state.scene.up) && state.scene.up.length === 3) state.up = state.scene.up;
  const box = regionsBox();
  state.flySpeed = 0.25 * Math.hypot(...box.size); // the changed area's size per 4 s
  renderPanel();

  if (!hasWebGL2()) {
    for (const b of el.modes.querySelectorAll("button")) b.disabled = true;
    showNotice(
      "This 3D view needs WebGL 2, which this browser or device does not offer. " +
        "The demo page includes a still from the reviewed diff.",
      [demoLink()],
    );
    return;
  }
  setStatus("Loading the splat viewer …", null);
  try {
    [THREE, state.GS] = await Promise.all([import("three"), import("@mkkellogg/gaussian-splats-3d")]);
  } catch (e) {
    showNotice(`Could not load the 3D viewer library from cdn.jsdelivr.net: ${message(e)}.`, [
      retryButton(() => location.reload()),
      demoLink(),
    ]);
    return;
  }
  const { mode, region } = readHash();
  const r = region == null ? null : state.regions[region];
  if (r) markRegion(region);
  const cam = r ? startCamera({ centre: r.centre, size: r.size }, REGION_MARGIN) : startCamera();
  await show(mode, cam, r ? region : null);
}

main().catch((e) => {
  console.error("viewer", e);
  showNotice(`The 3D view could not start: ${message(e)}.`, [retryButton(() => location.reload()), demoLink()]);
});
