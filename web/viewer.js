// The 3D viewers of the web app: one commit (report, frames, trained splat or camera solve) and one
// diff between two commits (Diff / Older / Newer tabs, legend, regions, alignment). The shell owns
// routing and layout: it hands a viewer an empty stage and panel and calls the disposer it gets
// back before it shows anything else. Ported from scripts/viewer.html (the developer preview).
// Splats are drawn with Spark 2.4 (sparkjs.dev), which reads the PLYs and their SOG viewing
// copies (pipeline/splat_view.py, T19); it replaced GaussianSplats3D 0.4.7, which reads no SOG.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ApiError, apiUrl, getJSON, seg } from "/api.js";
import { captureStops, captureUp, mountNavigation } from "./demo/3d/navigation.js";

// The tints pipeline/diff.py bakes into diff.ply (GREEN, RED, AMBER, the unfilmed grey); the legend must match.
const ADDED = "#1aff4d";
const REMOVED = "#ff1f33";
const APPEARANCE = "#ffb30d";
const UNFILMED = "#8c8c8c";
const STEPS = ["frames", "cameras", "train", "clean", "check"];
const FALLBACK_CAMERA = { p: [0, 0, -4], look: [0, 0, 0], span: 4 };

const esc = (s) =>
  String(s ?? "—").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const num = (v) => (v == null ? "—" : typeof v === "number" ? v.toLocaleString() : esc(v));
const pct = (v) => (typeof v === "number" ? (100 * v).toFixed(1) + " %" : "—");
const fixed = (v, digits, unit = "") => (typeof v === "number" ? v.toFixed(digits) + unit : "—");
const rows = (pairs) =>
  `<table class="rv-table">${pairs.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join("")}</table>`;
const section = (title, html) => `<section class="rv-sec"><h3 class="rv-h">${esc(title)}</h3>${html}</section>`;
// The shell's commit page (/c/<commit>); it routes same-origin links itself.
const commitLink = (c) => `<a href="/c/${esc(seg(c))}">${esc(c)}</a>`;
const commitFile = (c, rel) => apiUrl(`commits/${seg(c)}/files/${rel}`);
const diffFile = (o, n, rel) => apiUrl(`diffs/${seg(o)}/${seg(n)}/files/${rel}`);

/** Resolve 404 answers to `fallback`; anything else still throws. */
const unless404 = (fallback) => (e) => {
  if (e instanceof ApiError && e.status === 404) return fallback;
  throw e;
};

function readable(e) {
  if (e == null) return "unknown error";
  if (e instanceof ApiError) return `${e.message} (${e.status ? e.status + " " : ""}${e.code})`;
  return String(e.message || e);
}

// --- one shown commit or diff --------------------------------------------------------------------

/**
 * Everything one showCommit / showDiff call owns: the abort signal for its requests, the window
 * listeners it added, navigation, and `view`, the 3D view drawn now ({camera, controls, detach,
 * release}). `dispose` is the disposer handed to the shell; it is synchronous and idempotent.
 */
function createSession(stage, panel) {
  const abort = new AbortController();
  const s = {
    stage,
    panel,
    signal: abort.signal,
    disposed: false,
    view: null,
    releasing: Promise.resolve(), // the GPU release of earlier views, in order
    token: 0, // bumped by every new 3D load; a load whose token is stale stops quietly
    cleanups: [],
    redraw: null, // draws the current view again (Retry, the quality switch)
    sheets: [], // check sheets [{src, caption}] offered when the 3D view fails
    fullPly: false,
  };
  s.on = (target, type, fn, opts) => {
    target.addEventListener(type, fn, opts);
    s.cleanups.push(() => target.removeEventListener(type, fn, opts));
  };
  s.live = (token) => !s.disposed && (token === undefined || token === s.token);
  s.dispose = () => {
    if (s.disposed) return;
    s.disposed = true;
    s.token++;
    abort.abort();
    for (const off of s.cleanups.splice(0)) {
      try {
        off();
      } catch {
        // a listener target that is gone already
      }
    }
    dropView(s);
    s.nav.dispose();
    stage.replaceChildren();
    panel.replaceChildren();
  };
  return s;
}

/** Stop drawing the current view now; free its GPU memory after the views dropped before it. */
function dropView(s) {
  const v = s.view;
  s.view = null;
  s.nav.setView(null);
  if (v) {
    try {
      v.detach();
    } catch (e) {
      console.warn("viewer: detach failed", e);
    }
    s.releasing = s.releasing.then(() => v.release()).catch((e) => console.warn("viewer: release failed", e));
  }
  return s.releasing;
}

function buildStage(s) {
  const root = document.createElement("div");
  root.className = "rv-stage";
  root.tabIndex = 0; // the focus target when the element that had focus goes away
  root.innerHTML = `<div class="rv-view" aria-busy="false"></div>
    <div class="rv-tabs" role="tablist" aria-label="Splat to show" hidden></div>
    <div class="rv-msg" hidden><p class="rv-msg-text"></p><div class="rv-msg-actions" hidden></div></div>
    <div class="rv-hud"></div>
    <div class="rv-live" role="status" aria-live="polite"></div>
    <div class="rv-big" role="dialog" aria-label="Enlarged image" hidden><img alt=""><div class="rv-big-cap"></div><button type="button" class="rv-big-close">Close</button></div>`;
  // The shell should link viewer.css; if it does not, pull it in here (inside the stage).
  const linked = [...document.querySelectorAll('link[rel="stylesheet"]')].some((l) => /\/viewer\.css(\?|$)/.test(l.href));
  if (!linked) root.insertAdjacentHTML("afterbegin", `<link rel="stylesheet" href="/viewer.css">`);
  s.stage.replaceChildren(root);
  s.rootEl = root;
  s.viewEl = root.querySelector(".rv-view");
  s.tabsEl = root.querySelector(".rv-tabs");
  s.msgEl = root.querySelector(".rv-msg");
  s.msgTextEl = root.querySelector(".rv-msg-text");
  s.msgActionsEl = root.querySelector(".rv-msg-actions");
  s.hudEl = root.querySelector(".rv-hud");
  s.liveEl = root.querySelector(".rv-live");
  s.bigEl = root.querySelector(".rv-big");
  s.nav = mountNavigation(root, s.viewEl);

  const panelRoot = document.createElement("div");
  panelRoot.className = "rv-panel";
  s.panel.replaceChildren(panelRoot);
  s.panelEl = panelRoot;

  s.bigEl.addEventListener("click", () => closeBig(s));
  s.on(window, "keydown", (e) => {
    if (e.key === "Escape" && !s.bigEl.hidden) closeBig(s);
  });
  // Arrow keys, Home and End move focus between the tabs; Enter or Space (a button click) opens one,
  // so stepping past a tab does not start (and cancel) a large download.
  s.tabsEl.addEventListener("keydown", (e) => {
    const tabs = [...s.tabsEl.querySelectorAll("button")];
    const at = tabs.indexOf(e.target);
    const to = at < 0 ? undefined : { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    tabs[(to + tabs.length) % tabs.length].focus();
  });
}

/** Where focus goes when the focused element disappears: the open tab, else the stage. */
function stableFocus(s) {
  return (!s.tabsEl.hidden && s.tabsEl.querySelector('[aria-selected="true"]')) || s.rootEl;
}

function focusQuietly(el) {
  if (el && typeof el.focus === "function") el.focus({ preventScroll: true });
}

/** Say `text` to screen readers once (the HUD's percentages are not announced). */
function announce(s, text, { urgent = false } = {}) {
  if (s.disposed) return;
  s.liveEl.setAttribute("aria-live", urgent ? "assertive" : "polite");
  s.liveEl.textContent = text;
}

function setBusy(s, busy) {
  if (!s.disposed) s.viewEl.setAttribute("aria-busy", String(busy));
}

function setHud(s, text) {
  if (!s.disposed) s.hudEl.textContent = text;
}

/**
 * A centred message over the stage (null hides it); `error` styles it as a failure and announces it
 * at once. `actions` [{label, run}] become buttons under the text. When focus was inside the old
 * message, it moves to the first new button, or to the open tab or the stage when there is none.
 */
function setMsg(s, text, { error = false, actions = [] } = {}) {
  if (s.disposed) return;
  const hadFocus = s.msgEl.contains(document.activeElement);
  s.msgEl.hidden = !text;
  s.msgEl.classList.toggle("rv-err", Boolean(text) && error);
  s.msgTextEl.textContent = text || "";
  const buttons = (text ? actions : []).map(({ label, run }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "rv-msg-action";
    b.textContent = label;
    b.addEventListener("click", run);
    return b;
  });
  s.msgActionsEl.replaceChildren(...buttons);
  s.msgActionsEl.hidden = !buttons.length;
  if (text) announce(s, text, { urgent: error });
  // A Retry that fails again puts focus on the new Retry, unless the user moved on meanwhile.
  const back = text && s.msgFocusParked && document.activeElement === s.msgFocusParked;
  s.msgFocusParked = null;
  if (hadFocus || back) {
    const to = buttons[0] || stableFocus(s);
    focusQuietly(to);
    if (!text) s.msgFocusParked = to;
  }
}

/**
 * The 3D view failed: say why, with Retry, the other file when the full PLY was asked for and a
 * viewing copy exists, and the diff's check sheets when it has any.
 */
function failView(s, item, text) {
  if (s.disposed) return;
  setBusy(s, false);
  const actions = [];
  if (s.redraw) actions.push({ label: "Retry", run: () => s.redraw() });
  if (item.sog && s.fullPly) actions.push({ label: "Show the viewing copy", run: () => setQuality(s, false) });
  if (s.sheets.length) {
    const [sheet] = s.sheets;
    actions.push({ label: "Open the check sheets", run: () => openBig(s, sheet.src, sheet.caption) });
  }
  setMsg(s, text, { error: true, actions });
  setHud(s, `${item.label} not shown`);
  renderQualitySwitch(s, item, "failed");
}

/** Start a 3D draw; an error it throws while it is still the current draw becomes failView. */
function draw(s, item, start) {
  const done = start(); // showSplat / showSolve bump s.token before their first await
  const mine = s.token;
  done.catch((e) => {
    console.warn("viewer: draw", e);
    if (!s.live(mine)) return;
    dropView(s);
    failView(s, item, `Could not show ${item.label}: ${readable(e)}.`);
  });
}

function openBig(s, src, caption) {
  if (s.bigEl.hidden) s.bigOpener = document.activeElement;
  s.bigEl.querySelector("img").src = src;
  s.bigEl.querySelector(".rv-big-cap").textContent = caption || "";
  s.bigEl.hidden = false;
  focusQuietly(s.bigEl.querySelector(".rv-big-close"));
}

function closeBig(s) {
  if (s.bigEl.hidden) return;
  s.bigEl.hidden = true;
  s.bigEl.querySelector("img").removeAttribute("src");
  const back = s.bigOpener;
  s.bigOpener = null;
  focusQuietly(back && back.isConnected && back !== document.body ? back : stableFocus(s));
}

/** Every `img[data-big]` under `root` opens in the stage's overlay on click, Enter or Space. */
function wireEnlarge(s, root) {
  root.querySelectorAll("img[data-big]").forEach((im) => {
    im.tabIndex = 0;
    im.setAttribute("role", "button");
    im.setAttribute("aria-label", `Enlarge ${im.dataset.big}`);
    im.addEventListener("click", () => openBig(s, im.src, im.dataset.big));
    im.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      openBig(s, im.src, im.dataset.big);
    });
    im.addEventListener("error", () => im.classList.add("rv-missing"), { once: true });
  });
}

/** Point the current view at a box (centre, size), keeping the viewing direction. */
function lookAtBox(s, centre, size) {
  const cam = s.view && s.view.camera;
  const ctl = s.view && s.view.controls;
  if (!cam || !ctl || !Array.isArray(centre)) return false;
  const c = new THREE.Vector3(...centre);
  const dir = new THREE.Vector3();
  cam.getWorldDirection(dir);
  const radius = 0.5 * Math.hypot(...(Array.isArray(size) ? size : [1, 1, 1]));
  const tanHalf = Math.tan(THREE.MathUtils.degToRad((cam.fov || 50) / 2));
  const dist = Math.max(0.2, (1.2 * radius) / (tanHalf * Math.min(1, cam.aspect || 1)));
  return s.nav.goTo({ p: c.clone().addScaledVector(dir, -dist).toArray(), look: c.toArray() });
}

// --- camera solve --------------------------------------------------------------------------------

/** First camera of a solve (position, a point one unit ahead) and the camera path's size. */
function firstCamera(sparse) {
  const stops = captureStops(sparse);
  if (!stops.length) return null;
  const sizes = [0, 1, 2].map((axis) => {
    const coords = stops.map(({ p }) => p[axis]);
    return Math.max(...coords) - Math.min(...coords);
  });
  return { ...stops[0], up: captureUp(stops), span: Math.hypot(...sizes) || 1 };
}

/** The camera solve as coloured points, the camera path (green) and view directions (yellow). */
async function showSolve(s, sparse) {
  const item = { label: "camera solve" };
  const token = ++s.token;
  setMsg(s, null);
  renderQualitySwitch(s, item);
  await dropView(s);
  if (!s.live(token)) return;
  const host = document.createElement("div");
  host.className = "rv-canvas";
  s.viewEl.appendChild(host);
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
  } catch (e) {
    host.remove();
    failView(s, item, `Could not start WebGL to draw the camera solve: ${readable(e)}. ${NO_WEBGL}`);
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d0f12);
  const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
  const start = firstCamera(sparse) || FALLBACK_CAMERA;
  camera.up.fromArray(start.up || [0, -1, 0]);
  const owned = []; // geometries and materials to dispose
  const add = (geometry, material, Kind) => {
    owned.push(geometry, material);
    scene.add(new Kind(geometry, material));
  };
  const points = new THREE.BufferGeometry();
  points.setAttribute("position", new THREE.Float32BufferAttribute(sparse.points, 3));
  points.setAttribute("color", new THREE.Float32BufferAttribute(sparse.colors.map((v) => v / 255), 3));
  add(points, new THREE.PointsMaterial({ size: 0.012, vertexColors: true }), THREE.Points);
  const c = sparse.cameras;
  const f = sparse.forward;
  const n = c.length / 3;
  const path = new THREE.BufferGeometry();
  path.setAttribute("position", new THREE.Float32BufferAttribute(c, 3));
  add(path, new THREE.LineBasicMaterial({ color: 0x7fd18b }), THREE.Line);
  const rays = [];
  for (let i = 0; i < n; i++) {
    for (const t of [0, 0.15]) rays.push(c[3 * i] + t * f[3 * i], c[3 * i + 1] + t * f[3 * i + 1], c[3 * i + 2] + t * f[3 * i + 2]);
  }
  const rayGeometry = new THREE.BufferGeometry();
  rayGeometry.setAttribute("position", new THREE.Float32BufferAttribute(rays, 3));
  add(rayGeometry, new THREE.LineBasicMaterial({ color: 0xf0c060 }), THREE.LineSegments);

  const median = (a, k) => {
    const v = [];
    for (let i = k; i < a.length; i += 3) v.push(a[i]);
    v.sort((x, y) => x - y);
    return v.length ? v[v.length >> 1] : 0;
  };
  const target = new THREE.Vector3(median(sparse.points, 0), median(sparse.points, 1), median(sparse.points, 2));
  const c0 = new THREE.Vector3(c[0], c[1], c[2]);
  const offset = c0.sub(target);
  if (offset.lengthSq() < 1e-8) offset.set(0, 0, -4);
  camera.position.copy(target).addScaledVector(offset, 1.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(target);
  controls.update();
  const resize = () => {
    const w = host.clientWidth || 1;
    const h = host.clientHeight || 1;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  const view = {
    camera,
    controls,
    detach() {
      unwatch();
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      host.remove();
    },
    async release() {
      for (const o of owned) o.dispose();
      renderer.dispose();
      try {
        renderer.forceContextLoss();
      } catch {
        // the context is gone already
      }
    },
  };
  const unwatch = watchContext(s, renderer, view, item);
  s.view = view;
  s.nav.setView({ camera, controls, speed: 0.25 * start.span }, {
    p: camera.position.toArray(), look: controls.target.toArray(),
  });
  setHud(
    s,
    `camera solve: ${num(sparse.total_points)} points, ${n} cameras (green path, yellow = view direction) · ` +
      "no trained splat yet",
  );
}

// --- Gaussian splats -----------------------------------------------------------------------------

/**
 * Fetch a splat file with progress. Resolves to its bytes; rejects with an Error whose message
 * says why in words (the HTTP status and the API's own message when it sent one).
 */
async function fetchSplat(url, signal, onProgress) {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && body.error) message = `${body.error.message} (${res.status} ${body.error.code})`;
    } catch {
      // not JSON: keep the status line
    }
    throw new Error(message);
  }
  const total = Number(res.headers.get("Content-Length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  // A compressed answer (a proxy's gzip) announces its encoded length and streams more bytes than
  // that; collect chunks rather than trusting the length, and call only a short plain answer cut off.
  const encoded = Boolean(res.headers.get("Content-Encoding"));
  const chunks = [];
  const reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  if (!encoded && got < total) throw new Error(`the download stopped after ${got} of ${total} bytes`);
  if (chunks.length === 1) return chunks[0];
  const bytes = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) {
    bytes.set(c, at);
    at += c.length;
  }
  return bytes;
}

const NO_WEBGL = "Turn on hardware acceleration in the browser or try another browser, then retry.";
const FETCH_HINT = "Check the connection and that the server is still running, then retry.";
const DECODE_HINT = "The file may be damaged or incomplete; retry, or use the other file if offered.";
const hint = (e) => (e && e.kind === "decode" ? DECODE_HINT : FETCH_HINT);

/**
 * Show a failure when the browser drops this view's WebGL context (a GPU reset, too little graphics
 * memory). Detached views are ignored: release() forces their context loss on purpose. Returns the
 * function that removes the listener.
 */
function watchContext(s, renderer, view, item) {
  const canvas = renderer.domElement;
  const lost = (e) => {
    e.preventDefault();
    if (s.disposed || s.view !== view) return;
    dropView(s); // stops drawing and aborts a download still running
    failView(
      s,
      item,
      `The browser lost the WebGL context while drawing ${item.label} (a graphics reset or too little ` +
        `graphics memory). Retry to draw it again${item.sog && s.fullPly ? ", or show the smaller viewing copy" : ""}.`,
    );
  };
  canvas.addEventListener("webglcontextlost", lost);
  return () => canvas.removeEventListener("webglcontextlost", lost);
}

/**
 * The file to draw for one splat: its SOG viewing copy (pipeline/splat_view.py: quantised, base
 * colours only, many times smaller) unless the viewer asked for full PLYs, else the PLY itself.
 */
function splatSource(s, item) {
  return item.sog && !s.fullPly ? { ...item, url: item.sog.url, file: item.sog.file, bytes: item.sog.bytes, copy: true } : item;
}

/**
 * Draw one splat with Spark (sparkjs.dev, three.js) inside the stage, after the previous view is
 * released (two 200 MB scenes never sit in memory together). `item` is {url, file, label, bytes,
 * sog?: {url, file}}; with `sog` the viewing copy loads first, and the PLY when the copy fails.
 * `cam` is {p, look, span, up}. Spark reads both PLY (spherical harmonics up to degree 3) and SOG.
 */
async function showSplat(s, item) {
  const { cam, home = cam } = item;
  const first = splatSource(s, item);
  const token = ++s.token; // every earlier load (another tab, the other quality) is stale from here
  setMsg(s, null);
  setBusy(s, true);
  renderQualitySwitch(s, item, "loading");
  announce(s, `Loading ${item.label}${first.copy ? " (viewing copy)" : ""} …`);
  setHud(s, `loading ${item.label} …`);
  await dropView(s);
  if (!s.live(token)) return;
  let Spark;
  try {
    Spark = await import("@sparkjsdev/spark");
  } catch (e) {
    if (!s.live(token)) return;
    failView(s, item, `Could not load the splat viewer library (Spark) from cdn.jsdelivr.net: ${readable(e)}. ${FETCH_HINT}`);
    return;
  }
  if (!s.live(token)) return;

  const host = document.createElement("div");
  host.className = "rv-canvas";
  s.viewEl.appendChild(host);
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: false });
  } catch (e) {
    host.remove();
    failView(s, item, `Could not start WebGL to draw ${item.label}: ${readable(e)}. ${NO_WEBGL}`);
    return;
  }
  renderer.setPixelRatio(matchMedia("(pointer: coarse)").matches ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
  camera.up.fromArray(home.up || [0, -1, 0]); // COLMAP frames: picture-up is -y unless the solve says otherwise
  camera.position.fromArray(cam.p);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.fromArray(cam.look);
  controls.update();
  const spark = new Spark.SparkRenderer({ renderer });
  scene.add(spark);
  const resize = () => {
    const w = host.clientWidth || 1;
    const h = host.clientHeight || 1;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();
  const abort = new AbortController();
  const stop = () => abort.abort();
  s.signal.addEventListener("abort", stop, { once: true });
  let mesh = null;
  const view = {
    camera,
    controls,
    detach() {
      abort.abort(); // a superseded download stops here
      s.signal.removeEventListener("abort", stop);
      unwatch();
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      host.remove();
    },
    async release() {
      for (const o of [mesh, spark]) {
        try {
          if (o && typeof o.dispose === "function") o.dispose();
        } catch {
          // freed already
        }
      }
      renderer.dispose();
      try {
        renderer.forceContextLoss();
      } catch {
        // the context is gone already
      }
    },
  };
  const unwatch = watchContext(s, renderer, view, item);
  s.view = view;
  const alive = () => s.live(token) && s.view === view;

  const load = async (src) => {
    const size = typeof src.bytes === "number" ? `, ${(src.bytes / 1e6).toFixed(0)} MB` : "";
    let shown = -1;
    setHud(s, `loading ${src.label} (${src.file}${size}) …`);
    const bytes = await fetchSplat(src.url, abort.signal, (share) => {
      const whole = Math.floor(100 * share);
      if (whole === shown || !alive()) return;
      shown = whole;
      setHud(s, `loading ${src.label} (${src.file}${size}) … ${whole} %`);
    });
    if (!alive()) return null;
    setHud(s, `processing ${src.label} …`);
    const made = new Spark.SplatMesh({ fileBytes: bytes, fileName: src.file });
    try {
      await made.initialized;
    } catch (e) {
      made.dispose();
      const err = new Error(`the file downloaded but could not be read as a splat (${readable(e)})`);
      err.kind = "decode";
      throw err;
    }
    if (!alive()) {
      made.dispose();
      return null;
    }
    return made;
  };

  let used = first;
  try {
    mesh = await load(first);
  } catch (e) {
    if (!alive() || abort.signal.aborted) return; // a tab switch, the quality switch or the disposer
    console.warn(`viewer: ${first.file}`, e);
    if (!first.copy) {
      dropView(s);
      failView(s, item, `Could not load ${first.file}: ${readable(e)}. ${hint(e)}`);
      return;
    }
    used = { ...item, copy: false }; // the viewing copy failed: the PLY is still there
    renderQualitySwitch(s, item, "fallback");
    announce(s, `The viewing copy ${first.file} could not be loaded; loading ${used.file} instead …`);
    try {
      mesh = await load(used);
    } catch (e2) {
      if (!alive() || abort.signal.aborted) return;
      dropView(s);
      failView(s, item, `Could not load ${first.file} (${readable(e)}) or ${used.file}: ${readable(e2)}. ${hint(e2)}`);
      return;
    }
  }
  if (!mesh || !alive()) return;
  scene.add(mesh);
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  s.nav.setView({ camera, controls, speed: 0.25 * (home.span || 1) }, home);
  s.msgFocusParked = null;
  setBusy(s, false);
  setHud(s, used.copy ? `${item.label} · viewing copy (${used.file}, base colours)` : item.label);
  announce(s, `Showing ${item.label}${used.copy ? " (viewing copy)" : ""}.`);
  renderQualitySwitch(s, item, "shown", used);
}

function setQuality(s, full) {
  s.fullPly = full;
  if (s.redraw) s.redraw();
}

/**
 * A panel switch between the SOG viewing copies and the full PLYs (view-dependent colour), shown
 * from the start of every load of a splat with a copy. `state` is loading, fallback (the copy
 * failed, the PLY is loading), shown (with `used`, the file drawn) or failed. The button is updated
 * in place, so it keeps focus; a click during a slow load cancels that load.
 */
function renderQualitySwitch(s, item, state, used) {
  if (s.disposed) return;
  let box = s.panelEl.querySelector(".rv-quality");
  if (!item.sog) {
    if (box) box.hidden = true;
    return;
  }
  if (!box) {
    box = document.createElement("section");
    box.className = "rv-sec rv-quality";
    box.innerHTML = `<h3 class="rv-h">3D file</h3><div class="rv-note"></div><button type="button" class="rv-quality-toggle"></button>`;
    box.querySelector("button").addEventListener("click", (e) => {
      if (e.currentTarget.dataset.action === "copy-again") s.redraw?.();
      else setQuality(s, !s.fullPly);
    });
    s.panelEl.prepend(box);
  }
  box.hidden = false;
  const PLY = "the full PLY (view-dependent colour; a large download)";
  const COPY = "the compressed viewing copy (.sog, base colours only)";
  const fell = state === "fallback" || (state === "shown" && used && !used.copy && !s.fullPly);
  const note = {
    loading: `Loading ${s.fullPly ? PLY : COPY} …`,
    fallback: "The viewing copy could not be loaded; loading the full PLY instead …",
    shown: fell ? "The viewing copy could not be loaded; showing the full PLY instead." : `Showing ${s.fullPly ? PLY : COPY}.`,
    failed: s.fullPly ? "The full PLY could not be loaded." : "Neither the viewing copy nor the full PLY could be loaded.",
  }[state];
  box.querySelector(".rv-note").textContent = note;
  const button = box.querySelector("button");
  button.dataset.action = fell && state === "shown" ? "copy-again" : "toggle";
  button.textContent = button.dataset.action === "copy-again"
    ? "Try the viewing copy again"
    : s.fullPly ? "Show the viewing copy" : "Show the full PLY";
}

// --- panel pieces --------------------------------------------------------------------------------

/** The training loss as a line (step on x, loss from 0 on y) with a hover readout. */
function lossChart(log) {
  if (!Array.isArray(log) || log.length < 2) return null;
  const pts = log
    .map((e) => (Array.isArray(e) ? e : [e && e.step, e && e.loss]))
    .filter((e) => typeof e[0] === "number" && typeof e[1] === "number");
  if (pts.length < 2) return null;
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const y1 = Math.max(...ys) || 1;
  const X = (x) => (300 * (x - x0)) / (x1 - x0 || 1);
  const Y = (y) => 85 - (80 * y) / y1;
  const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const box = document.createElement("section");
  box.className = "rv-sec";
  box.innerHTML = `<h3 class="rv-h">Training loss</h3>
    <div class="rv-loss">
      <svg viewBox="0 0 300 90" preserveAspectRatio="none" role="img"
           aria-label="training loss from ${ys[0].toFixed(3)} to ${ys[ys.length - 1].toFixed(3)}">
        <line class="rv-loss-base" x1="0" y1="85" x2="300" y2="85" vector-effect="non-scaling-stroke"/>
        <path class="rv-loss-line" d="${d}" vector-effect="non-scaling-stroke"/>
        <line class="rv-loss-cross" y1="0" y2="90" vector-effect="non-scaling-stroke" visibility="hidden"/>
      </svg>
      <span class="rv-loss-dot" hidden></span>
      <span class="rv-loss-max">${y1.toFixed(3)}</span>
    </div>
    <div class="rv-note rv-loss-read">step ${x0.toLocaleString()} → ${x1.toLocaleString()}, loss ${ys[0].toFixed(3)} → ${ys[ys.length - 1].toFixed(3)}</div>`;
  const plot = box.querySelector(".rv-loss");
  const cross = box.querySelector(".rv-loss-cross");
  const dot = box.querySelector(".rv-loss-dot");
  const read = box.querySelector(".rv-loss-read");
  const summary = read.textContent;
  plot.addEventListener("pointermove", (e) => {
    const r = plot.getBoundingClientRect();
    const at = x0 + ((e.clientX - r.left) / (r.width || 1)) * (x1 - x0);
    let best = pts[0];
    for (const p of pts) if (Math.abs(p[0] - at) < Math.abs(best[0] - at)) best = p;
    cross.setAttribute("x1", X(best[0]));
    cross.setAttribute("x2", X(best[0]));
    cross.setAttribute("visibility", "visible");
    dot.hidden = false;
    dot.style.left = `${(X(best[0]) / 300) * 100}%`;
    dot.style.top = `${(Y(best[1]) / 90) * 100}%`;
    read.textContent = `step ${best[0].toLocaleString()}: loss ${best[1].toFixed(4)}`;
  });
  plot.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    dot.hidden = true;
    read.textContent = summary;
  });
  return box;
}

/** Up to 12 images spread over `names`, each opening in the overlay. */
function framesStrip(s, title, names, src) {
  if (!Array.isArray(names) || !names.length) return null;
  const every = Math.max(1, Math.floor(names.length / 12));
  const pick = names.filter((_, i) => i % every === 0).slice(0, 12);
  const box = document.createElement("section");
  box.className = "rv-sec";
  box.innerHTML = `<h3 class="rv-h">${esc(title)}</h3><div class="rv-strip">${pick
    .map((nm) => `<img loading="lazy" decoding="async" src="${esc(src(nm))}" alt="${esc(nm)}" title="${esc(nm)}" data-big="${esc(nm)}">`)
    .join("")}</div>`;
  wireEnlarge(s, box);
  return box;
}

function appendHtml(s, html) {
  if (!s.disposed) s.panelEl.insertAdjacentHTML("beforeend", html);
}

function appendNode(s, node) {
  if (node && !s.disposed) s.panelEl.appendChild(node);
}

// --- commit --------------------------------------------------------------------------------------

/**
 * Show one commit: the panel gets its report (status, counts, step seconds, training loss, solve
 * check drops, frames), the stage its trained splat or, before training, its camera solve. A
 * commit without a report shows "no report yet". Resolves at once to a synchronous disposer; data
 * and the PLY load in the background, and the disposer may be called at any point of that.
 */
export async function showCommit({ stage, panel, commit }) {
  const s = createSession(stage, panel);
  buildStage(s);
  runPage(s, () => runCommit(s, commit), `commit ${commit}`);
  return s.dispose;
}

/**
 * Run a page's loader; when it fails (the report could not be fetched), say why with a Retry that
 * clears the panel and tabs and runs it again.
 */
function runPage(s, run, what) {
  const start = () =>
    run().catch((e) => {
      if (s.disposed) return;
      console.warn(`viewer: ${what}`, e);
      setBusy(s, false);
      const retry = () => {
        s.token++;
        dropView(s);
        s.redraw = null;
        s.sheets = [];
        s.panelEl.replaceChildren();
        s.tabsEl.replaceChildren();
        s.tabsEl.hidden = true;
        setMsg(s, null);
        start();
      };
      setMsg(s, `Could not show ${what}: ${readable(e)}. ${FETCH_HINT}`, { error: true, actions: [{ label: "Retry", run: retry }] });
      setHud(s, "");
    });
  start();
}

async function runCommit(s, commit) {
  setHud(s, "loading report …");
  const opts = { signal: s.signal };
  const [report, sparse, list] = await Promise.all([
    getJSON(`commits/${seg(commit)}`, opts).catch(unless404(null)),
    getJSON(`commits/${seg(commit)}/sparse`, opts).catch(unless404(null)),
    getJSON("commits", opts).catch(() => null), // only for has_splat; the report answers otherwise
  ]);
  if (s.disposed) return;
  if (!report) {
    appendHtml(s, section("Report", `<div class="rv-note">No report yet: the commit job has not written one.</div>`));
    setMsg(s, `No report yet for ${commit}. Its report and 3D view appear here once the commit job writes them.`);
    setHud(s, "");
    return;
  }
  renderCommitPanel(s, commit, report, sparse);
  s.nav.setTrack(captureStops(sparse));

  const summary = list && Array.isArray(list.commits) ? list.commits.find((c) => c.name === commit) : null;
  const artifact = report.artifact || {};
  const hasSplat = summary ? Boolean(summary.has_splat) : artifact.path === "splat/clean.ply";
  if (hasSplat) {
    const hasView = summary ? Boolean(summary.has_view) : Boolean(report.has_view);
    const item = {
      url: commitFile(commit, "splat/clean.ply"),
      file: "clean.ply",
      label: "trained splat",
      cam: firstCamera(sparse) || FALLBACK_CAMERA,
      bytes: artifact.size_bytes,
      sog: hasView ? { url: commitFile(commit, "splat/clean.sog"), file: "clean.sog" } : null,
    };
    s.redraw = () => draw(s, item, () => showSplat(s, item));
    s.redraw();
  } else if (sparse && firstCamera(sparse)) {
    s.redraw = () => draw(s, { label: "camera solve" }, () => showSolve(s, sparse));
    s.redraw();
  } else {
    setMsg(s, "Nothing to show yet for this commit: it has no camera solve and no trained splat.");
    setHud(s, "");
  }
}

function renderCommitPanel(s, commit, r, sparse) {
  if (typeof r.capture_warning === "string" && r.capture_warning) {
    appendHtml(s, section("Capture advice", `<div class="rv-note">${esc(r.capture_warning)}</div>`));
  }
  const geometry = r.geometry;
  if (geometry && geometry.requested !== "none") {
    appendHtml(s, section("Reconstruction", rows([
      ["geometry requested", esc(geometry.requested)],
      ["geometry used", esc(geometry.used)],
      ["frames with priors", num(geometry.prior_frames)],
      ["refined patches", num(geometry.walls?.refined_patches)],
    ]) + (geometry.warning ? `<div class="rv-note">${esc(geometry.warning)}</div>` : "")));
  }
  const steps = r.steps && typeof r.steps === "object" ? r.steps : {};
  const secs = (name) => {
    const st = steps[name];
    if (!st || typeof st.seconds !== "number") return "—";
    return st.seconds.toFixed(1) + " s" + (st.from_earlier_run ? "*" : "");
  };
  const reused = STEPS.some((name) => steps[name] && steps[name].from_earlier_run);
  appendHtml(
    s,
    section(
      "Report",
      rows([
        ["status", esc(r.status == null ? "in progress" : r.status)],
        ["video", esc(r.video_name)],
        ["duration", fixed(r.duration_s, 1, " s")],
        ["decoded frames", num(r.decoded_frames)],
        ["selected frames", num(r.selected_frames)],
        ["placed images", num(r.placed_images)],
        ["kept images", num(r.kept_images)],
        ["trained Gaussians", num(r.trained_gaussians)],
        ["cleaned Gaussians", num(r.cleaned_gaussians)],
        ...(typeof r.outside_capture_gaussians === "number"
          ? [["discarded outside capture coverage", num(r.outside_capture_gaussians)]]
          : []),
        ["run id", esc(r.run_id)],
        ["simulated", esc(r.simulated)],
      ]),
    ) +
      section(
        "Seconds per step",
        rows(STEPS.map((name) => [name, secs(name)])) +
          (reused ? `<div class="rv-note">* from the earlier run whose result was reused</div>` : ""),
      ),
  );
  appendNode(s, lossChart(r.loss_log));
  if (Array.isArray(r.dropped_names) && r.dropped_names.length) {
    appendHtml(
      s,
      section(
        `Dropped by the solve check (${r.dropped_names.length})`,
        `<div class="rv-note rv-names">${r.dropped_names.map(esc).join(", ")}</div>`,
      ),
    );
  }
  if (r.failure) {
    const f = r.failure;
    const text = typeof f === "object" ? `${f.stage ?? "?"}: ${f.description ?? f.message ?? JSON.stringify(f)}` : f;
    appendHtml(s, section("Failure", `<div class="rv-err">${esc(text)}</div>`));
  }
  appendNode(
    s,
    framesStrip(s, "Frames (scene/images)", sparse && sparse.names, (nm) => commitFile(commit, `scene/images/${seg(nm)}`)),
  );
}

// --- diff ----------------------------------------------------------------------------------------

/**
 * Show the diff of two commits: Diff / Older / Newer tabs in the stage (all in the older commit's
 * frame, starting at its first camera) and the legend, regions, alignment and check sheets in the
 * panel. A "no_diff" result shows why in plain words and the newer commit's own splat instead.
 * Resolves at once to a synchronous disposer, like showCommit.
 */
export async function showDiff({ stage, panel, older, newer }) {
  const s = createSession(stage, panel);
  buildStage(s);
  runPage(s, () => runDiff(s, older, newer), `the diff ${older} → ${newer}`);
  return s.dispose;
}

async function runDiff(s, older, newer) {
  setHud(s, "loading diff report …");
  const opts = { signal: s.signal };
  const [r, list] = await Promise.all([
    getJSON(`diffs/${seg(older)}/${seg(newer)}`, opts).catch(unless404(null)),
    getJSON("commits", opts).catch(() => null),
  ]);
  if (s.disposed) return;
  if (!r) {
    appendHtml(s, section("Diff", `<div class="rv-note">No diff of ${esc(older)} → ${esc(newer)} yet.</div>`));
    setMsg(s, `No diff of ${older} → ${newer} yet. It appears here once its diff job has run.`);
    setHud(s, "");
    return;
  }
  const isDiff = r.status === "diff";
  const newerSummary = list && Array.isArray(list.commits) ? list.commits.find((c) => c.name === newer) : null;
  const newerHasSplat = newerSummary ? Boolean(newerSummary.has_splat) : true; // unknown: try it
  renderDiffPanel(s, older, newer, r, newerHasSplat);

  let views;
  let camFrom;
  if (isDiff) {
    camFrom = older; // diff.ply and both shown copies are in the older commit's frame
    const copies = new Set(Array.isArray(r.view_files) ? r.view_files : []);
    const sog = (ply) => {
      const name = ply.replace(/\.ply$/, ".sog");
      return copies.has(name) ? { url: diffFile(older, newer, name), file: name } : null;
    };
    views = [
      {
        tab: "Diff",
        file: "diff.ply",
        url: diffFile(older, newer, "diff.ply"),
        label: "diff (in the older commit's frame)",
        sog: sog("diff.ply"),
      },
      {
        tab: `Older: ${older}`,
        file: "older_shown.ply",
        url: diffFile(older, newer, "older_shown.ply"),
        label: `${older} (older)`,
        sog: sog("older_shown.ply"),
      },
      {
        tab: `Newer: ${newer}`,
        file: "newer_aligned.ply",
        url: diffFile(older, newer, "newer_aligned.ply"),
        label: `${newer} (newer, in the older frame)`,
        sog: sog("newer_aligned.ply"),
      },
    ];
  } else {
    if (!newerHasSplat) {
      setMsg(s, `No diff: ${noDiffReason(r)}. ${newer} has no trained splat to show instead.`);
      setHud(s, "");
      return;
    }
    camFrom = newer; // its own splat, in its own frame
    views = [
      {
        tab: `Newer: ${newer}`,
        file: "clean.ply",
        url: commitFile(newer, "splat/clean.ply"),
        label: `${newer} (its own splat; no diff)`,
        sog: newerSummary && newerSummary.has_view ? { url: commitFile(newer, "splat/clean.sog"), file: "clean.sog" } : null,
      },
    ];
  }

  const sparse = await getJSON(`commits/${seg(camFrom)}/sparse`, opts).catch(unless404(null));
  if (s.disposed) return;
  const reference = Array.isArray(list?.commits) ? list.commits.find((c) => c.name === camFrom) : null;
  const recorded = !isDiff || Boolean(r.older_run && r.older_run === reference?.run_id);
  const start = firstCamera(sparse) || FALLBACK_CAMERA;
  const sheets = isDiff && recorded && Array.isArray(r.views)
    ? r.views.filter((name) => typeof name === "string" && /^[0-9]{1,12}\.png$/.test(name)).map((name) => name.slice(0, -4)) : [];
  s.nav.setTrack(recorded ? captureStops(sparse) : [], { sheets });

  // Tabs. The camera carries over between them, so Older and Newer show the same viewpoint.
  let active = -1;
  let cam = start;
  // A new tab supersedes a load still running for another one: showSplat bumps the token and drops
  // the old view, which aborts its download, so a slow earlier file never replaces the chosen one.
  const open = (i, { force = false } = {}) => {
    if (s.disposed || (!force && i === active && s.view)) return; // the active tab again only retries a failed load
    cam = s.nav.position() || cam;
    active = i;
    s.tabsEl.querySelectorAll("button").forEach((b, j) => {
      b.classList.toggle("rv-on", j === i);
      b.setAttribute("aria-selected", String(j === i));
      b.tabIndex = j === i ? 0 : -1;
    });
    const item = { ...views[i], cam, home: start };
    draw(s, item, () => showSplat(s, item));
  };
  s.redraw = () => open(active, { force: true });
  s.tabsEl.innerHTML = views
    .map((v, i) => `<button type="button" role="tab" data-i="${i}" aria-selected="false" tabindex="-1" title="${esc(v.file)}">${esc(v.tab)}</button>`)
    .join("");
  s.tabsEl.hidden = false;
  s.tabsEl.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => open(Number(b.dataset.i))));
  open(0);
}

function noDiffReason(r) {
  const reason = r.reason || (r.registration && r.registration.reason);
  return reason ? String(reason) : "the diff job recorded no reason";
}

function renderDiffPanel(s, older, newer, r, newerHasSplat) {
  const c = r.counts && typeof r.counts === "object" ? r.counts : {};
  const g = r.registration && typeof r.registration === "object" ? r.registration : {};
  const isDiff = r.status === "diff";
  appendHtml(
    s,
    section(
      "Diff",
      rows([
        ["older", commitLink(older)],
        ["newer", commitLink(newer)],
        ["status", isDiff ? "diff shown" : "no diff"],
        ["seconds (Modal)", fixed(r.seconds, 0, " s")],
      ]),
    ),
  );

  if (isDiff) {
    const regions = c.region_counts || {};
    appendHtml(
      s,
      section(
        "Legend",
        `<div class="rv-legend">
          <div><span class="rv-sw" style="background:${ADDED}"></span><span>added (in ${esc(newer)} only): ${num(regions.added)} regions, ${num(c.added)} splats</span></div>
          <div><span class="rv-sw" style="background:${REMOVED}"></span><span>removed (gone since ${esc(older)}): ${num(regions.removed)} regions, ${num(c.removed)} splats</span></div>
          ${c.appearance == null ? "" : `<div><span class="rv-sw" style="background:${APPEARANCE}"></span><span>changed appearance (same shape, new colour): ${num(regions.appearance)} regions, ${num(c.appearance)} splats</span></div>`}
          <div><span class="rv-sw" style="background:${UNFILMED}"></span><span>unfilmed (too little coverage to judge): ${num(c.unfilmed)} splats</span></div>
          <div><span class="rv-sw rv-sw-rest"></span><span>everything else: ${esc(newer)} as filmed</span></div>
        </div>
        <div class="rv-note">floaters left out: ${num(c.floaters_older)} older, ${num(c.floaters_newer)} newer</div>`,
      ),
    );
    renderRegions(s, c.regions);
  } else {
    appendHtml(
      s,
      section(
        "Why there is no diff",
        `<div class="rv-err">${esc(noDiffReason(r))}</div>
         <div class="rv-note">${
           newerHasSplat
             ? `No 3D diff was made. The newer commit's own splat is shown instead:
                <a href="${esc(commitFile(newer, "splat/clean.ply"))}" download="${esc(newer)}-clean.ply">${esc(newer)} splat (clean.ply)</a>`
             : `No 3D diff was made, and ${esc(newer)} has no trained splat to show instead.`
         }</div>`,
      ),
    );
  }

  const fine = c.fine_alignment || {};
  const placed = (r.placed && r.placed.train) || {};
  appendHtml(
    s,
    section(
      "Alignment",
      rows([
        ["older images in the joint solve", `${num(g.joint_older)} / ${num(g.older_images)}`],
        ["newer frames placed (joint solve)", num((g.placed || {}).scene_images)],
        ["camera fit error, older", pct(g.rms_older_share)],
        ["camera fit error, newer", pct(g.rms_newer_share)],
        ["fine alignment (ICP)", fine.applied ? `${(fine.turn_deg ?? 0).toFixed(2)}°` : "not needed"],
        ["older surface seen again", pct(c.seen_again_share)],
        ["… of it unchanged", pct(c.same_share)],
        ["newer splat (trained in the older frame)", num(placed.gaussians)],
        ["mapper", esc(g.mapper_used)],
      ]),
    ),
  );

  // Check sheets: only names the report lists (the API cannot list views/).
  const sheets = (isDiff && Array.isArray(r.views) ? r.views : [])
    .map((v) => String(v).replace(/^views\//, ""))
    .filter((v) => /^[0-9]{1,12}\.png$/.test(v));
  s.sheets = sheets.map((nm) => ({ src: diffFile(older, newer, `views/${nm}`), caption: `check sheet ${nm}` }));
  appendNode(s, framesStrip(s, "Check sheets (views)", sheets, (nm) => diffFile(older, newer, `views/${nm}`)));
}

/** The regions of the diff; a click points the camera at one. */
function renderRegions(s, regions) {
  if (!Array.isArray(regions) || !regions.length) return;
  const colour = { added: ADDED, removed: REMOVED, appearance: APPEARANCE };
  const box = document.createElement("section");
  box.className = "rv-sec";
  box.innerHTML = `<h3 class="rv-h">Regions</h3><ol class="rv-regions">${regions
    .map((g, i) => {
      const size = Array.isArray(g.size) ? g.size.map((v) => fixed(v, 2)).join(" × ") : "—";
      return `<li><button type="button" data-i="${i}" title="point the camera at this region">
        <span class="rv-sw" style="background:${colour[g.kind] || UNFILMED}"></span>
        <span class="rv-region-kind">${esc(g.kind)}</span>
        <span class="rv-region-meta">${num(g.gaussians)} splats · ${esc(size)}</span></button></li>`;
    })
    .join("")}</ol><div class="rv-note">size in scene units (the older commit's solve). Click one to look at it.</div>`;
  box.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => {
      const g = regions[Number(b.dataset.i)];
      if (!lookAtBox(s, g.centre, g.size)) setHud(s, "the 3D view is not ready yet");
    }),
  );
  appendNode(s, box);
}
