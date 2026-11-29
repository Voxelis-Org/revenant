// The 3D viewers of the web app: one commit (report, frames, trained splat or camera solve) and one
// diff between two commits (Diff / Older / Newer tabs, legend, regions, alignment). The shell owns
// routing and layout: it hands a viewer an empty stage and panel and calls the disposer it gets
// back before it shows anything else. Ported from scripts/viewer.html (the developer preview).

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ApiError, apiUrl, getJSON, seg } from "/api.js";

// The tints pipeline/diff.py bakes into diff.ply (GREEN, RED, the unfilmed grey); the legend must match.
const ADDED = "#1aff4d";
const REMOVED = "#ff1f33";
const UNFILMED = "#8c8c8c";
const STEPS = ["frames", "cameras", "train", "clean", "check"];
const FLY_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
const CONTROLS =
  "drag to orbit, scroll to zoom, right-drag to pan · W A S D to move, Q / E down / up, Shift faster";
// Used when a commit has a splat but no camera solve to start from: the align step centres the scene.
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

/** True while the user types into a field, so keys belong to the field and not to the 3D view. */
function typing(e) {
  const t = e.target;
  if (e.isComposing || !t || t === window || t === document) return false;
  return Boolean(t.isContentEditable || (t.closest && t.closest("input, textarea, select")));
}

function readable(e) {
  if (e == null) return "unknown error";
  if (e instanceof ApiError) return `${e.message} (${e.status ? e.status + " " : ""}${e.code})`;
  return String(e.message || e);
}

// --- one shown commit or diff --------------------------------------------------------------------

/**
 * Everything one showCommit / showDiff call owns: the abort signal for its requests, the window
 * listeners it added, the fly loop, and `view`, the 3D view drawn now ({camera, controls, detach,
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
    held: new Set(),
    flyFrame: 0,
    flyLast: 0,
    flySpeed: 1,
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
    if (s.flyFrame) cancelAnimationFrame(s.flyFrame);
    s.flyFrame = 0;
    s.held.clear();
    for (const off of s.cleanups.splice(0)) {
      try {
        off();
      } catch {
        // a listener target that is gone already
      }
    }
    dropView(s);
    stage.replaceChildren();
    panel.replaceChildren();
  };
  return s;
}

/** Stop drawing the current view now; free its GPU memory after the views dropped before it. */
function dropView(s) {
  const v = s.view;
  s.view = null;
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
  root.innerHTML = `<div class="rv-view"></div>
    <div class="rv-tabs" role="tablist" hidden></div>
    <div class="rv-msg" hidden></div>
    <div class="rv-hud"></div>
    <div class="rv-big" hidden><img alt=""><div class="rv-big-cap"></div></div>`;
  // The shell should link viewer.css; if it does not, pull it in here (inside the stage).
  const linked = [...document.querySelectorAll('link[rel="stylesheet"]')].some((l) => /\/viewer\.css(\?|$)/.test(l.href));
  if (!linked) root.insertAdjacentHTML("afterbegin", `<link rel="stylesheet" href="/viewer.css">`);
  s.stage.replaceChildren(root);
  s.viewEl = root.querySelector(".rv-view");
  s.tabsEl = root.querySelector(".rv-tabs");
  s.msgEl = root.querySelector(".rv-msg");
  s.hudEl = root.querySelector(".rv-hud");
  s.bigEl = root.querySelector(".rv-big");

  const panelRoot = document.createElement("div");
  panelRoot.className = "rv-panel";
  s.panel.replaceChildren(panelRoot);
  s.panelEl = panelRoot;

  s.bigEl.addEventListener("click", () => closeBig(s));
  s.on(window, "keydown", (e) => onKeyDown(s, e));
  s.on(window, "keyup", (e) => {
    s.held.delete(e.code);
    if (e.key === "Shift") s.held.delete("Shift");
  });
  s.on(window, "blur", () => s.held.clear());
}

function setHud(s, text) {
  if (!s.disposed) s.hudEl.textContent = text;
}

/** A centred message over the stage (null hides it); `error` styles it as a failure. */
function setMsg(s, text, { error = false } = {}) {
  if (s.disposed) return;
  s.msgEl.hidden = !text;
  s.msgEl.classList.toggle("rv-err", error);
  s.msgEl.textContent = text || "";
}

function openBig(s, src, caption) {
  s.bigEl.querySelector("img").src = src;
  s.bigEl.querySelector(".rv-big-cap").textContent = caption || "";
  s.bigEl.hidden = false;
}

function closeBig(s) {
  s.bigEl.hidden = true;
  s.bigEl.querySelector("img").removeAttribute("src");
}

/** Every `img[data-big]` under `root` opens in the stage's overlay on click. */
function wireEnlarge(s, root) {
  root.querySelectorAll("img[data-big]").forEach((im) => {
    im.addEventListener("click", () => openBig(s, im.src, im.dataset.big));
    im.addEventListener("error", () => im.classList.add("rv-missing"), { once: true });
  });
}

// --- WASD fly ------------------------------------------------------------------------------------
// W/S forward and back, A/D sideways, Q/E down and up, Shift faster. The orbit target moves with
// the camera, so dragging still orbits around what is in front of you.

function onKeyDown(s, e) {
  if (e.key === "Escape" && !s.bigEl.hidden) {
    closeBig(s);
    return;
  }
  if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Shift") s.held.add("Shift");
  if (!FLY_KEYS.has(e.code) || !s.view) return;
  s.held.add(e.code);
  e.preventDefault();
  if (!s.flyFrame) {
    s.flyLast = performance.now();
    s.flyFrame = requestAnimationFrame((t) => flyStep(s, t));
  }
}

function flyStep(s, now) {
  s.flyFrame = 0;
  if (s.disposed) return;
  const dt = Math.min(0.1, (now - s.flyLast) / 1000);
  s.flyLast = now;
  const cam = s.view && s.view.camera;
  const ctl = s.view && s.view.controls;
  const flying = [...FLY_KEYS].some((k) => s.held.has(k));
  if (cam && ctl && flying) {
    const fwd = new THREE.Vector3();
    cam.getWorldDirection(fwd);
    const up = cam.up.clone().normalize();
    const right = new THREE.Vector3().crossVectors(fwd, up).normalize();
    const move = new THREE.Vector3();
    if (s.held.has("KeyW")) move.add(fwd);
    if (s.held.has("KeyS")) move.sub(fwd);
    if (s.held.has("KeyD")) move.add(right);
    if (s.held.has("KeyA")) move.sub(right);
    if (s.held.has("KeyE")) move.add(up);
    if (s.held.has("KeyQ")) move.sub(up);
    if (move.lengthSq() > 0) {
      move.normalize().multiplyScalar(s.flySpeed * (s.held.has("Shift") ? 3 : 1) * dt);
      cam.position.add(move);
      ctl.target.add(move);
    }
  }
  if (flying && s.view) s.flyFrame = requestAnimationFrame((t) => flyStep(s, t));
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
  const half = THREE.MathUtils.degToRad((cam.fov || 50) / 2);
  const dist = Math.max(0.2, (1.2 * radius) / Math.tan(half));
  cam.position.copy(c).addScaledVector(dir, -dist);
  ctl.target.copy(c);
  ctl.update();
  return true;
}

// --- camera solve --------------------------------------------------------------------------------

/** First camera of a solve (position, a point one unit ahead) and the camera path's size. */
function firstCamera(sparse) {
  const c = sparse && sparse.cameras;
  const f = sparse && sparse.forward;
  if (!Array.isArray(c) || c.length < 3 || !Array.isArray(f) || f.length < 3) return null;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < c.length; i++) {
    lo[i % 3] = Math.min(lo[i % 3], c[i]);
    hi[i % 3] = Math.max(hi[i % 3], c[i]);
  }
  const span = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  return { p: c.slice(0, 3), look: [c[0] + f[0], c[1] + f[1], c[2] + f[2]], span };
}

/** The camera solve as coloured points, the camera path (green) and view directions (yellow). */
async function showSolve(s, sparse) {
  const token = ++s.token;
  setMsg(s, null);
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
    setMsg(s, `Could not start WebGL to draw the camera solve: ${readable(e)}`, { error: true });
    setHud(s, "camera solve not shown");
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d0f12);
  const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
  camera.up.set(0, -1, 0); // COLMAP: y points down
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
  camera.position.copy(c0.clone().sub(target).multiplyScalar(1.6).add(target));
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
  s.view = {
    camera,
    controls,
    detach() {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      host.remove();
    },
    async release() {
      for (const o of owned) o.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
  s.flySpeed = 0.25 * (firstCamera(sparse)?.span || 1); // the camera path's size per 4 s
  setHud(
    s,
    `camera solve: ${num(sparse.total_points)} points, ${n} cameras (green path, yellow = view direction) · ` +
      `no trained splat yet · ${CONTROLS}`,
  );
}

// --- Gaussian splats -----------------------------------------------------------------------------

/**
 * Why a splat download failed, in words: GET the URL again and stop at the headers (the body is
 * aborted, so a 200 MB file is not fetched twice). GaussianSplats3D replaces the HTTP error with
 * "Could not load file", so this is the only place the status and the API's message come from.
 */
async function whyDownloadFailed(url, signal) {
  const probe = new AbortController();
  const stop = () => probe.abort();
  signal.addEventListener("abort", stop, { once: true });
  try {
    const res = await fetch(url, { signal: probe.signal });
    if (res.ok) return "the file downloaded but could not be read as a splat PLY";
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && body.error) message = `${body.error.message} (${res.status} ${body.error.code})`;
    } catch {
      // not JSON: keep the status line
    }
    return message;
  } catch (e) {
    return `the server did not answer (${readable(e)})`;
  } finally {
    signal.removeEventListener("abort", stop);
    probe.abort();
  }
}

/**
 * Load one PLY into a new GaussianSplats3D viewer inside the stage, after the previous view is
 * released (two 200 MB scenes never sit in memory together). `cam` is {p, look, span}.
 */
async function showSplat(s, { url, file, label, cam, bytes }) {
  const token = ++s.token;
  setMsg(s, null);
  const size = typeof bytes === "number" ? `, ${(bytes / 1e6).toFixed(0)} MB` : "";
  setHud(s, `loading ${label} (${file}${size}) …`);
  await dropView(s);
  if (!s.live(token)) return;
  let GS;
  try {
    GS = await import("@mkkellogg/gaussian-splats-3d");
  } catch (e) {
    if (!s.live(token)) return;
    setMsg(s, `Could not load the splat viewer library from cdn.jsdelivr.net: ${readable(e)}`, { error: true });
    setHud(s, `${label} not shown`);
    return;
  }
  if (!s.live(token)) return;

  // GaussianSplats3D 0.4.7 ends dispose() with document.body.removeChild(rootElement), which throws
  // for a root inside the page. Everything it owns is freed before that line, so release() below
  // swallows that error; the host element is ours and removed by detach().
  const host = document.createElement("div");
  host.className = "rv-canvas";
  s.viewEl.appendChild(host);
  let viewer;
  try {
    viewer = new GS.Viewer({
      rootElement: host,
      cameraUp: [0, -1, 0],
      initialCameraPosition: cam.p,
      initialCameraLookAt: cam.look,
      sharedMemoryForWorkers: false,
      gpuAcceleratedSort: false,
    });
  } catch (e) {
    host.remove();
    setMsg(s, `Could not start WebGL to draw ${label}: ${readable(e)}`, { error: true });
    setHud(s, `${label} not shown`);
    return;
  }
  // The viewer's own hotkeys (I info, P points, O orthographic, C, U, F, G, + / -, arrows) listen on
  // window; re-add them so they ignore typing in the shell's fields and browser shortcuts.
  const builtIn = viewer.keyDownListener;
  let filtered = null;
  if (typeof builtIn === "function") {
    window.removeEventListener("keydown", builtIn);
    filtered = (e) => {
      if (!typing(e) && !e.ctrlKey && !e.metaKey && !e.altKey && viewer.camera && viewer.splatMesh) builtIn(e);
    };
    window.addEventListener("keydown", filtered);
  }
  let processing = false;
  let loading = null;
  const view = {
    get camera() {
      return viewer.camera;
    },
    get controls() {
      return viewer.controls;
    },
    detach() {
      if (filtered) window.removeEventListener("keydown", filtered);
      filtered = null;
      viewer.stop();
      host.remove();
    },
    async release() {
      // A scene that finished downloading is being built in a worker; disposing under it throws
      // inside the library, so let the build finish first. A download in progress is aborted.
      if (processing && loading) await loading.catch(() => {});
      const renderer = viewer.renderer;
      try {
        await viewer.dispose();
      } catch {
        // see the note above: the root element is not a child of <body>
      }
      try {
        if (renderer) renderer.forceContextLoss();
      } catch {
        // the context is gone already
      }
    },
  };
  s.view = view;
  s.flySpeed = 0.25 * (cam.span || 1); // the camera path's size per 4 s

  let shown = -1;
  const PROCESSING = GS.LoaderStatus ? GS.LoaderStatus.Processing : 1;
  const onProgress = (percent, _label, status) => {
    if (!s.live(token)) return;
    if (status === PROCESSING) {
      if (!processing) setHud(s, `processing ${label} …`);
      processing = true;
      return;
    }
    const whole = typeof percent === "number" ? Math.floor(percent) : null;
    if (whole === shown) return;
    shown = whole;
    setHud(s, `loading ${label} (${file}${size}) … ${whole == null ? "" : whole + " %"}`);
  };
  try {
    loading = viewer.addSplatScene(url, { format: GS.SceneFormat.Ply, showLoadingUI: true, progressiveLoad: false, onProgress });
    await loading;
  } catch (e) {
    if (!s.live(token) || s.view !== view) return; // aborted by a tab switch or the disposer
    const why = await whyDownloadFailed(url, s.signal);
    if (!s.live(token) || s.view !== view) return;
    dropView(s);
    setMsg(s, `Could not load ${file}: ${why}.`, { error: true });
    setHud(s, `${label} not shown`);
    console.warn(`viewer: ${file}`, e);
    return;
  }
  if (!s.live(token) || s.view !== view) return;
  processing = false;
  viewer.start();
  setHud(s, `${label} · ${CONTROLS}`);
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
  runCommit(s, commit).catch((e) => {
    if (s.disposed) return;
    console.warn("viewer: commit", e);
    setMsg(s, `Could not show commit ${commit}: ${readable(e)}`, { error: true });
    setHud(s, "");
  });
  return s.dispose;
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

  const summary = list && Array.isArray(list.commits) ? list.commits.find((c) => c.name === commit) : null;
  const artifact = report.artifact || {};
  const hasSplat = summary ? Boolean(summary.has_splat) : artifact.path === "splat/clean.ply";
  if (hasSplat) {
    await showSplat(s, {
      url: commitFile(commit, "splat/clean.ply"),
      file: "clean.ply",
      label: "trained splat",
      cam: firstCamera(sparse) || FALLBACK_CAMERA,
      bytes: artifact.size_bytes,
    });
  } else if (sparse && firstCamera(sparse)) {
    await showSolve(s, sparse);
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
  runDiff(s, older, newer).catch((e) => {
    if (s.disposed) return;
    console.warn("viewer: diff", e);
    setMsg(s, `Could not show the diff ${older} → ${newer}: ${readable(e)}`, { error: true });
    setHud(s, "");
  });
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
    views = [
      { tab: "Diff", file: "diff.ply", url: diffFile(older, newer, "diff.ply"), label: "diff (in the older commit's frame)" },
      { tab: `Older: ${older}`, file: "older_shown.ply", url: diffFile(older, newer, "older_shown.ply"), label: `${older} (older)` },
      {
        tab: `Newer: ${newer}`,
        file: "newer_aligned.ply",
        url: diffFile(older, newer, "newer_aligned.ply"),
        label: `${newer} (newer, in the older frame)`,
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
      },
    ];
  }

  const sparse = await getJSON(`commits/${seg(camFrom)}/sparse`, opts).catch(unless404(null));
  if (s.disposed) return;
  const start = firstCamera(sparse) || FALLBACK_CAMERA;

  // Tabs. The camera carries over between them, so Older and Newer show the same viewpoint.
  let active = -1;
  const open = (i) => {
    if (s.disposed || (i === active && s.view)) return; // the active tab again only retries a failed load
    let cam = start;
    if (active >= 0 && s.view && s.view.camera && s.view.controls) {
      const p = s.view.camera.position;
      const t = s.view.controls.target;
      cam = { p: [p.x, p.y, p.z], look: [t.x, t.y, t.z], span: start.span };
    }
    active = i;
    s.tabsEl.querySelectorAll("button").forEach((b, j) => {
      b.classList.toggle("rv-on", j === i);
      b.setAttribute("aria-selected", String(j === i));
    });
    showSplat(s, { ...views[i], cam }).catch((e) => {
      if (!s.disposed) setMsg(s, `Could not show ${views[i].file}: ${readable(e)}`, { error: true });
    });
  };
  s.tabsEl.innerHTML = views
    .map((v, i) => `<button type="button" role="tab" data-i="${i}" title="${esc(v.file)}">${esc(v.tab)}</button>`)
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
  appendNode(s, framesStrip(s, "Check sheets (views)", sheets, (nm) => diffFile(older, newer, `views/${nm}`)));
}

/** The regions of the diff; a click points the camera at one. */
function renderRegions(s, regions) {
  if (!Array.isArray(regions) || !regions.length) return;
  const colour = { added: ADDED, removed: REMOVED };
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
