// Public 3D diff viewer. The page supplies the scene directory in data-assets.
// Spark draws the SOG layers; navigation.js adds Orbit, Walk and the capture path.

import { mountNavigation } from "./3d/navigation.js";

const LAYERS = { diff: "Diff", before: "Before (first video)", after: "After (second video, aligned)" };

function mountViewer(room) {
  const el = {
    stage: room.querySelector(".room-stage"),
    host: room.querySelector(".room-canvas"),
    preview: room.querySelector(".room-preview"),
    launch: room.querySelector(".room-launch"),
    load: room.querySelector(".room-launch button"),
    layers: room.querySelector(".layers"),
    tools: room.querySelector("[data-room-tools]"),
    hint: room.querySelector(".room-hint"),
    status: room.querySelector(".room-status"),
    statusText: room.querySelector(".room-status p"),
    bar: room.querySelector(".progress span"),
    notice: room.querySelector(".room-notice"),
    noticeText: room.querySelector(".room-notice p"),
    retry: room.querySelector(".room-notice button"),
    viewpoints: room.querySelector(".chips"),
    regions: room.querySelector("[data-regions]"),
    more: room.querySelector(".more-regions ol"),
    moreSummary: room.querySelector(".more-regions summary"),
  };

  const state = { THREE: null, Spark: null, view: null, mesh: null, layer: "diff", token: 0, bytes: new Map(), box: null };
  const assets = new URL(el.stage.dataset.assets, document.baseURI);
  el.stage.tabIndex = 0;

  const readable = (e) => (e && e.message ? e.message : String(e));
  const fmt = (n) => Number(n).toLocaleString("en-US");

  function status(text, share = null) {
    el.status.hidden = text == null;
    if (text != null) el.statusText.textContent = text;
    el.bar.parentElement.hidden = share == null;
    if (share != null) el.bar.style.width = `${Math.round(100 * share)}%`;
  }

  function fail(text) {
    status(null);
    el.noticeText.textContent = text;
    el.notice.hidden = false;
    if (document.activeElement === document.body) el.retry.focus({ preventScroll: true });
  }

  async function json(name) {
    const res = await fetch(new URL(name, assets));
    if (!res.ok) throw new Error(`${name}: ${res.status} ${res.statusText}`);
    return res.json();
  }

  /** The SOG bytes of one layer, with download progress; kept so switching back is instant. */
  async function download(file, label, token) {
    if (state.bytes.has(file)) return state.bytes.get(file);
    const res = await fetch(new URL(file, assets));
    if (!res.ok) throw new Error(`${file}: ${res.status} ${res.statusText}`);
    const total = Number(res.headers.get("Content-Length")) || 0;
    const chunks = [];
    let got = 0;
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      if (token === state.token) status(`Loading ${label} … ${(got / 1e6).toFixed(1)} MB`, total ? Math.min(1, got / total) : null);
    }
    const bytes = new Uint8Array(got);
    let at = 0;
    for (const c of chunks) {
      bytes.set(c, at);
      at += c.length;
    }
    state.bytes.set(file, bytes);
    return bytes;
  }

  function startView(scene) {
    const { THREE } = state;
    const renderer = new THREE.WebGLRenderer({ antialias: false });
    renderer.setPixelRatio(matchMedia("(pointer: coarse)").matches ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    el.host.appendChild(renderer.domElement);
    const world = new THREE.Scene();
    world.background = new THREE.Color(0x0b0908);
    const first = scene.viewpoints[0];
    const camera = new THREE.PerspectiveCamera(Math.min(70, first.fov_y_deg || 60), 1, 0.01, 500);
    camera.up.fromArray(scene.up);
    camera.position.fromArray(first.position);
    const controls = new state.OrbitControls(camera, renderer.domElement);
    controls.target.fromArray(first.look);
    controls.update();
    const spark = new state.Spark.SparkRenderer({ renderer });
    world.add(spark);
    const render = () => {
      controls.update();
      renderer.render(world, camera);
    };
    let rendering = false;
    const resize = () => {
      const { clientWidth: width, clientHeight: height } = el.host;
      const visible = width > 0 && height > 0;
      if (rendering !== visible) {
        rendering = visible;
        renderer.setAnimationLoop(visible ? render : null);
        if (!visible) state.nav?.stop();
      }
      if (!visible) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };
    new ResizeObserver(resize).observe(el.host);
    resize();
    renderer.domElement.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      state.token++;
      el.preview.hidden = false;
      el.layers.hidden = el.tools.hidden = el.hint.hidden = true;
      delete el.stage.dataset.ready;
      el.retry.textContent = "Reload page";
      el.retry.onclick = () => location.reload();
      fail("The browser dropped the 3D view. Reload the page to try again.");
    });
    return { renderer, world, camera, controls, speed: 0.8 };
  }

  async function showLayer(layer, scene) {
    const token = ++state.token;
    state.layer = layer;
    for (const b of el.layers.querySelectorAll("[data-layer]")) b.setAttribute("aria-pressed", String(b.dataset.layer === layer));
    el.notice.hidden = true;
    status(`Loading ${LAYERS[layer]} …`);
    const { file } = scene.files[layer];
    let mesh;
    try {
      const bytes = await download(file, LAYERS[layer], token);
      if (token !== state.token) return;
      status(`Preparing ${LAYERS[layer]} …`);
      mesh = new state.Spark.SplatMesh({ fileBytes: bytes.slice(), fileName: file });
      await mesh.initialized;
      if (token !== state.token) return mesh.dispose();
      if (state.mesh) {
        state.view.world.remove(state.mesh);
        state.mesh.dispose();
      }
      state.mesh = mesh;
      state.view.world.add(mesh);
      el.preview.hidden = true;
      el.layers.hidden = el.tools.hidden = el.hint.hidden = false;
      el.stage.dataset.ready = "";
      if (document.activeElement === document.body) el.stage.focus({ preventScroll: true });
      status(null);
    } catch (e) {
      mesh?.dispose();
      if (token === state.token) fail(`Could not load ${file}: ${readable(e)}. Check the connection and retry.`);
    }
  }

  /** A pose that frames a region from the current viewing direction. */
  function frame(region) {
    const { camera, controls } = state.view;
    const dir = controls.target.clone().sub(camera.position).normalize();
    const radius = Math.max(0.35, Math.hypot(...region.size) / 2);
    const distance = (radius * 1.4) / Math.tan((camera.fov * Math.PI) / 360);
    const centre = new state.THREE.Vector3().fromArray(region.centre);
    return { p: centre.clone().addScaledVector(dir, -distance).toArray(), look: region.centre };
  }

  function outline(region) {
    const { THREE } = state;
    if (state.box) {
      state.view.world.remove(state.box);
      state.box.geometry.dispose();
    }
    const box = new THREE.Box3(new THREE.Vector3().fromArray(region.box_min), new THREE.Vector3().fromArray(region.box_max));
    const colour = region.kind === "added" ? 0x46f36e : 0xff3349;
    state.box = new THREE.Box3Helper(box, colour);
    state.view.world.add(state.box);
  }

  function regionItem(region) {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = `region ${region.kind}`;
    const title = document.createElement("strong");
    title.textContent = region.label;
    const meta = document.createElement("span");
    meta.textContent = `${region.kind} · ${fmt(region.gaussians)} Gaussians`;
    button.append(title, meta);
    if (region.note) button.title = region.note;
    button.addEventListener("click", () => {
      if (!state.view) return;
      outline(region);
      state.nav.goTo(frame(region));
      el.stage.focus({ preventScroll: true });
    });
    li.append(button);
    return li;
  }

  function fillPanel(scene, regions) {
    const named = regions.filter((r) => r.named);
    const rest = regions.filter((r) => !r.named);
    el.regions.replaceChildren(...named.map(regionItem));
    el.more.replaceChildren(...rest.map(regionItem));
    el.moreSummary.textContent = `${rest.length} other flagged regions (unidentified)`;
    el.viewpoints.replaceChildren(
      ...scene.viewpoints.map((v, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = v.label;
        b.title = `Camera ${v.image} of the first video`;
        b.addEventListener("click", () => state.view && (i === 0 ? state.nav.resetView() : state.nav.goTo({ p: v.position, look: v.look })));
        return b;
      }),
    );
  }

  async function start() {
    el.launch.hidden = true;
    el.notice.hidden = true;
    status("Loading the run …");
    const files = Promise.all([json("scene.json"), json("regions.json")]).catch(e => {
      throw new Error(`Could not read the run files: ${readable(e)}.`);
    });
    const runtime = Promise.all([
      import("three"),
      import("three/addons/controls/OrbitControls.js"),
      import("@sparkjsdev/spark"),
    ]).catch(e => {
      throw new Error(`Could not load the splat viewer from cdn.jsdelivr.net: ${readable(e)}.`);
    });
    let scene;
    try {
      const [[manifest, { regions }], [THREE, controls, Spark]] = await Promise.all([files, runtime]);
      scene = manifest;
      fillPanel(scene, regions);
      Object.assign(state, { THREE, OrbitControls: controls.OrbitControls, Spark });
    } catch (e) {
      return fail(readable(e));
    }
    try {
      state.view = startView(scene);
    } catch (e) {
      return fail(`Could not start WebGL: ${readable(e)}. Turn on hardware acceleration or try another browser.`);
    }
    const first = scene.viewpoints[0];
    state.nav = mountNavigation(el.stage, el.host);
    state.nav.setView(state.view, { p: first.position, look: first.look });
    state.nav.setTrack(scene.track, { label: "Capture path" });
    for (const b of el.layers.querySelectorAll("[data-layer]")) {
      b.addEventListener("click", () => b.dataset.layer !== state.layer && showLayer(b.dataset.layer, scene));
    }
    el.stage.addEventListener("keydown", (e) => {
      const key = { Digit1: "diff", Digit2: "before", Digit3: "after" }[e.code];
      if (key && e.target === el.stage && key !== state.layer) showLayer(key, scene);
    });
    el.retry.onclick = () => showLayer(state.layer, scene);
    await showLayer("diff", scene);
  }

  let started = false;
  function launch() {
    if (started) return;
    started = true;
    start();
  }

  el.retry.onclick = start;
  el.load.addEventListener("click", launch);
  return launch;
}

const viewers = new Map(
  Array.from(document.querySelectorAll("[data-room-viewer]"), room => [room.id, mountViewer(room)]),
);
const openers = Array.from(document.querySelectorAll("[data-open-viewer]"));

function revealViewer(id) {
  for (const button of openers) {
    const target = button.getAttribute("aria-controls");
    document.getElementById(target).hidden = target !== id;
    button.setAttribute("aria-expanded", String(target === id));
  }
  return document.getElementById(id);
}

for (const button of openers) {
  const id = button.getAttribute("aria-controls");
  button.addEventListener("click", () => {
    const room = revealViewer(id);
    viewers.get(id)();
    history.replaceState(history.state, "", `#${id}`);
    room.querySelector(".room-stage").focus({ preventScroll: true });
    room.scrollIntoView();
  });
  button.disabled = false;
}

const linkedRoom = openers.find(button => `#${button.getAttribute("aria-controls")}` === location.hash);
if (linkedRoom) revealViewer(linkedRoom.getAttribute("aria-controls")).scrollIntoView();
