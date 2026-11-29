// Navigation shared by the live comparison and the standalone, redacted demo.

const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const delta = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const unit = (v) => v.map((x) => x / Math.hypot(...v));
const vector = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
const validPose = (pose) => vector(pose?.p) && vector(pose.look) && Math.hypot(...delta(pose.look, pose.p)) > 1e-6;
const keys = {
  KeyW: "forward", ArrowUp: "forward", KeyS: "back", ArrowDown: "back",
  KeyA: "left", ArrowLeft: "left", KeyD: "right", ArrowRight: "right", KeyQ: "down", KeyE: "up",
};

// The API returns flat arrays in selected-frame order. Keep the name even when some poses are invalid.
export function captureStops(sparse) {
  const { cameras = [], forward = [], names = [], up = [] } = sparse || {};
  if (![cameras, forward, names].every(Array.isArray)) return [];
  return names.flatMap((name, i) => {
    if (typeof name !== "string") return [];
    const p = cameras.slice(i * 3, i * 3 + 3);
    const direction = forward.slice(i * 3, i * 3 + 3);
    if (!vector(p) || !vector(direction) || Math.hypot(...direction) < 1e-6) return [];
    const frame = name.replace(/\.[^.]+$/, "");
    const pictureUp = Array.isArray(up) ? up.slice(i * 3, i * 3 + 3) : [];
    const roll = vector(pictureUp) && Math.hypot(...pictureUp) > 1e-6 ? unit(pictureUp) : null;
    return [{ p, look: unit(direction).map((d, k) => p[k] + d), label: `Frame ${frame}`, frame, up: roll }];
  });
}

export function captureUp(stops) {
  const axes = stops.map((s) => s.up).filter((up) => up);
  if (!axes.length) return [0, -1, 0];
  const sum = axes.reduce((a, b) => a.map((v, i) => v + b[i]), [0, 0, 0]);
  return Math.hypot(...sum) >= axes.length / 2 ? unit(sum) : axes[0];
}

export function buildTrack(stops) {
  const points = stops.filter(validPose);
  const bounds = points[0]?.p.map((_, i) => Math.max(...points.map((s) => s.p[i])) - Math.min(...points.map((s) => s.p[i])));
  const span = bounds ? Math.hypot(...bounds) : 0;
  const times = [0];
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    const distance = Math.hypot(...delta(b.p, a.p));
    const angle = Math.acos(clamp(dot(unit(delta(a.look, a.p)), unit(delta(b.look, b.p))), -1, 1));
    // Give nearly stationary pans time to play, and normalize movement by the capture's span.
    times.push(times[i - 1] + Math.max(0.04, (distance * 8) / (span || 1), (angle * 2.4)));
  }
  const elapsed = times.at(-1);
  const duration = elapsed ? clamp(elapsed, 8, 45) : 0;
  return { points, times: times.map((t) => elapsed ? t * duration / elapsed : 0), duration };
}

function blendPose(a, b, t) {
  if (t <= 0) return a;
  if (t >= 1) return b;
  const p = mix(a.p, b.p, t);
  const x = delta(a.look, a.p), y = delta(b.look, b.p);
  const left = unit(x), right = unit(y);
  const angle = Math.acos(clamp(dot(left, right), -1, 1));
  const side = right.map((v, i) => v - left[i] * Math.cos(angle));
  let heading;
  if (angle < 1e-4) heading = unit(mix(left, right, t));
  else {
    // A 180-degree turn still has a usable forward vector at the midpoint.
    const axis = Math.abs(left[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
    const cross = Math.hypot(...side) < 1e-4 ? unit(axis.map((v, i) => v - left[i] * dot(axis, left))) : unit(side);
    heading = left.map((v, i) => v * Math.cos(angle * t) + cross[i] * Math.sin(angle * t));
  }
  const distance = Math.hypot(...x) * (1 - t) + Math.hypot(...y) * t;
  return { p, look: p.map((v, i) => v + distance * heading[i]), label: (t < 0.5 ? a : b).label };
}

export function sampleTrack(track, seconds) {
  const { points, times, duration } = track;
  if (!points.length) return null;
  const t = clamp(seconds, 0, duration);
  const next = times.findIndex((at) => at > t);
  if (next < 0) return points.at(-1);
  return blendPose(points[next - 1], points[next], (t - times[next - 1]) / (times[next] - times[next - 1]));
}

export function mountNavigation(stage, surface, { reduced = matchMedia("(prefers-reduced-motion: reduce)").matches } = {}) {
  const root = document.createElement("div");
  root.className = "rv-navigation";
  root.hidden = true;
  root.innerHTML = `<div class="rv-nav-modes" role="group" aria-label="Camera controls">
      <button type="button" data-mode="orbit" aria-pressed="true">Orbit</button>
      <button type="button" data-mode="walk" aria-pressed="false">Walk</button>
      <button type="button" data-home>Reset view</button>
    </div>
    <div class="rv-nav-tour" hidden>
      <button type="button" data-play></button>
      <label class="rv-nav-range"><span data-frame></span><input type="range" min="0" step="0.01"></label>
    </div>
    <label class="rv-nav-sheets" hidden>Check-sheet camera <select></select></label>
    <div class="rv-nav-pad" role="group" aria-label="Move camera" hidden>
      <button type="button" data-move="left" aria-label="Move left">←</button>
      <button type="button" data-move="forward" aria-label="Move forward">↑</button>
      <button type="button" data-move="back" aria-label="Move backward">↓</button>
      <button type="button" data-move="right" aria-label="Move right">→</button>
      <button type="button" data-move="down" aria-label="Move down">−</button>
      <button type="button" data-move="up" aria-label="Move up">+</button>
    </div>`;
  stage.append(root);
  if (!stage.hasAttribute("tabindex")) stage.tabIndex = 0;

  const button = root.querySelector("[data-play]");
  const slider = root.querySelector("input");
  const frame = root.querySelector("[data-frame]");
  const sheet = root.querySelector("select");
  const events = new AbortController();
  const on = (el, type, handler, opts = {}) => el.addEventListener(type, handler, { ...opts, signal: events.signal });
  let track = buildTrack([]), trackLabel = "Capture path", time = 0, view = null, home = null;
  let mode = "orbit", playing = false, transition = null, request = 0, last = 0, drag = null;
  let fast = false;
  const held = new Map();

  function position() {
    if (!view) return null;
    return { p: view.camera.position.toArray(), look: view.controls.target.toArray() };
  }

  function apply(pose) {
    if (!view || !pose) return;
    view.camera.position.fromArray(pose.p);
    view.controls.target.fromArray(pose.look);
    view.controls.update();
  }

  function updateControls() {
    if (view) view.controls.enabled = mode === "orbit" && !playing && !transition;
    root.querySelector(".rv-nav-pad").hidden = mode !== "walk";
    button.textContent = playing ? "Pause" : `Play ${trackLabel.toLowerCase()}`;
  }

  function stop() {
    playing = false;
    transition = null;
    if (request) cancelAnimationFrame(request);
    request = last = 0;
    updateControls();
  }

  function setTime(seconds) {
    time = clamp(seconds, 0, track.duration);
    slider.value = time;
    const pose = sampleTrack(track, time);
    frame.textContent = pose?.label || trackLabel;
    slider.setAttribute("aria-valuetext", frame.textContent);
    return pose;
  }

  function schedule() {
    if (!request) request = requestAnimationFrame(tick);
  }

  function move(dt) {
    const { camera, controls } = view;
    const forward = camera.getWorldDirection(camera.position.clone());
    const up = camera.up.clone().normalize();
    const right = forward.clone().cross(up).normalize();
    if (mode === "walk") forward.projectOnPlane(up).normalize();
    const movement = forward.clone().set(0, 0, 0);
    const axes = { forward, back: forward.clone().negate(), right, left: right.clone().negate(), up, down: up.clone().negate() };
    for (const axis of new Set(held.values())) movement.add(axes[axis]);
    movement.normalize().multiplyScalar(view.speed * dt * (fast ? 3 : 1));
    camera.position.add(movement);
    controls.target.add(movement);
    controls.update();
  }

  function tick(now) {
    request = 0;
    if (!view) return;
    const dt = last ? Math.min((now - last) / 1000, 0.08) : 0;
    last = now;
    if (transition) {
      const t = clamp((now - transition.started) / 650, 0, 1);
      apply(blendPose(transition.from, transition.to, t * t * (3 - 2 * t)));
      if (t === 1) {
        transition = null;
        updateControls();
      }
    } else if (playing) {
      apply(setTime(time + dt));
      if (time >= track.duration) stop();
    } else if (held.size) move(dt);
    if (transition || playing || held.size) schedule();
    else last = 0;
  }

  function goTo(pose) {
    if (!view || !validPose(pose)) return false;
    held.clear();
    stop();
    const from = position();
    const distance = Math.hypot(...delta(from.p, pose.p), ...delta(from.look, pose.look));
    if (reduced || !validPose(from) || distance < 1e-6) apply(pose);
    else {
      transition = { from, to: pose, started: performance.now() };
      updateControls();
      schedule();
    }
    return true;
  }

  function interrupted() {
    if (playing || transition) stop();
  }

  function moveManually() {
    interrupted();
    sheet.value = "";
  }

  function resetView() {
    setTime(0);
    sheet.value = "";
    return goTo(home);
  }

  on(button, "click", () => {
    if (!view || !track.duration) return;
    if (playing) return stop();
    if (time >= track.duration) setTime(0);
    sheet.value = "";
    goTo(sampleTrack(track, time));
    playing = true;
    updateControls();
    schedule();
  });
  on(slider, "input", () => {
    stop();
    held.clear();
    sheet.value = "";
    apply(setTime(Number(slider.value)));
  });
  on(sheet, "change", () => {
    const i = track.points.findIndex((p) => p.frame === sheet.value);
    if (i >= 0) goTo(setTime(track.times[i]));
  });
  on(root.querySelector("[data-home]"), "click", resetView);
  for (const choice of root.querySelectorAll("[data-mode]")) {
    on(choice, "click", () => {
      interrupted();
      mode = choice.dataset.mode;
      root.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === choice)));
      updateControls();
      stage.focus({ preventScroll: true });
    });
  }

  on(surface, "pointerdown", (event) => {
    if (!view) return;
    stage.focus({ preventScroll: true });
    moveManually();
    if (mode === "walk" && event.button === 0 && event.isPrimary) {
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      surface.setPointerCapture(event.pointerId);
    }
  }, { capture: true });
  on(surface, "pointermove", (event) => {
    if (!view || drag?.id !== event.pointerId) return;
    const { camera, controls } = view;
    const direction = camera.getWorldDirection(camera.position.clone());
    const up = camera.up.clone().normalize();
    const ahead = camera.position.distanceTo(controls.target);
    direction.applyAxisAngle(up, (drag.x - event.clientX) * 0.005);
    const right = direction.clone().cross(up).normalize();
    const pitch = Math.asin(clamp(direction.dot(up), -1, 1));
    const limit = Math.PI * 0.47;
    direction.applyAxisAngle(right, clamp(pitch + (drag.y - event.clientY) * 0.005, -limit, limit) - pitch);
    controls.target.copy(camera.position).addScaledVector(direction, ahead);
    controls.update();
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  on(surface, "lostpointercapture", (event) => { if (drag?.id === event.pointerId) drag = null; });
  on(surface, "wheel", moveManually, { capture: true, passive: true });

  for (const pad of root.querySelectorAll("[data-move]")) {
    on(pad, "pointerdown", (event) => {
      if (!view || event.button !== 0) return;
      event.preventDefault();
      pad.setPointerCapture(event.pointerId);
      moveManually();
      held.set(event.pointerId, pad.dataset.move);
      schedule();
    });
    on(pad, "lostpointercapture", (event) => held.delete(event.pointerId));
    on(pad, "click", (event) => {
      if (view && event.detail === 0) {
        moveManually();
        held.set(pad, pad.dataset.move);
        move(0.15);
        held.delete(pad);
      }
    });
  }
  on(stage, "keydown", (event) => {
    if (!view || event.isComposing || event.metaKey || event.ctrlKey || event.altKey || event.target !== stage) return;
    fast = event.shiftKey;
    if (event.code === "Space" && track.duration && !event.repeat) {
      event.preventDefault();
      button.click();
    } else if (keys[event.code]) {
      event.preventDefault();
      moveManually();
      held.set(event.code, keys[event.code]);
      schedule();
    }
  });
  on(window, "keyup", (event) => {
    fast = event.shiftKey;
    held.delete(event.code);
  });
  on(stage, "focusout", (event) => {
    if (!stage.contains(event.relatedTarget)) held.clear();
  });
  on(window, "blur", () => held.clear());

  return {
    setTrack(stops, { label = "Capture path", sheets = [] } = {}) {
      stop();
      track = buildTrack(stops);
      trackLabel = label;
      slider.max = track.duration;
      slider.setAttribute("aria-label", `Scrub ${label.toLowerCase()}`);
      root.querySelector(".rv-nav-tour").hidden = !track.duration;
      setTime(0);
      const frames = new Set(track.points.map((p) => p.frame));
      const applicable = sheets.filter((s) => frames.has(s));
      sheet.replaceChildren(new Option("Choose a frame", ""), ...applicable.map((f) => new Option(f, f)));
      sheet.parentElement.hidden = !applicable.length;
      updateControls();
    },
    setView(next, reset) {
      held.clear();
      drag = null;
      stop();
      view = next;
      if (view) view.controls.enableDamping = false;
      if (reset) home = reset;
      root.hidden = !view;
      updateControls();
    },
    goTo(pose) {
      sheet.value = "";
      return goTo(pose);
    },
    goToStop(index) {
      if (!track.points[index]) return false;
      return goTo(setTime(track.times[index]));
    },
    resetView,
    position,
    stop,
    dispose() {
      stop();
      events.abort();
      root.remove();
    },
  };
}
