// The Revenant web app (docs/web.md): a small client-side router over the API (docs/api.md).
// Every request goes through /api.js. Server strings reach the page only as text nodes (`h`
// below never parses HTML). The 3D viewers live in /viewer.js, imported only on /c and /d, so
// the places pages keep working when three.js cannot load from the CDN.

import { ApiError, getJSON, sendJSON, seg, uploadVideo } from "/api.js";

const NAME = /^[a-z0-9][a-z0-9_-]{0,63}$/; // Commit_Name, also the place name rule
const MAX_UPLOAD = 2 * 1024 ** 3; // the server's default upload limit, 2 GiB (docs/api.md)
const SPEND_COMMAND = "REVENANT_APPROVED_SPEND=1 uv run revenant serve";
const SPEND_ADVICE = `start the server with ${SPEND_COMMAND}`;
const ACTIVE = new Set(["queued", "running"]);
const PLACE_POLL_MS = 3000;
const JOB_POLL_MS = 2000;

const routeEl = document.getElementById("route");
const stageEl = document.getElementById("stage");
const panelEl = document.getElementById("panel");
const serverStateEl = document.getElementById("server-state");

// --- DOM helpers ----------------------------------------------------------------------------------

/** An element with attributes, `on<event>` listeners and children (strings become text nodes). */
function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = el.defaultChecked = Boolean(v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  return add(el, kids);
}

function add(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
  return el;
}

/** Replace the children of `el` (nested arrays flattened, as in `h`). */
function fill(el, ...kids) {
  el.replaceChildren();
  return add(el, kids);
}

const href = {
  place: (p) => `/p/${seg(p)}`,
  commit: (c) => `/c/${seg(c)}`,
  diff: (o, n) => `/d/${seg(o)}/${seg(n)}`,
  job: (id) => `/j/${seg(id)}`,
};

// --- formatting -----------------------------------------------------------------------------------

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v) => (isNum(v) ? v.toLocaleString("en-US") : "—");
const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;
const label = (s) => String(s ?? "unknown").replace(/_/g, " ");
const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function sentence(s) {
  const t = capital(String(s ?? "").trim());
  return !t || /[.!?]$/.test(t) ? t : `${t}.`;
}

function when(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function secondsBetween(a, b) {
  const t0 = Date.parse(a ?? "");
  const t1 = b ? Date.parse(b) : Date.now();
  return Number.isNaN(t0) || Number.isNaN(t1) ? null : Math.max(0, (t1 - t0) / 1000);
}

function duration(s) {
  if (!isNum(s)) return "—";
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

function bytes(n) {
  if (!isNum(n)) return "—";
  return n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(2)} GiB` : `${(n / 1024 ** 2).toFixed(1)} MiB`;
}

function failureText(f) {
  if (typeof f === "string") return f;
  if (f && typeof f === "object") {
    const text = [f.stage, f.description || f.message].filter((x) => typeof x === "string" && x).join(": ");
    if (text) return text;
  }
  return "the run failed; its job log has the details";
}

/** A readable sentence for an error from the API, the network or the browser. Never raw JSON. */
function errorText(err) {
  if (err instanceof ApiError) {
    const msg = err.message || `the server answered ${err.status}`;
    switch (err.code) {
      case "spend_not_approved":
        return `This server does not accept paid jobs (${msg}). To allow them, ${SPEND_ADVICE}.`;
      case "job_limit":
        return `This server has accepted all the jobs it may (${msg}). Restart it to accept more; --max-jobs sets the limit.`;
      case "too_large":
        return `The video is too large: ${sentence(msg)}`;
      case "network":
        return (
          "The connection closed before the server answered. A refused upload can look like this: " +
          "check that the server accepts jobs and that the commit name is free."
        );
      default:
        return sentence(msg);
    }
  }
  if (err instanceof TypeError && /fetch|network|load failed/i.test(err.message || "")) {
    return "The server did not answer. Is uv run revenant serve still running?";
  }
  return sentence(err && err.message ? err.message : String(err));
}

const isAbort = (err) => err && err.name === "AbortError";
const errorBox = (err) => h("p", { class: "error box", role: "alert" }, errorText(err));

function say(el, text, kind = "") {
  el.className = `form-msg${kind ? " " + kind : ""}`;
  fill(el, text);
}

// --- shared pieces --------------------------------------------------------------------------------

function tone(state) {
  if (state === "completed" || state === "succeeded") return "ok";
  if (state === "failed") return "bad";
  if (state === "running") return "live";
  if (state === "pending" || state === "queued") return "wait";
  return "part"; // a Report status between steps, e.g. cameras_done
}

const badge = (state) => h("span", { class: `badge ${tone(state)}` }, label(state));

function crumbs(parts) {
  return h(
    "nav",
    { class: "crumbs", "aria-label": "Breadcrumb" },
    parts.map(([text, link], i) => [
      i ? h("span", { class: "sep", "aria-hidden": "true" }, "/") : null,
      link ? h("a", { href: link }, text) : h("span", { "aria-current": "page" }, text),
    ]),
  );
}

function legend() {
  return h(
    "ul",
    { class: "legend" },
    h("li", {}, h("span", { class: "swatch added" }), h("b", {}, "Added"), "in the newer commit only"),
    h("li", {}, h("span", { class: "swatch removed" }), h("b", {}, "Removed"), "gone since the older commit"),
    h("li", {}, h("span", { class: "swatch unfilmed" }), h("b", {}, "Unfilmed"), "the newer video never looked there"),
  );
}

const emptyStage = (title, text, extra) => h("div", { class: "empty" }, h("h1", {}, title), h("p", {}, text), extra);
const emptyList = (text) => h("p", { class: "empty-list" }, text);
const section = (title, ...body) => h("section", { class: "block" }, h("h2", {}, title), body);

function diffTitle(d) {
  const repeat = d.repeat_before ? ` (checked against repeat capture ${d.repeat_before})` : "";
  return diffTitleText(d) + repeat;
}

function diffTitleText(d) {
  if (d.status !== "diff") return d.reason ? `No diff: ${d.reason}` : "No diff";
  const c = d.counts || {};
  const r = c.region_counts || {};
  const objects = (n) => (isNum(n) ? ` (${plural(n, "object")})` : "");
  return `Added ${num(c.added)} splats${objects(r.added)}, removed ${num(c.removed)}${objects(r.removed)}, unfilmed ${num(c.unfilmed)}`;
}

/** The diff as a small chip: "+added −removed" splats, or "no diff". A link unless `plain`. */
function diffChip(d, { plain = false } = {}) {
  const c = d.counts || {};
  let cls = "chip no-diff";
  let kids = ["no diff"];
  if (d.status === "diff") {
    cls = "chip diff";
    kids = isNum(c.added) || isNum(c.removed)
      ? [h("span", { class: "plus" }, `+${num(c.added)}`), h("span", { class: "minus" }, `−${num(c.removed)}`)]
      : ["diff"];
  }
  const props = { class: cls, title: diffTitle(d) };
  return plain ? h("span", props, kids) : h("a", { ...props, href: href.diff(d.older, d.newer) }, kids);
}

/** The hosted site's account line (docs/site.md): who is signed in, and a Sign out button. */
function showAccount(site) {
  let el = document.getElementById("account");
  if (!site) return el?.remove();
  if (!el) {
    el = h("div", { class: "account", id: "account" });
    serverStateEl.after(el);
  }
  const { account } = site;
  const signOut = async () => {
    try {
      await fetch("/auth/logout", { method: "POST", headers: { "X-Revenant": "1" }, credentials: "same-origin" });
    } finally {
      location.assign("/signin");
    }
  };
  fill(
    el,
    h("span", { class: "who", title: account.email }, account.name || account.email),
    account.admin ? h("a", { href: "/admin" }, "Accounts") : null,
    h("button", { type: "button", class: "link", onclick: signOut }, "Sign out"),
  );
}

function showServerState(health) {
  showAccount(health.site);
  if (health.site) {
    const { site } = health;
    serverStateEl.className = `server-state ${site.refusal ? "off" : "on"}`;
    serverStateEl.textContent = site.refusal ? "Awaiting approval" : `${num(health.jobs_left)} of ${num(site.daily_jobs)} jobs left today`;
    serverStateEl.title = site.refusal || "Uploads and diffs run on Modal's cloud GPUs.";
    return;
  }
  if (health.backend === "local") {
    serverStateEl.className = "server-state on";
    serverStateEl.textContent = health.jobs_left == null ? "Local GPU" : `Local GPU, ${num(health.jobs_left)} jobs left`;
    serverStateEl.title = "This server runs reconstruction and diffs on this computer.";
    return;
  }
  serverStateEl.className = `server-state ${health.spend_approved ? "on" : "off"}`;
  serverStateEl.textContent = health.spend_approved ? `Paid jobs on, ${num(health.jobs_left)} left` : "Paid jobs off";
  serverStateEl.title = health.spend_approved
    ? "This server accepts uploads and diffs, which run on Modal and cost money."
    : `Viewing works; uploads and diffs are refused. To allow them, ${SPEND_ADVICE}.`;
}

let healthSeq = 0;
async function refreshServerState() {
  const n = ++healthSeq;
  try {
    const health = await getJSON("health");
    if (n === healthSeq) showServerState(health);
  } catch {
    if (n !== healthSeq) return;
    serverStateEl.className = "server-state down";
    serverStateEl.textContent = "Server not answering";
    serverStateEl.title = "Start it with uv run revenant serve";
  }
}

/** Check the backend and its limits before sending a job. */
async function jobRefusal(c, size = 0) {
  const health = await get(c, "health");
  showServerState(health);
  if (isNum(health.max_upload_bytes) && size > health.max_upload_bytes) {
    return `The video is ${bytes(size)}; this server takes at most ${bytes(health.max_upload_bytes)}.`;
  }
  if (health.site && health.site.refusal) return `Your account cannot start jobs yet: ${health.site.refusal}.`;
  if (health.site && health.jobs_left === 0) {
    return `This account has started its ${num(health.site.daily_jobs)} jobs for the last 24 hours. Try again later.`;
  }
  if (health.backend !== "local" && !health.spend_approved) {
    return ["This server does not accept paid jobs. To allow them, start the server with ", h("code", {}, SPEND_COMMAND), "."];
  }
  if (health.jobs_left === 0) {
    return "This server has accepted as many jobs as it may (no jobs left). Restart it to accept more; --max-jobs sets the limit.";
  }
  return null;
}

// --- the router -----------------------------------------------------------------------------------

/** One route's lifetime: its fetches share `ctrl`, its timers sit in `timers`, `dispose` is the viewer's. */
let ctx = null;
let uploading = 0;

function teardown() {
  if (!ctx) return;
  const c = ctx;
  c.alive = false;
  c.ctrl.abort();
  for (const t of c.timers) clearTimeout(t);
  c.timers.clear();
  const dispose = c.dispose;
  c.dispose = null;
  if (dispose) {
    try {
      dispose();
    } catch (err) {
      console.error("the viewer's disposer failed", err);
    }
  }
}

/** setTimeout that dies with the route. Returns the timer id (or null when the route is gone). */
function later(c, ms, fn) {
  if (!c.alive) return null;
  const t = setTimeout(() => {
    c.timers.delete(t);
    if (c.alive) fn();
  }, ms);
  c.timers.add(t);
  return t;
}

function cancel(c, t) {
  if (t == null) return;
  clearTimeout(t);
  c.timers.delete(t);
}

const get = (c, path) => getJSON(path, { signal: c.ctrl.signal });

const ROUTES = [
  [/^\/$/, homePage],
  [/^\/jobs$/, jobsPage],
  [/^\/p\/([^/]+)$/, placePage],
  [/^\/j\/([^/]+)$/, jobPage],
  [/^\/c\/([^/]+)$/, commitPage],
  [/^\/d\/([^/]+)\/([^/]+)$/, diffPage],
];

function resolve(pathname) {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  for (const [re, page] of ROUTES) {
    const m = re.exec(path);
    if (!m) continue;
    try {
      return { page, args: m.slice(1).map(decodeURIComponent) };
    } catch {
      break; // malformed percent-encoding
    }
  }
  return { page: notFoundPage, args: [path] };
}

const isViewerPath = (p) => /^\/[cd]\//.test(p);

function markNav(path) {
  const area = path === "/jobs" || path.startsWith("/j/") ? "jobs" : path === "/" || path.startsWith("/p/") ? "places" : "";
  for (const a of document.querySelectorAll(".topnav a")) {
    if (a.dataset.nav === area) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
}

async function render() {
  teardown();
  const c = { alive: true, ctrl: new AbortController(), timers: new Set(), dispose: null };
  ctx = c;
  // Fresh elements per route: a viewer that resolves late writes into detached nodes, never into the next page.
  const panel = h("div", { class: "route-body" });
  const stage = h("div", { class: "stage-view" });
  routeEl.replaceChildren(panel);
  stageEl.replaceChildren(stage);
  markNav(location.pathname);
  refreshServerState();
  document.title = "Revenant";
  const { page, args } = resolve(location.pathname);
  try {
    await page(c, { panel, stage }, ...args);
  } catch (err) {
    if (!c.alive || isAbort(err)) return;
    if (!(err instanceof ApiError)) console.error(err);
    panel.append(errorBox(err));
  }
}

function navigate(to, { replace = false } = {}) {
  const url = new URL(to, location.href);
  const same = url.pathname === location.pathname && url.search === location.search;
  if (same && isViewerPath(url.pathname)) return; // do not reload a 100 MB splat for a repeated click
  if (!same) history[replace ? "replaceState" : "pushState"](null, "", url.pathname + url.search + url.hash);
  panelEl.scrollTop = 0;
  window.scrollTo(0, 0);
  render();
}

document.addEventListener("click", (e) => {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target instanceof Element ? e.target.closest("a[href]") : null;
  if (!a || (a.target && a.target !== "_self") || a.hasAttribute("download")) return;
  const url = new URL(a.href, location.href);
  if (url.origin !== location.origin || url.pathname.startsWith("/api/")) return;
  if ((url.pathname.split("/").pop() || "").includes(".")) return; // a file, not a page
  e.preventDefault();
  navigate(url.pathname + url.search + url.hash);
});

addEventListener("popstate", () => render());

addEventListener("beforeunload", (e) => {
  if (uploading > 0) {
    e.preventDefault();
    e.returnValue = ""; // closing the tab would stop the upload
  }
});

// --- / : places, loose commits, diffs -------------------------------------------------------------

async function homePage(c, { panel, stage }) {
  stage.append(
    h(
      "div", { class: "empty home-stage" },
      h("h1", {}, "Git for places."),
      h("p", {}, "Film a place twice. Compare the captures in 3D to see what changed and what still needs a look."),
      h("a", { href: "/demo/index.html", class: "demo-card" },
        h("img", { src: "/demo/assets/desk-diff-redacted.jpg", alt: "" }),
        h("strong", {}, "Explore the desk comparison →"),
      ),
    ),
  );
  panel.append(h("p", { class: "loading" }, "Loading places…"));
  const [{ places }, { commits }, { diffs }] = await Promise.all([get(c, "places"), get(c, "commits"), get(c, "diffs")]);
  if (!c.alive) return;
  const loose = commits.filter((x) => !x.place);
  panel.replaceChildren(
    section(
      "Places",
      places.length
        ? h("ul", { class: "list" }, places.map(placeRow))
        : emptyList("No places yet. A place is one room, desk or shop front; create one below."),
    ),
    newPlaceForm(c, commits),
    section(
      "Commits not in a place",
      loose.length ? h("ul", { class: "list" }, loose.map(commitRow)) : emptyList("Every commit belongs to a place."),
    ),
    section(
      "Diffs",
      diffs.length ? h("ul", { class: "list" }, diffs.map(diffRow)) : emptyList("No diffs yet. Open a place to diff two of its commits."),
    ),
  );
}

function placeRow(p) {
  const n = Array.isArray(p.commits) ? p.commits.length : 0;
  return h(
    "li",
    {},
    h(
      "a",
      { class: "row", href: href.place(p.place) },
      h("span", { class: "row-title" }, p.place),
      h("span", { class: "count" }, plural(n, "commit")),
      h("span", { class: "meta" }, p.base ? ["base ", h("code", {}, p.base)] : "no commits yet"),
    ),
  );
}

function commitRow(x) {
  const meta = x.has_splat ? `${num(x.cleaned_gaussians)} Gaussians` : x.failure ? failureText(x.failure) : "no splat yet";
  return h(
    "li",
    {},
    h(
      "a",
      { class: "row", href: href.commit(x.name) },
      h("span", { class: "row-title mono" }, x.name),
      badge(x.status),
      h("span", { class: "meta" }, meta),
    ),
  );
}

function diffRow(d) {
  return h(
    "li",
    {},
    h(
      "a",
      { class: "row", href: href.diff(d.older, d.newer), title: diffTitle(d) },
      h("span", { class: "row-title mono" }, `${d.older} → ${d.newer}`),
      diffChip(d, { plain: true }),
    ),
  );
}

function newPlaceForm(c, commits) {
  const adoptable = commits.filter((x) => x.status === "completed" && !x.place);
  const picked = []; // in the order ticked: the first becomes the base
  const name = h("input", { name: "place", autocomplete: "off", spellcheck: "false", maxlength: 64, placeholder: "desk" });
  const button = h("button", { type: "submit" }, "Create place");
  const msg = h("p", { class: "form-msg", "aria-live": "polite" });
  const orders = new Map();

  const showOrder = () => {
    for (const [commit, el] of orders) {
      const i = picked.indexOf(commit);
      el.textContent = i < 0 ? "" : i === 0 ? "1, base" : String(i + 1);
    }
  };
  const boxes = adoptable.map((x) => {
    const order = h("span", { class: "order" });
    orders.set(x.name, order);
    const box = h("input", {
      type: "checkbox",
      value: x.name,
      onchange: (e) => {
        const i = picked.indexOf(x.name);
        if (e.target.checked && i < 0) picked.push(x.name);
        if (!e.target.checked && i >= 0) picked.splice(i, 1);
        showOrder();
      },
    });
    return h(
      "label",
      { class: "check" },
      box,
      h("code", {}, x.name),
      order,
      h("span", { class: "meta" }, `${num(x.cleaned_gaussians)} Gaussians`),
    );
  });

  async function submit(e) {
    e.preventDefault();
    const place = name.value.trim();
    name.removeAttribute("aria-invalid");
    if (!NAME.test(place)) {
      name.setAttribute("aria-invalid", "true");
      say(msg, "A place name is 1 to 64 characters: lowercase letters, digits, - and _, starting with a letter or digit.", "error");
      name.focus();
      return;
    }
    button.disabled = true;
    say(msg, "Creating…");
    try {
      await sendJSON("POST", "places", { place, commits: [...picked] });
      if (c.alive) navigate(href.place(place));
    } catch (err) {
      if (c.alive) say(msg, errorText(err), "error");
    } finally {
      button.disabled = false;
    }
  }

  return h(
    "form",
    { class: "form", novalidate: true, onsubmit: submit },
    h("h2", {}, "New place"),
    h("label", { class: "field" }, "Name", name),
    boxes.length
      ? [
          h("p", { class: "note" }, "Adopt finished commits that are in no place yet. They join in the order you tick them; the first is the base."),
          h("div", {}, boxes),
        ]
      : h("p", { class: "note" }, "No finished commits are free to adopt; the place starts empty and its first upload becomes the base."),
    button,
    msg,
  );
}

// --- /p/<place> : the timeline --------------------------------------------------------------------

async function placePage(c, { panel, stage }, name) {
  document.title = `${name} – Revenant`;
  const meta = h("p", { class: "meta" });
  const status = h("p", { class: "form-msg", role: "status" });
  const timeline = h("div", { class: "timeline-box" }, h("p", { class: "loading" }, "Loading the timeline…"));
  const others = h("div");
  panel.append(crumbs([["Places", "/"], [name]]), h("header", { class: "page-head" }, h("h1", {}, name), meta), status, timeline, others);
  const stageText = h("p", {}, "Open a commit or a diff from the timeline to see it in 3D.");
  stage.append(h("div", { class: "empty" }, h("h1", {}, name), stageText, legend()));

  let [detail, health] = await Promise.all([get(c, `places/${seg(name)}`), get(c, "health")]);
  if (!c.alive) return;
  const local = health.backend === "local";

  let pollTimer = null;
  let wasActive = false;

  async function refresh() {
    try {
      const d = await get(c, `places/${seg(name)}`);
      if (!c.alive) return;
      update(d);
    } catch (err) {
      if (!c.alive || isAbort(err)) return;
      say(status, `Could not refresh the timeline: ${errorText(err)} Trying again in a few seconds.`, "error");
      cancel(c, pollTimer);
      pollTimer = later(c, PLACE_POLL_MS, refresh);
    }
  }

  async function removeCommit(commit) {
    const ok = confirm(
      `Remove ${commit} from ${name}?\n\nThis only edits the place's list of commits. ` +
        `The commit's files in outputs/ stay where they are.`,
    );
    if (!ok) return;
    say(status, `Removing ${commit}…`);
    try {
      const d = await sendJSON("DELETE", `places/${seg(name)}/commits/${seg(commit)}`);
      if (!c.alive) return;
      update(d);
      say(status, `Removed ${commit} from ${name}. Only the place's list changed; its files stay in outputs/.`, "done");
    } catch (err) {
      if (c.alive) say(status, errorText(err), "error");
    }
  }

  const diffForm = makeDiffForm(c, () => detail, refresh, local);
  const addForm = makeAddForm(c, name, () => detail, refresh, local);
  panel.append(diffForm.el, addForm.el);

  function update(d) {
    detail = d;
    const n = d.commits.length;
    fill(meta, `${plural(n, "commit")}, created ${when(d.created_at)}`, d.base ? [", base ", h("code", {}, d.base)] : "");
    if (status.classList.contains("error")) say(status, "");
    timeline.replaceChildren(timelineView(d, removeCommit));
    const consecutive = new Set(d.commits.slice(1).map((x, i) => `${d.commits[i].name}\n${x.name}`));
    const rest = d.diffs.filter((x) => !consecutive.has(`${x.older}\n${x.newer}`));
    others.replaceChildren(rest.length ? section("Other diffs in this place", h("ul", { class: "list" }, rest.map(diffRow))) : "");
    stageText.textContent = n
      ? "Open a commit or a diff from the timeline to see it in 3D."
      : "No commits yet. Add a video of the place; the first one becomes the base.";
    diffForm.update(d);
    addForm.update(d);

    // Poll while a job of the place is queued or running, and once more after the last one ends:
    // a commit job's follow-up diff is queued just after it finishes.
    cancel(c, pollTimer);
    pollTimer = null;
    const active = d.commits.some((x) => x.job && ACTIVE.has(x.job.state));
    if (active || wasActive) pollTimer = later(c, PLACE_POLL_MS, refresh);
    wasActive = active;
  }

  update(detail);
}

function timelineView(d, onRemove) {
  if (!d.commits.length) return emptyList("No commits yet. Add the first video below; it becomes the base.");
  const items = [];
  d.commits.forEach((cm, i) => {
    if (i > 0) {
      const prev = d.commits[i - 1].name;
      const diff = d.diffs.find((x) => x.older === prev && x.newer === cm.name);
      items.push(
        h(
          "li",
          { class: "tl-gap" },
          diff ? diffChip(diff) : h("span", { class: "chip none", title: `No diff of ${prev} and ${cm.name} yet` }, "not diffed"),
        ),
      );
    }
    items.push(commitItem(cm, i === 0, onRemove));
  });
  return h("ol", { class: "timeline", "aria-label": "Commits, oldest first" }, items);
}

function commitItem(cm, isBase, onRemove) {
  const job = cm.job;
  let meta;
  if (cm.has_splat || isNum(cm.cleaned_gaussians)) meta = `${num(cm.cleaned_gaussians)} Gaussians`;
  else if (cm.status === "pending") meta = "no report yet";
  else meta = "no splat yet";
  return h(
    "li",
    { class: `tl-commit ${tone(cm.status)}${isBase ? " base" : ""}` },
    h(
      "div",
      { class: "tl-head" },
      h("a", { class: "commit-name", href: href.commit(cm.name), title: cm.video_name ? `video: ${cm.video_name}` : null }, cm.name),
      isBase && h("span", { class: "tag", title: "The first commit; every later commit is placed in its frame" }, "base"),
      badge(cm.status),
    ),
    h("div", { class: "meta" }, meta, cm.finished_at ? `, run finished ${when(cm.finished_at)}` : ""),
    cm.failure && h("p", { class: "error" }, failureText(cm.failure)),
    job && jobLine(job),
    h(
      "div",
      { class: "tl-actions" },
      h("button", { type: "button", class: "link-button", onclick: () => onRemove(cm.name) }, "Remove from place"),
    ),
  );
}

function jobLine(job) {
  const what = job.kind === "diff" ? `diff job${job.older ? ` against ${job.older}` : ""}` : "commit job";
  let extra = "";
  if (job.state === "running") extra = `for ${duration(secondsBetween(job.started_at))}`;
  else if (job.state === "failed" && job.error) extra = job.error;
  else if (job.note) extra = job.note;
  return h("div", { class: "job-line" }, h("a", { href: href.job(job.id) }, what), badge(job.state), extra && h("span", {}, extra));
}

function fillSelect(select, names, want) {
  const key = names.join("\n");
  if (select.dataset.key !== key) {
    const options = names.length ? names.map((n) => h("option", { value: n }, n)) : [h("option", { value: "" }, "—")];
    select.replaceChildren(...options);
    select.dataset.key = key;
  }
  if (names.includes(want)) select.value = want;
}

function makeDiffForm(c, current, after, local) {
  const older = h("select", { name: "older" });
  const newer = h("select", { name: "newer" });
  const repeat = h("select", { name: "repeat_before" });
  const repeatHint = h("div", { class: "note", "aria-live": "polite" });
  const button = h("button", { type: "submit" }, "Start diff");
  const hint = h("p", { class: "note" });
  const msg = h("p", { class: "form-msg", "aria-live": "polite" });
  let busy = false;
  let enough = false;
  let candidates = []; // [{commit, eligible, code, reason}] from the server, for the chosen pair
  let candidateKey = null; // what the candidate list was fetched for
  let fetchSeq = 0;

  async function submit(e) {
    e.preventDefault();
    const d = current();
    const o = older.value;
    const n = newer.value;
    const r = repeat.value;
    if (!o || !n || o === n) return say(msg, "Pick two different commits.", "error");
    const chosen = r ? candidates.find((x) => x.commit === r) : null;
    if (r && !(chosen && chosen.eligible)) {
      return say(msg, chosen ? `${r} cannot be the repeat capture: ${chosen.reason}` : `Check ${r} again before using it as the repeat capture.`, "error");
    }
    if (d.diffs.some((x) => x.older === o && x.newer === n)) {
      const cost = local ? "" : " This starts another paid Modal run.";
      const again = confirm(`${o} → ${n} already has a diff. Run it again to replace the result?${cost}`);
      if (!again) return;
    }
    busy = true;
    button.disabled = true;
    say(msg, "Checking the server…");
    try {
      const refusal = await jobRefusal(c);
      if (!c.alive) return;
      if (refusal) return say(msg, refusal, "error");
      const body = r ? { older: o, newer: n, repeat_before: r } : { older: o, newer: n };
      const job = await sendJSON("POST", "diffs", body);
      if (!c.alive) return;
      const checked = r ? `, checked against repeat capture ${r}` : "";
      say(msg, ["Diff job queued", checked, ": ", h("a", { href: href.job(job.id) }, job.id), "."], "done");
      candidateKey = null; // a new job can change which captures are eligible
      after();
    } catch (err) {
      if (c.alive && !isAbort(err)) say(msg, errorText(err), "error");
      if (c.alive && err instanceof ApiError && err.code === "repeat_ineligible") loadCandidates(true);
    } finally {
      busy = false;
      button.disabled = !enough;
    }
  }

  /** The repeat select and its explanation for the current candidate list. */
  function showCandidates(loading = false) {
    const want = repeat.value;
    const options = [h("option", { value: "" }, "None (compare the two captures only)")];
    for (const x of candidates) {
      const label = x.eligible ? x.commit : `${x.commit} (not eligible)`;
      options.push(h("option", { value: x.commit, disabled: !x.eligible }, label));
    }
    repeat.replaceChildren(...options);
    repeat.value = candidates.some((x) => x.eligible && x.commit === want) ? want : "";
    repeat.disabled = !enough || !candidates.some((x) => x.eligible);
    const ineligible = candidates.filter((x) => !x.eligible);
    let lead;
    if (loading) lead = "Checking which commits can serve as a repeat capture…";
    else if (!enough) lead = "";
    else if (!candidates.length) lead = "A repeat capture is a third completed commit, filmed again in the older state.";
    else if (repeat.value) {
      lead =
        `Candidates that ${repeat.value} saw evidence against are dropped. Places it never observed keep ` +
        "the two-capture result. It cannot find missed changes, and changed-appearance regions are not checked.";
    } else if (ineligible.length === candidates.length) lead = "No commit in this place can serve as a repeat capture yet:";
    else lead = "Optional: a third capture of the older state can veto false removals and additions.";
    const reasons = !loading && enough && !repeat.value && ineligible.length
      ? h("ul", { class: "reasons" }, ineligible.map((x) => h("li", {}, h("code", {}, x.commit), ": ", x.reason)))
      : "";
    fill(repeatHint, lead && h("p", {}, lead), reasons);
  }

  async function loadCandidates(force = false) {
    const d = current();
    const o = older.value;
    const n = newer.value;
    if (!enough || !o || !n || o === n) {
      candidates = [];
      candidateKey = null;
      return showCandidates();
    }
    const diffs = d.diffs.map((x) => `${x.older}>${x.newer}:${x.status}`).join(",");
    const commits = d.commits.map((x) => `${x.name}:${x.status}:${x.run_id || ""}`).join(",");
    const key = `${o}\n${n}\n${commits}\n${diffs}`;
    if (!force && key === candidateKey) return;
    candidateKey = key;
    const seq = ++fetchSeq;
    showCandidates(true);
    try {
      const path = `diffs/${seg(o)}/${seg(n)}/repeat-candidates?place=${encodeURIComponent(d.place)}`;
      const answer = await get(c, path);
      if (!c.alive || seq !== fetchSeq) return;
      candidates = Array.isArray(answer.candidates) ? answer.candidates : [];
      showCandidates();
    } catch (err) {
      if (!c.alive || isAbort(err) || seq !== fetchSeq) return;
      candidates = [];
      candidateKey = null;
      showCandidates();
      fill(repeatHint, h("p", { class: "error" }, `Could not check repeat captures: ${errorText(err)}`));
    }
  }

  older.addEventListener("change", () => loadCandidates());
  newer.addEventListener("change", () => loadCandidates());
  repeat.addEventListener("change", () => showCandidates());

  const el = h(
    "form",
    { class: "form", novalidate: true, onsubmit: submit },
    h("h2", {}, "Diff two commits"),
    h("div", { class: "pair" }, h("label", { class: "field" }, "Older", older), h("label", { class: "field" }, "Newer", newer)),
    h("label", { class: "field" }, "Repeat capture of the older state (optional)", repeat),
    repeatHint,
    hint,
    button,
    msg,
  );

  function update(d) {
    const completed = d.commits.filter((x) => x.status === "completed").map((x) => x.name);
    enough = completed.length >= 2;
    const done = enough ? completed : [];
    fillSelect(older, done, older.value || done.at(-2));
    fillSelect(newer, done, newer.value || done.at(-1));
    older.disabled = newer.disabled = !enough;
    button.disabled = busy || !enough;
    hint.textContent = enough
      ? (local ? "Aligns and compares the two captures on this computer." : "Aligns and compares the two captures on Modal. This is a paid job.")
      : "Needs two completed commits in this place.";
    loadCandidates();
  }

  return { el, update };
}

function makeAddForm(c, placeName, current, after, local) {
  const name = h("input", { name: "commit", autocomplete: "off", spellcheck: "false", maxlength: 64, placeholder: "desk-2" });
  const file = h("input", { type: "file", name: "video", accept: "video/*" });
  const priors = h("select", { name: "priors" },
    h("option", { value: "none" }, "Standard"),
    h("option", { value: "depth" }, "Depth priors"),
    h("option", { value: "walls" }, "Depth + wall refinement"),
  );
  const diff = h("input", { type: "checkbox", name: "diff", checked: true });
  const diffLabel = h("span", {});
  const bar = h("progress", { max: 1, value: 0 });
  const barText = h("span", { class: "meta" });
  const progress = h("div", { class: "progress", hidden: true }, bar, barText);
  const button = h("button", { type: "submit" }, local ? "Reconstruct locally" : "Upload and start");
  const msg = h("p", { class: "form-msg", "aria-live": "polite" });
  let busy = false;

  const lock = (on) => {
    busy = on;
    for (const el of [name, file, priors, button]) el.disabled = on;
    diff.disabled = on || !current().commits.length;
  };

  async function submit(e) {
    e.preventDefault();
    const d = current();
    const commit = name.value.trim();
    const video = file.files && file.files[0];
    name.removeAttribute("aria-invalid");
    if (!NAME.test(commit) || commit.includes("__")) {
      name.setAttribute("aria-invalid", "true");
      name.focus();
      return say(
        msg,
        "A commit name is 1 to 64 characters: lowercase letters, digits, - and _, starting with a letter or digit, and without __.",
        "error",
      );
    }
    if (d.commits.some((x) => x.name === commit)) return say(msg, `${commit} is already in this place. Pick a new name.`, "error");
    if (!video) return say(msg, "Choose a video file.", "error");
    if (video.size === 0) return say(msg, "That file is empty.", "error");
    if (video.size > MAX_UPLOAD) return say(msg, `The video is ${bytes(video.size)}; the server takes at most 2 GiB.`, "error");
    if (video.type && !video.type.startsWith("video/")) return say(msg, `That file is ${video.type}, not a video.`, "error");

    lock(true);
    say(msg, "Checking the server…");
    try {
      const refusal = await jobRefusal(c, video.size);
      if (!c.alive) return;
      if (refusal) return say(msg, refusal, "error");
      const withDiff = diff.checked && d.commits.length > 0;
      bar.max = video.size || 1;
      bar.value = 0;
      barText.textContent = `0 of ${bytes(video.size)}`;
      progress.hidden = false;
      say(msg, `Uploading ${video.name || "the video"}… Keep this tab open until it finishes.`);
      uploading += 1;
      let res;
      try {
        res = await uploadVideo(placeName, commit, video, {
          diff: withDiff,
          priors: priors.value,
          onProgress: (sent, total) => {
            bar.max = total || 1;
            bar.value = sent;
            barText.textContent = sent >= total ? `${bytes(total)} sent; waiting for the server…` : `${bytes(sent)} of ${bytes(total)}`;
          },
        });
      } finally {
        uploading -= 1;
      }
      if (!c.alive) return;
      progress.hidden = true;
      name.value = "";
      file.value = "";
      const job = res && res.job;
      say(
        msg,
        job
          ? [
              `Uploaded ${commit}. Commit job `,
              h("a", { href: href.job(job.id) }, job.id),
              ` is ${label(job.state)}`,
              job.then_diff ? `, then diffs against ${job.then_diff}.` : ".",
            ]
          : `Uploaded ${commit}.`,
        "done",
      );
      after();
    } catch (err) {
      if (!c.alive || isAbort(err)) return;
      progress.hidden = true;
      const text = err instanceof ApiError && err.status === 409 ? `That name is taken: ${sentence(err.message)}` : errorText(err);
      say(msg, text, "error");
    } finally {
      if (c.alive) lock(false);
    }
  }

  const el = h(
    "form",
    { class: "form", novalidate: true, onsubmit: submit },
    h("h2", {}, "Add a commit"),
    h("label", { class: "field" }, "Commit name", name),
    h("label", { class: "field" }, "Video of the place", file),
    h("label", { class: "field" }, "Reconstruction", priors),
    h("label", { class: "inline-check" }, diff, diffLabel),
    local
      ? h("p", { class: "note" }, "Video and results stay on this computer. Check your CUDA setup with ", h("code", {}, "revenant doctor"), ".")
      : h("p", { class: "note" }, "Reconstruction runs on Modal. The server needs spend approval to accept paid jobs."),
    progress,
    button,
    msg,
  );

  function update(d) {
    const prev = d.commits.length ? d.commits[d.commits.length - 1].name : null;
    diffLabel.textContent = prev ? `Diff against the previous commit (${prev})` : "Diff against the previous commit (none yet: this one becomes the base)";
    diff.disabled = busy || !prev;
  }

  return { el, update };
}

// --- /jobs and /j/<id> ----------------------------------------------------------------------------

function jobTarget(j) {
  if (j.kind === "diff") return `diff ${j.older ?? "?"} → ${j.newer ?? "?"}${j.repeat ? ` (repeat ${j.repeat})` : ""}`;
  return `commit ${j.commit ?? "?"}`;
}

function jobRow(j) {
  return h(
    "li",
    {},
    h(
      "a",
      { class: "row", href: href.job(j.id) },
      h("span", { class: "row-title mono" }, jobTarget(j)),
      badge(j.state),
      h("span", { class: "meta" }, `${when(j.created_at)}${j.place ? `, place ${j.place}` : ""}`),
    ),
  );
}

async function jobsPage(c, { panel, stage }) {
  document.title = "Jobs – Revenant";
  const list = h("div", {}, h("p", { class: "loading" }, "Loading jobs…"));
  const status = h("p", { class: "form-msg", role: "status" });
  panel.append(h("header", { class: "page-head" }, h("h1", {}, "Jobs"), h("p", { class: "meta" }, "Newest first, up to 50.")), status, h("div", { class: "block" }, list));
  stage.append(
    emptyStage("Jobs", "Each upload starts a commit job, and a diff runs as a job of its own. Pick a job to read its log."),
  );

  async function load() {
    const { jobs } = await get(c, "jobs");
    if (!c.alive) return;
    say(status, "");
    list.replaceChildren(
      jobs.length ? h("ul", { class: "list" }, jobs.map(jobRow)) : emptyList("No jobs yet. Uploading a video to a place starts one."),
    );
    if (jobs.some((j) => ACTIVE.has(j.state))) later(c, PLACE_POLL_MS, poll);
  }
  async function poll() {
    try {
      await load();
    } catch (err) {
      if (!c.alive || isAbort(err)) return;
      say(status, `Could not refresh: ${errorText(err)}`, "error");
      later(c, PLACE_POLL_MS, poll);
    }
  }
  await load();
}

async function jobPage(c, { panel, stage }, id) {
  document.title = `${id} – Revenant`;
  const body = h("div", {}, h("p", { class: "loading" }, "Loading the job…"));
  const status = h("p", { class: "form-msg", role: "status" });
  panel.append(crumbs([["Jobs", "/jobs"], [id]]), status, body);
  const log = h("pre", { class: "log", tabindex: 0, "aria-label": "Job log" });
  stage.append(
    h(
      "div",
      { class: "log-view" },
      h("div", { class: "log-head" }, h("h2", {}, "Log"), h("span", { class: "meta" }, "the last 8 KiB, newest at the bottom")),
      log,
    ),
  );

  let first = true;
  let followUp; // the follow-up diff job of a commit job, looked up once it succeeded

  async function load() {
    const j = await get(c, `jobs/${seg(id)}`);
    if (!c.alive) return;
    if (followUp === undefined && j.kind === "commit" && j.then_diff && j.state === "succeeded") {
      try {
        if (j.followup) {
          followUp = await get(c, `jobs/${seg(j.followup)}`);
        } else {
          // records written before jobs named their follow-up: look for the diff that names this job
          const { jobs } = await get(c, "jobs");
          followUp = jobs.find((x) => x.parent === j.id) || null;
        }
      } catch (err) {
        if (isAbort(err)) throw err;
        followUp = null;
      }
      if (!c.alive) return;
    }
    say(status, "");
    body.replaceChildren(jobDetail(j, followUp || null));
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
    log.textContent = j.log_tail || (ACTIVE.has(j.state) ? "(nothing logged yet)" : "(the log is empty)");
    if (first || atBottom) log.scrollTop = log.scrollHeight;
    first = false;
    if (ACTIVE.has(j.state)) later(c, JOB_POLL_MS, poll);
  }
  async function poll() {
    try {
      await load();
    } catch (err) {
      if (!c.alive || isAbort(err)) return;
      say(status, `Could not refresh: ${errorText(err)}`, "error");
      later(c, JOB_POLL_MS, poll);
    }
  }
  await load();
}

function jobDetail(j, followUp) {
  const commitLink = (name) => (name ? h("a", { href: href.commit(name) }, h("code", {}, name)) : "—");
  const took = secondsBetween(j.started_at, j.finished_at);
  const rows = [
    ["State", badge(j.state)],
    ["Runs on", j.args?.includes("--local") ? "Local GPU" : "Modal"],
    j.kind === "diff"
      ? ["Diff", [commitLink(j.older), " → ", commitLink(j.newer), j.state === "succeeded" ? [" (", h("a", { href: href.diff(j.older, j.newer) }, "view"), ")"] : ""]]
      : ["Commit", commitLink(j.commit)],
    j.place && ["Place", h("a", { href: href.place(j.place) }, j.place)],
    ["Queued", when(j.created_at)],
    ["Started", when(j.started_at)],
    ["Finished", when(j.finished_at)],
    j.started_at && [j.finished_at ? "Took" : "Running for", duration(took)],
    j.exit_code != null && ["Exit code", String(j.exit_code)],
    j.repeat && ["Repeat", ["checked against ", commitLink(j.repeat)]],
    j.then_diff && ["Then", ["diff against ", commitLink(j.then_diff)]],
    j.parent && ["Started by", h("a", { href: href.job(j.parent) }, h("code", {}, j.parent))],
    followUp && ["Follow-up", [h("a", { href: href.job(followUp.id) }, h("code", {}, followUp.id)), " ", badge(followUp.state)]],
  ].filter(Boolean);
  const args = Array.isArray(j.args) ? ["revenant", ...j.args].join(" ") : null;
  return h(
    "div",
    {},
    h("header", { class: "page-head" }, h("h1", {}, `${capital(j.kind || "unknown")} job`), h("p", { class: "meta" }, h("code", {}, j.id))),
    h("dl", { class: "facts" }, rows.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    j.error && section("Error", h("p", { class: "error box" }, j.error)),
    j.note && section("Note", h("p", { class: "note" }, j.note)),
    args && section("Command", h("pre", { class: "args" }, args)),
  );
}

// --- /c/<commit> and /d/<older>/<newer> : the 3D viewers ------------------------------------------

/** Put the breadcrumb's place in once GET /commits tells which place `names` belong to. */
async function placeCrumbs(c, nav, names, last) {
  try {
    const { commits } = await get(c, "commits");
    if (!c.alive) return;
    const place = names.map((n) => commits.find((x) => x.name === n)?.place).find(Boolean);
    if (place) nav.replaceWith(crumbs([["Places", "/"], [place, href.place(place)], [last]]));
  } catch {
    // the breadcrumb stays "Places / …"
  }
}

async function mountViewer(c, panel, call) {
  const vpanel = h("div", { class: "viewer-panel" });
  const loading = h("p", { class: "loading" }, "Loading the 3D viewer…");
  panel.append(loading, vpanel);
  let dispose;
  try {
    const viewer = await import("/viewer.js");
    if (!c.alive) return false;
    loading.remove();
    dispose = await call(viewer, vpanel);
  } catch (err) {
    if (!c.alive) return false;
    loading.remove();
    const why = err instanceof ApiError ? errorText(err) : sentence(err && err.message ? err.message : String(err));
    vpanel.append(
      h("p", { class: "error box", role: "alert" }, `The 3D viewer could not start. ${why}`),
      h("p", { class: "note" }, "three.js and the splat renderer load from cdn.jsdelivr.net; check the network connection."),
    );
    return false;
  }
  if (typeof dispose !== "function") return true;
  if (c.alive) c.dispose = dispose;
  else {
    try {
      dispose(); // the route changed while the viewer was loading
    } catch (err) {
      console.error("the viewer's disposer failed", err);
    }
  }
  return c.alive;
}

async function commitPage(c, { panel, stage }, commit) {
  document.title = `${commit} – Revenant`;
  const nav = crumbs([["Places", "/"], [commit]]);
  panel.append(nav);
  placeCrumbs(c, nav, [commit], commit);
  await mountViewer(c, panel, (viewer, vpanel) => viewer.showCommit({ stage, panel: vpanel, commit }));
}

async function diffPage(c, { panel, stage }, older, newer) {
  const title = `${older} → ${newer}`;
  document.title = `${title} – Revenant`;
  const nav = crumbs([["Places", "/"], [title]]);
  const review = `/review/index.html?${new URLSearchParams({ older, newer })}`;
  panel.append(nav, h("p", {}, h("a", { href: review }, "Review and export evidence →")));
  placeCrumbs(c, nav, [newer, older], title);
  const mounted = await mountViewer(c, panel, (viewer, vpanel) => viewer.showDiff({ stage, panel: vpanel, older, newer }));
  if (!mounted && c.alive) await showDiffSheets(c, stage, older, newer);
}

async function showDiffSheets(c, stage, older, newer) {
  const path = `diffs/${seg(older)}/${seg(newer)}`;
  const report = await get(c, path).catch(() => null);
  if (!c.alive) return;
  const sheets = report?.status === "diff" && Array.isArray(report.views)
    ? report.views.filter((name) => typeof name === "string" && /^[0-9]{1,12}\.png$/.test(name)) : [];
  if (!sheets.length) {
    fill(stage, emptyStage("3D viewer unavailable", "Explore the recorded desk comparison in this browser.",
      h("a", { href: "/demo/index.html" }, "Open the desk demo")));
    return;
  }
  const url = (name) => `/api/v1/${path}/files/views/${name}`;
  const frame = (name) => name.slice(0, -4);
  const preview = h("img", { src: url(sheets[0]), alt: `Matched camera sheet for frame ${frame(sheets[0])}` });
  const picker = h("select", { onchange: (event) => {
    const name = event.currentTarget.value;
    preview.src = url(name);
    preview.alt = `Matched camera sheet for frame ${frame(name)}`;
  } }, sheets.map((name) => h("option", { value: name }, frame(name))));
  const caption = "The panels run clockwise from the original frame at top left through the older splat, diff, and aligned newer splat.";
  fill(stage, h("div", { class: "sheet-stage" },
    h("label", { class: "field" }, "Rendered camera angle", picker),
    h("figure", {}, preview, h("figcaption", {}, caption)),
  ));
}

// --- anything else --------------------------------------------------------------------------------

async function notFoundPage(c, { panel, stage }, path) {
  document.title = "Not found – Revenant";
  panel.append(
    h("header", { class: "page-head" }, h("h1", {}, "Not found")),
    h("p", {}, "There is no page at ", h("code", {}, path), "."),
    h("p", {}, h("a", { href: "/" }, "See all places")),
  );
  stage.append(emptyStage("Nothing here", "Places, commits, diffs and jobs each have their own address. Start from the list of places."));
}

render();
