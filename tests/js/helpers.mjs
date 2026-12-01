// Shared fixtures for the live-viewer tests: a fake fetch with per-URL handlers (immediate, slow,
// failing), synthetic API answers for one commit and one diff, and DOM queries on a mounted viewer.
// Splat "files" are a few bytes of text; tests/js/fakes/spark.mjs decides how they decode.

export const API = "/api/v1";
export const routes = new Map();
export const requests = [];

const encoder = new TextEncoder();

export function json(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

/** A splat file answer; `headers` may announce a Content-Length or Content-Encoding. */
export function bytes(text, headers = {}) {
  return new Response(encoder.encode(text), { status: 200, headers });
}

export const notFound = () => json(404, { error: { code: "not_found", message: "no such file" } });
export const serverError = () => json(500, { error: { code: "internal", message: "the server failed" } });

/**
 * A response the test lets through later. With `ignoreAbort` the fake server answers even after the
 * viewer aborted (as a server that already sent its answer would), to check stale answers are dropped.
 */
export function slow({ ignoreAbort = false } = {}) {
  let release;
  const ready = new Promise((r) => (release = r));
  return {
    release: (response) => release(response),
    handler: ({ signal }) =>
      new Promise((resolve, reject) => {
        if (!ignoreAbort) signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
        ready.then(resolve);
      }),
  };
}

export function installFetch() {
  globalThis.fetch = async (url, { signal } = {}) => {
    requests.push({ url, signal });
    if (signal?.aborted) throw new DOMException("aborted", "AbortError");
    const handler = routes.get(url);
    return handler ? handler({ signal }) : notFound();
  };
}

export function reset() {
  routes.clear();
  requests.length = 0;
  document.body.replaceChildren();
  document._active = null;
  globalThis.__gpu.fail = null;
  globalThis.__gpu.renderers.length = 0;
  if (globalThis.__spark) {
    globalThis.__spark.meshes.length = 0;
    globalThis.__spark.held.length = 0;
  }
}

export const fetched = (url) => requests.filter((r) => r.url === url);
export const wasAborted = (url) => fetched(url).some((r) => r.signal?.aborted);

/** Let promises, fetch bodies and timers run until the viewer has nothing left to do. */
export async function settle(rounds = 30) {
  for (let i = 0; i < rounds; i++) await new Promise((r) => setImmediate(r));
}

export const commitFile = (c, rel) => `${API}/commits/${c}/files/${rel}`;
export const diffFile = (o, n, rel) => `${API}/diffs/${o}/${n}/files/${rel}`;

/** Commit `a`: trained, with a fresh SOG viewing copy unless `hasView` is false. */
export function commitFixture({ hasView = true } = {}) {
  routes.set(`${API}/commits/a`, () =>
    json(200, { status: "ok", artifact: { path: "splat/clean.ply", size_bytes: 12 }, has_view: hasView }),
  );
  routes.set(`${API}/commits`, () => json(200, { commits: [{ name: "a", has_splat: true, has_view: hasView, run_id: "r-a" }] }));
  routes.set(commitFile("a", "splat/clean.sog"), () => bytes("sog of a"));
  routes.set(commitFile("a", "splat/clean.ply"), () => bytes("ply of a"));
}

/** Diff o -> n with all three viewing copies and one check sheet (000010.png). */
export function diffFixture() {
  routes.set(`${API}/diffs/o/n`, () =>
    json(200, {
      status: "diff",
      counts: { region_counts: {} },
      registration: {},
      view_files: ["diff.sog", "older_shown.sog", "newer_aligned.sog"],
      views: ["000010.png"],
      older_run: "r-o",
    }),
  );
  routes.set(`${API}/commits`, () =>
    json(200, {
      commits: [
        { name: "o", has_splat: true, has_view: true, run_id: "r-o" },
        { name: "n", has_splat: true, has_view: true, run_id: "r-n" },
      ],
    }),
  );
  for (const name of ["diff", "older_shown", "newer_aligned"]) {
    routes.set(diffFile("o", "n", `${name}.sog`), () => bytes(`sog of ${name}`));
    routes.set(diffFile("o", "n", `${name}.ply`), () => bytes(`ply of ${name}`));
  }
}

export function mount() {
  const stage = document.createElement("div");
  const panel = document.createElement("div");
  document.body.append(stage, panel);
  return { stage, panel, ...queries(stage, panel) };
}

function queries(stage, panel) {
  return {
    msg: () => {
      const box = stage.querySelector(".rv-msg");
      return box.hidden ? null : stage.querySelector(".rv-msg-text").textContent;
    },
    isError: () => stage.querySelector(".rv-msg").classList.contains("rv-err"),
    actions: () => stage.querySelectorAll(".rv-msg-action").map((b) => b.textContent),
    action: (label) => stage.querySelectorAll(".rv-msg-action").find((b) => b.textContent === label),
    hud: () => stage.querySelector(".rv-hud").textContent,
    live: () => stage.querySelector(".rv-live").textContent,
    busy: () => stage.querySelector(".rv-view").getAttribute("aria-busy"),
    tabs: () => stage.querySelectorAll(".rv-tabs button"),
    root: () => stage.querySelector(".rv-stage"),
    quality: () => panel.querySelector(".rv-quality"),
    qualityNote: () => panel.querySelector(".rv-quality .rv-note")?.textContent ?? null,
    qualityButton: () => panel.querySelector(".rv-quality-toggle"),
    big: () => stage.querySelector(".rv-big"),
  };
}

/** The splat mesh drawn now: the latest one that was neither disposed nor dropped. */
export function shownView() {
  return globalThis.__nav?.view ?? null;
}
