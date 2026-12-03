// The one module that talks to the Revenant API (docs/api.md). Every other web/ module goes
// through these functions, so the X-Revenant header and the JSON error shape live in one place.

export const API = "/api/v1";

/** An answer with an error status: `status` (HTTP), `code` and `message` from the JSON body. */
export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

/** Percent-encode one path segment (a place, commit or job id, or a file name). */
export const seg = (s) => encodeURIComponent(String(s));

/** The URL of `path` under /api/v1, e.g. apiUrl(`commits/${seg(c)}/files/splat/clean.ply`). */
export const apiUrl = (path) => `${API}/${path}`;

async function errorFrom(res) {
  let code = "http_" + res.status;
  let message = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (body && body.error) ({ code, message } = body.error);
  } catch {
    // not JSON: keep the status line
  }
  if (res.status === 401) signIn(); // the hosted site (docs/site.md): the session ended
  return new ApiError(res.status, code, message);
}

/** On the hosted site, go to its sign-in page and come back here afterwards. */
export function signIn() {
  location.assign(`/signin?next=${encodeURIComponent(location.pathname + location.search)}`);
}

/** GET a JSON answer; throws ApiError on an error status. */
export async function getJSON(path, { signal } = {}) {
  const res = await fetch(apiUrl(path), { signal, headers: { Accept: "application/json" } });
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

/** POST / PUT / DELETE with an optional JSON body; throws ApiError on an error status. */
export async function sendJSON(method, path, body) {
  const headers = { "X-Revenant": "1", Accept: "application/json" };
  const init = { method, headers };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(apiUrl(path), init);
  if (!res.ok) throw await errorFrom(res);
  return res.json();
}

/**
 * The X-Filename header for a video file. The server reads only its extension, and a request
 * header may hold only ISO-8859-1 characters (setRequestHeader throws otherwise), so the name
 * itself is never sent: "видео.MOV" gives "video.mov", a name without an extension "video.mp4".
 */
export function filenameHeader(name) {
  const m = /\.([A-Za-z0-9]{1,8})$/.exec(String(name || ""));
  return "video." + (m ? m[1].toLowerCase() : "mp4");
}

/**
 * PUT a video as the raw body of /places/<place>/commits/<commit> with upload progress.
 * Resolves to `{commit, job}`; rejects with ApiError (status 0, code "network" when the
 * connection closed without an answer, which a refused upload can look like: check /health
 * first). `onProgress(sentBytes, totalBytes)` is called while the body goes out.
 */
export function uploadVideo(place, commit, file, { diff = true, priors = "none", onProgress } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const params = new URLSearchParams();
    if (!diff) params.set("diff", "0");
    if (priors !== "none") params.set("priors", priors);
    const query = params.toString();
    xhr.open("PUT", apiUrl(`places/${seg(place)}/commits/${seg(commit)}${query ? `?${query}` : ""}`));
    xhr.setRequestHeader("X-Revenant", "1");
    xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    xhr.setRequestHeader("X-Filename", filenameHeader(file.name));
    xhr.responseType = "json";
    if (onProgress) xhr.upload.onprogress = (e) => onProgress(e.loaded, e.lengthComputable ? e.total : file.size);
    xhr.onload = () => {
      const body = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      const err = body && body.error ? body.error : { code: "http_" + xhr.status, message: `${xhr.status}` };
      reject(new ApiError(xhr.status, err.code, err.message));
    };
    xhr.onerror = () => reject(new ApiError(0, "network", "the connection closed before the server answered"));
    xhr.send(file);
  });
}
