import { apiUrl, getJSON, seg } from "/api.js";

const byId = (id) => document.getElementById(id);
const controls = byId("review-controls");
const { camera, layer, split, note } = controls.elements;
const well = byId("sheet-well");
const image = byId("sheet-image");
const overlay = byId("sheet-before");
const download = byId("download-evidence");
const wipeOnly = ["sheet-overlay", "sheet-divider", "sheet-after-label", "review-wipe-control"].map(byId);
const params = new URLSearchParams(location.search);
const older = params.get("older");
const newer = params.get("newer");
const pair = `${older} → ${newer}`;
const validName = (name) => name && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(name) && !name.includes("__");

const descriptions = {
  source: "Original phone frame from the older capture.",
  wipe: "Move the split to compare the older and aligned newer renders from this camera.",
  diff: "The depth comparison shown from the same camera.",
};

let version = 0;
let readyFrame;
let report;

function updateView() {
  const wipe = layer.value === "wipe";
  for (const el of wipeOnly) el.hidden = !wipe;
  byId("sheet-tile").dataset.tile = wipe ? "after" : layer.value;
  byId("sheet-label").textContent = wipe ? "Before" : layer.value === "source" ? "Source" : "Diff";
  byId("sheet-description").textContent = descriptions[layer.value];
}

async function loadFrame(path) {
  const latest = ++version;
  const name = camera.value;
  const status = byId("frame-status");
  readyFrame = undefined;
  well.hidden = download.disabled = true;
  status.textContent = "Loading camera frame…";
  byId("frame-number").textContent = name.slice(0, -4);
  byId("download-status").textContent = "";
  image.src = overlay.src = apiUrl(`${path}/files/views/${name}`);
  try {
    await Promise.all([image.decode(), overlay.decode()]);
  } catch {
    if (latest === version) status.textContent = "This camera frame could not load. Select another angle.";
    return;
  }
  if (latest !== version) return;
  readyFrame = name.slice(0, -4);
  well.style.aspectRatio = `${image.naturalWidth} / ${image.naturalHeight}`;
  well.hidden = download.disabled = false;
  status.textContent = "";
}

async function setup() {
  const status = byId("report-status");
  if (!validName(older) || !validName(newer) || older === newer) {
    status.textContent = "Open a comparison from the places page to select two captures.";
    return;
  }
  const path = `diffs/${seg(older)}/${seg(newer)}`;
  const back = byId("back-to-diff");
  back.href = `/d/${seg(older)}/${seg(newer)}`;
  back.hidden = false;
  byId("pair").textContent = pair;
  try {
    report = await getJSON(path);
  } catch {
    status.textContent = "The comparison report could not load. Open the diff to check its status.";
    return;
  }
  const views = report.status === "diff" && Array.isArray(report.views)
    ? report.views.filter((name) => typeof name === "string" && /^[0-9]{1,12}\.png$/.test(name)) : [];
  if (!views.length) {
    status.textContent = report.status === "no_diff"
      ? report.reason || "The captures could not be compared reliably."
      : "This comparison has no check sheets. Run the diff with --views 3 to render them.";
    return;
  }
  const requested = params.get("frame");
  camera.replaceChildren(...views.map((name) => new Option(name.slice(0, -4), name)));
  if (views.includes(`${requested}.png`)) camera.value = `${requested}.png`;
  camera.addEventListener("change", () => {
    params.set("frame", camera.value.slice(0, -4));
    history.replaceState(null, "", `?${params}`);
    loadFrame(path);
  });
  status.textContent = "";
  byId("comparison").hidden = false;
  updateView();
  await loadFrame(path);
}

function evidenceHtml(canvas, frame) {
  const doc = document.implementation.createHTMLDocument(`Revenant · ${pair} · ${frame}`);
  const add = (tag, text, parent = doc.body) => {
    const node = doc.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  };
  doc.documentElement.lang = "en";
  const viewport = add("meta", "", doc.head);
  viewport.name = "viewport";
  viewport.content = "width=device-width, initial-scale=1";
  const charset = doc.createElement("meta");
  charset.setAttribute("charset", "utf-8");
  doc.head.prepend(charset);
  add("style", `
    body { max-width: 960px; margin: 32px auto; padding: 0 20px; color: #2b211e; background: #fffaf4; font: 16px/1.5 system-ui, sans-serif; }
    h1, h2 { line-height: 1.15; }
    figure { margin: 24px 0; break-inside: avoid; }
    img { display: block; width: 100%; height: auto; border-radius: 8px; }
    figcaption { margin-top: 8px; color: #645148; }
    .note { white-space: pre-wrap; overflow-wrap: anywhere; }
  `, doc.head);
  add("h1", "Revenant evidence");
  add("p", `${pair} · Camera ${frame}`);
  const board = add("figure", "");
  const snapshot = add("img", "", board);
  snapshot.src = canvas.toDataURL("image/png");
  snapshot.width = canvas.width;
  snapshot.height = canvas.height;
  snapshot.alt = "Source camera frame and matched renders of the older capture, newer capture, and spatial diff.";
  add("figcaption", "Clockwise from the upper left are the older phone frame, older render, spatial diff, and aligned newer render.", board);
  add("p", "Red flags removed surfaces. Green flags additions. Grey marks areas with too little coverage to judge.");
  if (note.value.trim()) {
    add("h2", "Handoff note");
    add("p", note.value.trim()).className = "note";
  }
  add("h2", "Run provenance");
  add("p", `Older run ${report.older_run ?? "unavailable"} · Newer run ${report.newer_run ?? "unavailable"}`);
  if (report.registration?.reg_id) add("p", `Joint registration ${report.registration.reg_id}`);
  return "<!doctype html>\n" + doc.documentElement.outerHTML;
}

function downloadEvidence() {
  if (!readyFrame) return;
  const status = byId("download-status");
  try {
    // Export the exact rendered sheet being reviewed, even if a later diff updates the server.
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext("2d").drawImage(image, 0, 0);
    const file = new Blob([evidenceHtml(canvas, readyFrame)], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = url;
    link.download = `revenant-${older}--${newer}-${readyFrame}.html`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
    status.textContent = "Evidence file created. It opens offline in a browser.";
  } catch {
    status.textContent = "Could not create the evidence file. Reload the camera frame and try again.";
  }
}

controls.addEventListener("submit", (event) => event.preventDefault());
controls.addEventListener("change", (event) => {
  if (event.target.name === "layer") updateView();
});
bindWipe(well, byId("sheet-divider"), split);
download.addEventListener("click", downloadEvidence);
setup();
