// The splat library (Spark, from cdn.jsdelivr.net) fails to load: the viewer says so and offers
// Retry and the check sheets. Its own file, so the failed import runs in a fresh Node process.
import assert from "node:assert/strict";
import { test } from "node:test";
import { diffFixture, installFetch, mount, reset, settle } from "./helpers.mjs";

globalThis.__spark = { meshes: [], held: [], importFails: true };
installFetch();
const { showDiff } = await import("../../web/viewer.js");

test("a Spark that does not load gives Retry and the check sheets", async () => {
  reset();
  diffFixture();
  const v = mount();
  await showDiff({ stage: v.stage, panel: v.panel, older: "o", newer: "n" });
  await settle();
  assert.match(v.msg(), /^Could not load the splat viewer library \(Spark\) from cdn\.jsdelivr\.net: .*then retry\.$/);
  assert.deepEqual(v.actions(), ["Retry", "Open the check sheets"]);
  assert.equal(v.busy(), "false");
  assert.equal(v.hud(), "diff (in the older commit's frame) not shown");
  const retry = v.action("Retry");
  retry.focus();
  retry.click();
  await settle();
  assert.match(v.msg(), /Spark/, "still failing: the message comes back");
  assert.ok(document.activeElement === v.action("Retry"), "focus lands on the new Retry button");
});
