// Run web/viewer.js under Node: `node --import ./tests/js/register.mjs --test tests/js/`.
// Bare and root-absolute imports of the browser page resolve to the real web/api.js and to the
// fakes beside this file; the DOM is tests/js/fake_dom.mjs.
import { registerHooks } from "node:module";
import { Event, installDom } from "./fake_dom.mjs";

const here = new URL("./", import.meta.url);
const web = new URL("../../web/", import.meta.url);
const map = {
  three: new URL("fakes/three.mjs", here).href,
  "three/addons/controls/OrbitControls.js": new URL("fakes/orbit.mjs", here).href,
  "@sparkjsdev/spark": new URL("fakes/spark.mjs", here).href,
  "/api.js": new URL("api.js", web).href,
};

registerHooks({
  resolve(specifier, context, next) {
    if (map[specifier]) return { url: map[specifier], shortCircuit: true };
    if (specifier === "./demo/3d/navigation.js" && context.parentURL?.endsWith("/web/viewer.js")) {
      return { url: new URL("fakes/navigation.mjs", here).href, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

installDom();
globalThis.__FakeEvent = Event;
