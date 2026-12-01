// The live viewer's navigation, reduced to what the tests watch: which view it drives.
export { captureStops, captureUp } from "../../../web/demo/3d/navigation.js?real";

export function mountNavigation() {
  const nav = { view: null, track: [], disposed: false };
  globalThis.__nav = nav;
  return {
    setView(view) {
      nav.view = view;
    },
    setTrack(stops) {
      nav.track = stops;
    },
    position() {
      return nav.view ? { p: nav.view.camera.position.toArray(), look: nav.view.controls.target.toArray() } : null;
    },
    goTo() {
      return Boolean(nav.view);
    },
    dispose() {
      nav.disposed = true;
    },
  };
}
