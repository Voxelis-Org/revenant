// A stand-in for three.js: the classes web/viewer.js constructs, with no WebGL. The test sets
// globalThis.__gpu.fail to make the next WebGLRenderer throw, and reads __gpu.renderers.
export const gpu = (globalThis.__gpu ??= { fail: null, renderers: [] });

export class Vector3 {
  constructor(x = 0, y = 0, z = 0) {
    this.x = x;
    this.y = y;
    this.z = z;
  }
  set(x, y, z) {
    Object.assign(this, { x, y, z });
    return this;
  }
  fromArray(a) {
    return this.set(a[0], a[1], a[2]);
  }
  toArray() {
    return [this.x, this.y, this.z];
  }
  copy(v) {
    return this.set(v.x, v.y, v.z);
  }
  clone() {
    return new Vector3(this.x, this.y, this.z);
  }
  sub(v) {
    return this.set(this.x - v.x, this.y - v.y, this.z - v.z);
  }
  addScaledVector(v, k) {
    return this.set(this.x + k * v.x, this.y + k * v.y, this.z + k * v.z);
  }
  lengthSq() {
    return this.x ** 2 + this.y ** 2 + this.z ** 2;
  }
}

export class WebGLRenderer {
  constructor() {
    if (gpu.fail) {
      const why = gpu.fail;
      gpu.fail = null;
      throw new Error(why);
    }
    this.domElement = document.createElement("canvas");
    this.loop = null;
    this.disposed = false;
    gpu.renderers.push(this);
  }
  setPixelRatio() {}
  setSize() {}
  setAnimationLoop(fn) {
    this.loop = fn;
  }
  render() {}
  dispose() {
    this.disposed = true;
  }
  /** Like WEBGL_lose_context: the canvas hears webglcontextlost. */
  forceContextLoss() {
    this.domElement.dispatchEvent(new (globalThis.__FakeEvent)("webglcontextlost"));
  }
}

export class Scene {
  add() {}
}
export class Color {}
export class PerspectiveCamera {
  constructor(fov) {
    this.fov = fov;
    this.aspect = 1;
    this.position = new Vector3();
    this.up = new Vector3(0, 1, 0);
  }
  updateProjectionMatrix() {}
  getWorldDirection(v) {
    return v.set(0, 0, 1);
  }
}
class Disposable {
  dispose() {}
}
export class BufferGeometry extends Disposable {
  setAttribute() {}
}
export class Float32BufferAttribute {}
export class PointsMaterial extends Disposable {}
export class LineBasicMaterial extends Disposable {}
export class Points {}
export class Line {}
export class LineSegments {}
export const MathUtils = { degToRad: (d) => (d * Math.PI) / 180 };
